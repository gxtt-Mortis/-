"""
Inference/Prediction script for 3D-PMGNet on LITS dataset.

Performs sliding window inference on test volumes and saves:
- Predicted segmentation masks (NIfTI format)
- Per-case Dice scores (if ground truth available)
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from typing import Dict, Optional

from PMGNet.MC_network_backbone import PMGNet
from dataset_lits import (
    LITSDataset, DEFAULT_PATCH_SIZE, DEFAULT_NUM_CLASSES,
    DEFAULT_WINDOW_MIN, DEFAULT_WINDOW_MAX,
    DEFAULT_TARGET_SPACING, resample_volume, clip_and_normalize,
)


class LITSInference:
    """
    Sliding window inference for 3D-PMGNet on LITS.
    """

    def __init__(
        self,
        checkpoint_path: str,
        num_classes: int = DEFAULT_NUM_CLASSES,
        patch_size: tuple = DEFAULT_PATCH_SIZE,
        overlap: float = 0.5,
        mc_samples: int = 5,
        use_mc_refine: bool = True,
        device: str = "cuda",
    ):
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.overlap = overlap
        self.mc_samples = mc_samples

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load model
        print(f"[Inference] Loading model from {checkpoint_path}")
        self.model = PMGNet(
            in_chans=1,
            out_chans=num_classes,
            depths=[2, 2, 2, 2],
            feat_size=[48, 96, 192, 384],
            hidden_size=768,
            spatial_dims=3,
            mc_samples=mc_samples,
            use_mc_refine=use_mc_refine,
        ).to(self.device)

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt

        self.model.load_state_dict(state_dict)
        self.model.eval()

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[Inference] Model loaded ({n_params / 1e6:.2f}M params)")

    @torch.no_grad()
    def predict_single(
        self,
        img: torch.Tensor,
        use_tta: bool = False,
    ) -> np.ndarray:
        """
        Predict segmentation for a single volume using sliding window.

        Args:
            img: (1, 1, D, H, W) tensor
            use_tta: whether to use test-time augmentation

        Returns:
            (D, H, W) numpy array of predicted labels
        """
        self.model.eval()

        if use_tta:
            return self._predict_with_tta(img)
        else:
            return self._predict_sliding_window(img)

    def _predict_sliding_window(self, img: torch.Tensor) -> np.ndarray:
        """Sliding window inference with Gaussian blending."""
        img = img.to(self.device)
        _, _, D, H, W = img.shape
        pd, ph, pw = self.patch_size

        # If volume is smaller than patch, pad and do single forward
        if D <= pd and H <= ph and W <= pw:
            pad_d = max(pd - D, 0)
            pad_h = max(ph - H, 0)
            pad_w = max(pw - W, 0)
            img_pad = F.pad(img, (pad_w // 2, pad_w - pad_w // 2,
                                   pad_h // 2, pad_h - pad_h // 2,
                                   pad_d // 2, pad_d - pad_d // 2))
            out = self.model(img_pad)
            out = F.softmax(out, dim=1)
            pred = out[:, :,
                       pad_d // 2:pad_d // 2 + D,
                       pad_h // 2:pad_h // 2 + H,
                       pad_w // 2:pad_w // 2 + W]
            return pred.argmax(dim=1).squeeze(0).cpu().numpy()

        # Sliding window
        overlap = self.overlap
        stride_d = max(1, int(pd * (1 - overlap)))
        stride_h = max(1, int(ph * (1 - overlap)))
        stride_w = max(1, int(pw * (1 - overlap)))

        # Output accumulators
        C = self.num_classes
        prob_map = torch.zeros((C, D, H, W), device=self.device)
        count_map = torch.zeros((1, D, H, W), device=self.device)

        # Gaussian weight kernel
        weight = self._make_weight_kernel(pd, ph, pw).to(self.device)
        weight = weight.view(1, pd, ph, pw)

        # Compute patch positions
        d_starts = self._compute_starts(D, pd, stride_d)
        h_starts = self._compute_starts(H, ph, stride_h)
        w_starts = self._compute_starts(W, pw, stride_w)

        n_patches = len(d_starts) * len(h_starts) * len(w_starts)
        pbar = tqdm(total=n_patches, desc="  Sliding window", leave=False)

        for d0 in d_starts:
            for h0 in h_starts:
                for w0 in w_starts:
                    patch = img[:, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
                    out = F.softmax(self.model(patch), dim=1).squeeze(0)  # (C, pd, ph, pw)

                    prob_map[:, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += out * weight
                    count_map[:, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += weight
                    pbar.update(1)

        pbar.close()

        # Normalize
        prob_map = prob_map / count_map.clamp(min=1e-8)
        pred = prob_map.argmax(dim=0).cpu().numpy()  # (D, H, W)
        return pred

    def _predict_with_tta(self, img: torch.Tensor) -> np.ndarray:
        """
        Test-time augmentation: average predictions from flipped versions.
        """
        self.model.eval()

        # Build TTA transforms (flips along each axis)
        tta_transforms = [
            lambda x: x,                                    # identity
            lambda x: torch.flip(x, dims=[2]),              # flip D
            lambda x: torch.flip(x, dims=[3]),              # flip H
            lambda x: torch.flip(x, dims=[4]),              # flip W
        ]
        tta_reverse = [
            lambda x: x,
            lambda x: torch.flip(x, dims=[2]),
            lambda x: torch.flip(x, dims=[3]),
            lambda x: torch.flip(x, dims=[4]),
        ]

        C = self.num_classes
        _, _, D, H, W = img.shape
        prob_accum = torch.zeros((C, D, H, W), device=self.device)

        for transform, reverse in zip(tta_transforms, tta_reverse):
            img_t = transform(img).to(self.device)

            # Sliding window on transformed image
            out = self._predict_sliding_window_probs(img_t)
            out = reverse(out)
            prob_accum += out

        prob_accum /= len(tta_transforms)
        pred = prob_accum.argmax(dim=0).cpu().numpy()
        return pred

    def _predict_sliding_window_probs(self, img: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities (C, D, H, W) from sliding window."""
        # Simplified version for TTA
        _, _, D, H, W = img.shape
        pd, ph, pw = self.patch_size

        if D <= pd and H <= ph and W <= pw:
            pad_d = max(pd - D, 0)
            pad_h = max(ph - H, 0)
            pad_w = max(pw - W, 0)
            img_pad = F.pad(img, (pad_w // 2, pad_w - pad_w // 2,
                                   pad_h // 2, pad_h - pad_h // 2,
                                   pad_d // 2, pad_d - pad_d // 2))
            out = F.softmax(self.model(img_pad), dim=1).squeeze(0)
            return out[:, pad_d // 2:pad_d // 2 + D,
                        pad_h // 2:pad_h // 2 + H,
                        pad_w // 2:pad_w // 2 + W]

        overlap = self.overlap
        stride_d = max(1, int(pd * (1 - overlap)))
        stride_h = max(1, int(ph * (1 - overlap)))
        stride_w = max(1, int(pw * (1 - overlap)))

        C = self.num_classes
        prob_map = torch.zeros((C, D, H, W), device=self.device)
        count_map = torch.zeros((1, D, H, W), device=self.device)
        weight = self._make_weight_kernel(pd, ph, pw).to(self.device).view(1, pd, ph, pw)

        d_starts = self._compute_starts(D, pd, stride_d)
        h_starts = self._compute_starts(H, ph, stride_h)
        w_starts = self._compute_starts(W, pw, stride_w)

        for d0 in d_starts:
            for h0 in h_starts:
                for w0 in w_starts:
                    patch = img[:, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
                    out = F.softmax(self.model(patch), dim=1).squeeze(0)
                    prob_map[:, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += out * weight
                    count_map[:, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += weight

        return prob_map / count_map.clamp(min=1e-8)

    @staticmethod
    def _make_weight_kernel(pd: int, ph: int, pw: int, sigma: float = 0.125) -> torch.Tensor:
        """3D Gaussian weight kernel for blending."""
        def gauss_1d(size, s):
            x = torch.arange(size, dtype=torch.float32)
            x = (x - (size - 1) / 2) / (size - 1)
            return torch.exp(-0.5 * (x / s) ** 2)
        kd = gauss_1d(pd, sigma)
        kh = gauss_1d(ph, sigma)
        kw = gauss_1d(pw, sigma)
        return kd[:, None, None] * kh[None, :, None] * kw[None, None, :]

    @staticmethod
    def _compute_starts(total: int, patch: int, stride: int):
        starts = list(range(0, total - patch + 1, stride))
        if not starts or starts[-1] < total - patch:
            starts.append(max(0, total - patch))
        return starts

    def compute_metrics(self, pred: np.ndarray, target: np.ndarray) -> Dict:
        """Compute per-class Dice scores."""
        metrics = {}
        for c in range(1, self.num_classes):
            pm = (pred == c)
            tm = (target == c)
            inter = (pm & tm).sum()
            union = pm.sum() + tm.sum()
            metrics[f"dice_class{c}"] = float(2 * inter / (union + 1e-5))
        return metrics


def run_inference(
    checkpoint_path: str,
    data_root: str,
    output_dir: str,
    num_classes: int = DEFAULT_NUM_CLASSES,
    patch_size: tuple = DEFAULT_PATCH_SIZE,
    overlap: float = 0.5,
    mc_samples: int = 5,
    use_mc_refine: bool = True,
    use_tta: bool = False,
    has_labels: bool = True,
    device: str = "cuda",
):
    """
    Run inference on all test volumes.

    Args:
        checkpoint_path: path to trained model checkpoint
        data_root: root directory of LITS data
        output_dir: directory to save predictions
        has_labels: whether ground truth labels are available for evaluation
    """
    os.makedirs(output_dir, exist_ok=True)

    # Initialize inference engine
    engine = LITSInference(
        checkpoint_path=checkpoint_path,
        num_classes=num_classes,
        patch_size=patch_size,
        overlap=overlap,
        mc_samples=mc_samples,
        use_mc_refine=use_mc_refine,
        device=device,
    )

    # Dataset for inference
    phase = "val" if has_labels else "test"
    dataset = LITSDataset(data_root, phase=phase, num_classes=num_classes)

    print(f"[Inference] Found {len(dataset)} volumes")

    all_metrics = []
    results = {}

    for idx in tqdm(range(len(dataset)), desc="Inference"):
        sample = dataset[idx]
        img = sample["image"].unsqueeze(0)  # (1, 1, D, H, W)
        case_id = sample["case_id"]

        print(f"\n[Case] {case_id}: shape={img.shape[2:]}")

        # Predict
        pred = engine.predict_single(img, use_tta=use_tta)

        # Save prediction as NIfTI
        pred_path = os.path.join(output_dir, f"pred_{case_id}.nii.gz")
        save_nifti(pred, pred_path)

        # Evaluate if labels available
        if has_labels and "label" in sample and sample["label"] is not None:
            target = sample["label"].squeeze(0).squeeze(0).numpy()  # (D, H, W)
            metrics = engine.compute_metrics(pred, target)
            metrics["case_id"] = case_id
            all_metrics.append(metrics)

            metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items() if k != "case_id"])
            print(f"  {metric_str}")

        results[case_id] = {
            "pred_path": pred_path,
        }

    # Summary
    if all_metrics:
        summary = {}
        for c in range(1, num_classes):
            vals = [m[f"dice_class{c}"] for m in all_metrics]
            summary[f"dice_class{c}_mean"] = float(np.mean(vals))
            summary[f"dice_class{c}_std"] = float(np.std(vals))

        print(f"\n{'='*60}")
        print("Inference Results:")
        for c in range(1, num_classes):
            class_name = "Liver" if c == 1 else "Tumor"
            print(f"  {class_name} Dice: {summary[f'dice_class{c}_mean']:.4f} ± {summary[f'dice_class{c}_std']:.4f}")
        print(f"{'='*60}")

        summary["per_case"] = all_metrics
        with open(os.path.join(output_dir, "evaluation.json"), "w") as f:
            json.dump(summary, f, indent=2)

    return results


def save_nifti(arr: np.ndarray, path: str):
    """Save a numpy array as NIfTI file."""
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.SetSpacing([1.0, 1.0, 1.0])  # Assuming isotropic 1mm spacing
    sitk.WriteImage(img, path)


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with 3D-PMGNet on LITS"
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory of LITS dataset")
    parser.add_argument("--output_dir", type=str, default="./predictions_lits",
                        help="Directory to save predictions")
    parser.add_argument("--num_classes", type=int, default=3,
                        help="Number of classes")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[128, 128, 128],
                        help="Patch size for sliding window")
    parser.add_argument("--overlap", type=float, default=0.5,
                        help="Sliding window overlap ratio")
    parser.add_argument("--mc_samples", type=int, default=5,
                        help="MC samples for refinement")
    parser.add_argument("--no_mc_refine", action="store_true",
                        help="Disable MC+Refine")
    parser.add_argument("--use_tta", action="store_true",
                        help="Use test-time augmentation")
    parser.add_argument("--has_labels", action="store_true", default=True,
                        help="Whether ground truth labels are available")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for inference")

    args = parser.parse_args()

    run_inference(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        output_dir=args.output_dir,
        num_classes=args.num_classes,
        patch_size=tuple(args.patch_size),
        overlap=args.overlap,
        mc_samples=args.mc_samples,
        use_mc_refine=not args.no_mc_refine,
        use_tta=args.use_tta,
        has_labels=args.has_labels,
        device=args.device,
    )


if __name__ == "__main__":
    main()
