"""
LITS Training Script for 3D-PMGNet

Reproduces the LITS experimental settings from the paper:
"Probability Map-Guided Network for 3D Volumetric Medical Image Segmentation"
Zhu et al., IEEE TIP 2025.

Key settings:
- Input: 128x128x128 CT patches, HU window [-200, 200]
- Classes: 3 (background=0, liver=1, tumor=2)
- Backbone: UXNET with depths=[2,2,2,2], feat_size=[48,96,192,384]
- Loss: 0.5*Dice + 0.5*CrossEntropy
- Optimizer: AdamW, lr=1e-4, weight_decay=1e-5
- Batch size: 2
- Epochs: 1000
- 5-fold cross-validation
- MC+Refine enabled with mc_samples=5
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.backends import cudnn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from datetime import datetime
import random

from monai.losses import DiceLoss
from monai.transforms import (
    RandFlipd, RandRotate90d, RandScaleIntensityd,
    RandShiftIntensityd, Compose
)
from PMGNet.MC_network_backbone import PMGNet
from dataset_lits import (
    LITSDataset, create_cv_splits,
    DEFAULT_PATCH_SIZE, DEFAULT_NUM_CLASSES,
    DEFAULT_WINDOW_MIN, DEFAULT_WINDOW_MAX
)

cudnn.benchmark = True


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LITSTrainer:
    """
    Trainer for 3D-PMGNet on LITS dataset.

    Implements the training protocol from the paper with:
    - 5-fold cross-validation
    - Patch-based training with on-the-fly augmentation
    - Combined Dice + CE loss
    - MC+Refine probability map refinement
    - TensorBoard logging
    """

    def __init__(
        self,
        data_root: str,
        output_dir: str = "./output_lits",
        num_classes: int = DEFAULT_NUM_CLASSES,
        epochs: int = 1000,
        lr: float = 1e-4,
        batch_size: int = 2,
        alpha: float = 0.5,       # loss weight: alpha*Dice + (1-alpha)*CE
        num_workers: int = 4,
        patch_size: tuple = DEFAULT_PATCH_SIZE,
        fold: int = 0,
        num_folds: int = 5,
        mc_samples: int = 5,
        use_mc_refine: bool = True,
        seed: int = 42,
        use_amp: bool = True,
        lr_schedule: str = "cosine",  # "cosine", "plateau", "none"
        val_interval: int = 10,
        save_interval: int = 2,
        resume_from: str = None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        self.epochs = epochs
        self.alpha = alpha
        self.batch_size = batch_size
        self.fold = fold
        self.num_folds = num_folds
        self.val_interval = val_interval
        self.save_interval = save_interval
        self.use_amp = use_amp
        self.output_dir = output_dir

        set_seed(seed)

        # Create output directories
        self.fold_dir = os.path.join(output_dir, f"fold_{fold}")
        self.ckpt_dir = os.path.join(self.fold_dir, "checkpoints")
        self.log_dir = os.path.join(self.fold_dir, "logs")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # Save config
        config = {
            "data_root": data_root,
            "num_classes": num_classes,
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "alpha": alpha,
            "patch_size": list(patch_size),
            "fold": fold,
            "num_folds": num_folds,
            "mc_samples": mc_samples,
            "use_mc_refine": use_mc_refine,
            "seed": seed,
        }
        with open(os.path.join(self.fold_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        # ============================================================
        # Model: 3D-PMGNet
        # ============================================================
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

        # Count parameters
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[Model] Total parameters: {n_params / 1e6:.2f}M")
        print(f"[Model] MC+Refine: {use_mc_refine}, MC samples: {mc_samples}")

        self.start_epoch = 1

        # ============================================================
        # Data splits (5-fold CV)
        # ============================================================
        splits = create_cv_splits(data_root, num_folds=num_folds, seed=seed)
        train_ids, val_ids = splits[fold]
        print(f"[Data] Fold {fold}: train={len(train_ids)}, val={len(val_ids)}")

        # Datasets
        self.train_ds = LITSDataset(
            data_root, phase="train", case_list=train_ids,
            patch_size=patch_size, num_classes=num_classes,
        )
        self.val_ds = LITSDataset(
            data_root, phase="val", case_list=val_ids,
            patch_size=patch_size, num_classes=num_classes,
        )

        # DataLoaders
        self.train_loader = DataLoader(
            self.train_ds, batch_size=batch_size,
            shuffle=True, num_workers=num_workers,
            pin_memory=True, drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_ds, batch_size=1,  # val with batch=1 for full volume
            shuffle=False, num_workers=min(num_workers, 2),
            pin_memory=True,
        )

        # ============================================================
        # Loss
        # ============================================================
        self.dice_loss = DiceLoss(
            to_onehot_y=True, softmax=True,
            include_background=False,  # exclude background from Dice
        )
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)

        # ============================================================
        # Optimizer & Scheduler
        # ============================================================
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=1e-5,
        )
        self.scaler = GradScaler('cuda', enabled=use_amp)

        if lr_schedule == "cosine":
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=lr * 1e-3)
        elif lr_schedule == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, patience=50, verbose=True
            )
        else:
            self.scheduler = None

        # ============================================================
        # Resume from checkpoint (必须在 optimizer/scheduler 创建之后)
        # ============================================================
        if resume_from is not None:
            print(f"[Resume] Loading checkpoint from {resume_from}")
            ckpt = torch.load(resume_from, map_location=self.device)
            # 触发 lazy 模块的初始化（ProbPromptFusion 的 encoder/gate）
            dummy = torch.randn(1, 1, *patch_size, device=self.device)
            with torch.no_grad():
                self.model(dummy)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            self.start_epoch = ckpt.get("epoch", 0) + 1
            self.best_dice = ckpt.get("best_dice", 0.0)
            self.best_epoch = ckpt.get("best_epoch", 0)
            if "scheduler_state_dict" in ckpt and self.scheduler is not None:
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            print(f"[Resume] Restored epoch={ckpt.get('epoch')}, best_dice={self.best_dice:.4f}, lr={self.optimizer.param_groups[0]['lr']:.2e}")
        else:
            self.best_dice = 0.0
            self.best_epoch = 0

        # ============================================================
        # Logging
        # ============================================================
        self.writer = SummaryWriter(log_dir=self.log_dir)

        # CSV 日志：固定表头，追加写入
        self.csv_path = os.path.join(self.fold_dir, "training_log.csv")
        self._csv_fields = ["epoch", "lr",
                            "train_loss", "train_dice_1", "train_dice_2", "train_dice_avg",
                            "val_loss", "val_dice_1", "val_dice_2", "val_dice_avg"]

        print(f"[Setup] Device: {self.device}")
        print(f"[Setup] Output: {self.fold_dir}")
        print(f"[Setup] Training ready!")

    def compute_metrics(self, pred: np.ndarray, target: np.ndarray) -> dict:
        """
        Compute per-class Dice and overall metrics.

        Args:
            pred: (D, H, W) predicted labels
            target: (D, H, W) ground truth labels

        Returns:
            dict with per-class Dice scores
        """
        metrics = {}
        # Per-class Dice
        for c in range(1, self.num_classes):
            pm = (pred == c)
            tm = (target == c)
            inter = (pm & tm).sum()
            union = pm.sum() + tm.sum()
            metrics[f"dice_{c}"] = 2 * inter / (union + 1e-5)

        # Average Dice (excluding background)
        metrics["dice_avg"] = np.mean([
            metrics[f"dice_{c}"] for c in range(1, self.num_classes)
        ])

        return metrics

    def train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        metrics_accum = {f"dice_{c}": [] for c in range(1, self.num_classes)}
        metrics_accum["dice_avg"] = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:4d} [Train]", leave=False)
        for batch in pbar:
            imgs = batch["image"].to(self.device, non_blocking=True)       # (B, 1, D, H, W)
            lbls = batch["label"].squeeze(1).to(self.device, non_blocking=True)  # (B, D, H, W)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast('cuda', enabled=self.use_amp):
                out = self.model(imgs)  # (B, C, D, H, W)

                # Loss: alpha * Dice + (1-alpha) * CE
                loss_d = self.dice_loss(out, lbls.unsqueeze(1))
                loss_ce = self.ce_loss(out, lbls)
                loss = self.alpha * loss_d + (1 - self.alpha) * loss_ce

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

            # Compute batch metrics
            with torch.no_grad():
                pred = torch.argmax(out, dim=1).cpu().numpy()  # (B, D, H, W)
                tgt = lbls.cpu().numpy()
                for b in range(pred.shape[0]):
                    m = self.compute_metrics(pred[b], tgt[b])
                    for k, v in m.items():
                        metrics_accum[k].append(v)

            pbar.set_postfix(loss=f"{total_loss / (pbar.n + 1):.4f}")

        avg_loss = total_loss / len(self.train_loader)
        avg_metrics = {k: float(np.mean(v)) for k, v in metrics_accum.items() if v}
        return {"loss": avg_loss, **avg_metrics}

    @torch.no_grad()
    def validate(self, epoch: int = None):
        """Validate on validation set using sliding window."""
        self.model.eval()
        metrics_accum = {f"dice_{c}": [] for c in range(1, self.num_classes)}
        metrics_accum["dice_avg"] = []

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch:4d} [Val]  ", leave=False)
        for batch in pbar:
            imgs = batch["image"].to(self.device, non_blocking=True)
            lbls = batch["label"].squeeze(1).to(self.device, non_blocking=True)

            # For validation, use sliding window if volume is larger than patch
            out = self._sliding_window_inference(imgs)

            pred = torch.argmax(out, dim=1).cpu().numpy()
            tgt = lbls.cpu().numpy()

            for b in range(pred.shape[0]):
                m = self.compute_metrics(pred[b], tgt[b])
                for k, v in m.items():
                    metrics_accum[k].append(v)

        avg_metrics = {k: float(np.mean(v)) for k, v in metrics_accum.items() if v}
        return avg_metrics

    def _sliding_window_inference(self, img: torch.Tensor) -> torch.Tensor:
        """
        Sliding window inference for volumes larger than patch_size.

        Args:
            img: (B, 1, D, H, W) input volume

        Returns:
            (B, C, D, H, W) logits
        """
        patch_size = self.train_ds.patch_size
        _, _, D, H, W = img.shape
        pd, ph, pw = patch_size

        # If volume fits in patch, just forward
        if D <= pd and H <= ph and W <= pw:
            # Pad to patch size
            pad_d = max(pd - D, 0)
            pad_h = max(ph - H, 0)
            pad_w = max(pw - W, 0)
            img_padded = F.pad(img, (pad_w // 2, pad_w - pad_w // 2,
                                       pad_h // 2, pad_h - pad_h // 2,
                                       pad_d // 2, pad_d - pad_d // 2))
            out = self.model(img_padded)
            # Crop back
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                out = out[:, :,
                          pad_d // 2:pad_d // 2 + D,
                          pad_h // 2:pad_h // 2 + H,
                          pad_w // 2:pad_w // 2 + W]
            return out

        # Sliding window with 50% overlap
        overlap = 0.5
        stride_d = int(pd * (1 - overlap))
        stride_h = int(ph * (1 - overlap))
        stride_w = int(pw * (1 - overlap))

        # Compute output
        C = self.num_classes
        output = torch.zeros((1, C, D, H, W), device=img.device)
        count = torch.zeros((1, 1, D, H, W), device=img.device)

        # Gaussian weight kernel for blending
        kernel_d = self._gaussian_window(pd, device=img.device)
        kernel_h = self._gaussian_window(ph, device=img.device)
        kernel_w = self._gaussian_window(pw, device=img.device)
        weight = kernel_d[:, None, None] * kernel_h[None, :, None] * kernel_w[None, None, :]
        weight = weight.view(1, 1, pd, ph, pw)

        d_starts = list(range(0, D - pd + 1, stride_d))
        if d_starts[-1] < D - pd:
            d_starts.append(D - pd)
        h_starts = list(range(0, H - ph + 1, stride_h))
        if h_starts[-1] < H - ph:
            h_starts.append(H - ph)
        w_starts = list(range(0, W - pw + 1, stride_w))
        if w_starts[-1] < W - pw:
            w_starts.append(W - pw)

        for d0 in d_starts:
            for h0 in h_starts:
                for w0 in w_starts:
                    patch = img[:, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
                    pred = self.model(patch)
                    output[:, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += pred * weight
                    count[:, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] += weight

        output = output / count.clamp(min=1e-8)
        return output

    @staticmethod
    def _gaussian_window(size: int, sigma: float = 0.125, device: torch.device = None) -> torch.Tensor:
        """1D Gaussian window for blending in sliding window inference."""
        x = torch.arange(size, device=device, dtype=torch.float32)
        x = (x - (size - 1) / 2) / (size - 1)
        window = torch.exp(-0.5 * (x / sigma) ** 2)
        return window

    def save_checkpoint(self, epoch: int, is_best: bool = False, is_val: bool = False):
        """Save model checkpoint (latest 仅在验证 epoch 写入以节省磁盘 IO)。"""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_dice": self.best_dice,
        }
        if self.scheduler is not None and hasattr(self.scheduler, 'state_dict'):
            ckpt["scheduler_state_dict"] = self.scheduler.state_dict()

        # Regular checkpoint (每 save_interval 个 epoch)
        if epoch % self.save_interval == 0:
            path = os.path.join(self.ckpt_dir, f"epoch_{epoch:04d}.pth")
            torch.save(ckpt, path)

        # Best checkpoint
        if is_best:
            path = os.path.join(self.ckpt_dir, "best_model.pth")
            torch.save(ckpt, path)

        # Latest checkpoint (仅验证 epoch 写入，减少磁盘 IO)
        if is_val:
            path = os.path.join(self.ckpt_dir, "latest.pth")
            torch.save(ckpt, path)

    def log_to_csv(self, epoch: int, tr_result: dict, val_result: dict):
        """固定表头，追加一行。"""
        import csv
        row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
        for k in ("loss", "dice_1", "dice_2", "dice_avg"):
            row[f"train_{k}"] = tr_result.get(k, "")
            row[f"val_{k}"] = val_result.get(k, "")
        write_header = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._csv_fields)
            if write_header:
                w.writeheader()
            w.writerow(row)

    def run(self):
        """Main training loop."""
        print(f"\n{'='*60}")
        print(f"Training 3D-PMGNet on LITS - Fold {self.fold}/{self.num_folds - 1}")
        print(f"{'='*60}\n")

        for epoch in range(self.start_epoch, self.epochs + 1):
            # Training
            tr_result = self.train_epoch(epoch)

            # Validation
            if epoch % self.val_interval == 0:
                val_result = self.validate(epoch)
            else:
                val_result = {}

            # Learning rate scheduling
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    avg_dice = val_result.get("dice_avg", 0.0)
                    self.scheduler.step(avg_dice)
                else:
                    self.scheduler.step()

            # TensorBoard logging
            self.writer.add_scalar("Loss/train", tr_result["loss"], epoch)
            self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], epoch)
            for k, v in tr_result.items():
                if k != "loss":
                    self.writer.add_scalar(f"Train/{k}", v, epoch)
            for k, v in val_result.items():
                self.writer.add_scalar(f"Val/{k}", v, epoch)

            # Console output
            tr_str = f"Loss: {tr_result['loss']:.4f}"
            for k, v in tr_result.items():
                if k != "loss":
                    tr_str += f" | {k}: {v:.4f}"
            print(f"[Epoch {epoch:4d}/{self.epochs}] Train | {tr_str}")

            if val_result:
                val_str = " | ".join([f"{k}: {v:.4f}" for k, v in val_result.items()])
                print(f"[Epoch {epoch:4d}/{self.epochs}] Val   | {val_str}")

            # 记录到 CSV
            self.log_to_csv(epoch, tr_result, val_result)

            # Save best model
            if val_result:
                current_dice = val_result.get("dice_avg", 0.0)
                is_best = current_dice > self.best_dice
                if is_best:
                    self.best_dice = current_dice
                    self.best_epoch = epoch
                    print(f"  >>> New best model! Avg Dice: {self.best_dice:.4f} <<<")
            else:
                is_best = False

            # latest.pth 仅在验证 epoch 写入，减少磁盘 IO
            self.save_checkpoint(epoch, is_best=is_best, is_val=bool(val_result))

        # Training complete
        print(f"\n{'='*60}")
        print(f"Training complete! Best Dice: {self.best_dice:.4f} at epoch {self.best_epoch}")
        print(f"{'='*60}")

        self.writer.close()

        return {"best_dice": self.best_dice, "best_epoch": self.best_epoch}


def main():
    parser = argparse.ArgumentParser(
        description="Train 3D-PMGNet on LITS dataset"
    )
    # Data
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory of LITS dataset")
    parser.add_argument("--output_dir", type=str, default="./output_lits",
                        help="Output directory for checkpoints and logs")

    # Training
    parser.add_argument("--epochs", type=int, default=1000,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Dice loss weight (1-alpha = CE weight)")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")

    # CV
    parser.add_argument("--fold", type=int, default=0,
                        help="Cross-validation fold index (0-based)")
    parser.add_argument("--num_folds", type=int, default=5,
                        help="Number of CV folds")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    # Model
    parser.add_argument("--mc_samples", type=int, default=5,
                        help="Number of MC samples for probability refinement")
    parser.add_argument("--use_mc_refine", action="store_true", default=True,
                        help="Enable MC+Refine module")
    parser.add_argument("--no_mc_refine", action="store_false", dest="use_mc_refine",
                        help="Disable MC+Refine module")

    # Optimization
    parser.add_argument("--use_amp", action="store_true", default=True,
                        help="Use automatic mixed precision")
    parser.add_argument("--no_amp", action="store_false", dest="use_amp",
                        help="Disable AMP")
    parser.add_argument("--lr_schedule", type=str, default="cosine",
                        choices=["cosine", "plateau", "none"],
                        help="Learning rate schedule")

    # Checkpointing
    parser.add_argument("--val_interval", type=int, default=10,
                        help="Validate every N epochs")
    parser.add_argument("--save_interval", type=int, default=100,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Resume from checkpoint")

    args = parser.parse_args()

    # Print config
    print("\n" + "=" * 60)
    print("3D-PMGNet Training on LITS Dataset")
    print("=" * 60)
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print("=" * 60 + "\n")

    trainer = LITSTrainer(
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        alpha=args.alpha,
        num_workers=args.num_workers,
        fold=args.fold,
        num_folds=args.num_folds,
        mc_samples=args.mc_samples,
        use_mc_refine=args.use_mc_refine,
        seed=args.seed,
        use_amp=args.use_amp,
        lr_schedule=args.lr_schedule,
        val_interval=args.val_interval,
        save_interval=args.save_interval,
        resume_from=args.resume_from,
    )
    trainer.run()


def run_all_folds(data_root: str, output_dir: str = "./output_lits", **kwargs):
    """Run training on all 5 folds and aggregate results."""
    results = []
    for fold in range(5):
        print(f"\n{'#'*60}")
        print(f"# Running Fold {fold}")
        print(f"{'#'*60}")
        trainer = LITSTrainer(
            data_root=data_root,
            output_dir=output_dir,
            fold=fold,
            num_folds=5,
            **kwargs
        )
        result = trainer.run()
        results.append(result)

    # Aggregate
    print(f"\n{'='*60}")
    print("Cross-Validation Results:")
    for i, r in enumerate(results):
        print(f"  Fold {i}: Best Dice = {r['best_dice']:.4f} (epoch {r['best_epoch']})")
    avg = np.mean([r["best_dice"] for r in results])
    std = np.std([r["best_dice"] for r in results])
    print(f"  Average: {avg:.4f} ± {std:.4f}")
    print(f"{'='*60}")

    # Save summary
    summary = {
        "folds": results,
        "mean_dice": float(avg),
        "std_dice": float(std),
    }
    with open(os.path.join(output_dir, "cv_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    # Example usage:
    # Single fold:
    #   python train_lits.py --data_root /path/to/LITS --fold 0
    #
    # All folds (in a script):
    #   from train_lits import run_all_folds
    #   run_all_folds("/path/to/LITS", epochs=1000, batch_size=2)

    main()
