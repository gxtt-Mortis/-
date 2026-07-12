"""
Segmentation evaluation metrics for liver tumor segmentation.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .nifti_utils import load_nifti


def compute_dice(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Dice similarity coefficient.

    Dice = 2 * |pred ∩ gt| / (|pred| + |gt|)

    Args:
        pred: Binary prediction mask
        gt: Binary ground truth mask
        smooth: Smoothing factor to avoid division by zero

    Returns:
        Dice coefficient [0, 1]
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    intersection = (pred & gt).sum()
    dice = (2.0 * intersection + smooth) / (pred.sum() + gt.sum() + smooth)
    return float(dice)


def compute_iou(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Intersection over Union (Jaccard index).

    IoU = |pred ∩ gt| / |pred ∪ gt|

    Args:
        pred: Binary prediction mask
        gt: Binary ground truth mask
        smooth: Smoothing factor

    Returns:
        IoU [0, 1]
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    iou = (intersection + smooth) / (union + smooth)
    return float(iou)


def compute_hd95(
    pred: np.ndarray,
    gt: np.ndarray,
    voxel_spacing: Optional[Tuple[float, ...]] = None,
) -> float:
    """
    Compute 95th percentile Hausdorff Distance.

    Uses medpy if available; otherwise falls back to a simple implementation.

    Args:
        pred: Binary prediction mask
        gt: Binary ground truth mask
        voxel_spacing: Voxel spacing (z, y, x). If None, spacing is assumed (1,1,1).

    Returns:
        HD95 in mm
    """
    try:
        from medpy.metric.binary import hd95 as medpy_hd95

        if voxel_spacing is not None:
            spacing = voxel_spacing
        else:
            spacing = (1.0, 1.0, 1.0)

        # Ensure binary
        pred_bin = pred.astype(bool)
        gt_bin = gt.astype(bool)

        # If either is empty, return NaN
        if pred_bin.sum() == 0 or gt_bin.sum() == 0:
            return float("nan")

        return float(medpy_hd95(pred_bin, gt_bin, voxelspacing=spacing))

    except ImportError:
        # Fallback: simple surface distance (not true HD95, but gives an estimate)
        return compute_simple_hd(pred, gt)


def compute_simple_hd(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Simple Hausdorff distance approximation (no percentile filtering).

    Args:
        pred: Binary prediction mask
        gt: Binary ground truth mask

    Returns:
        Approximate Hausdorff distance
    """
    from scipy.ndimage import distance_transform_edt

    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")

    # Distance from pred boundary to gt boundary
    dt_pred = distance_transform_edt(~pred)
    dt_gt = distance_transform_edt(~gt)

    # Surface voxels of gt
    gt_surface = gt & (distance_transform_edt(gt) == 1)
    pred_surface = pred & (distance_transform_edt(pred) == 1)

    if gt_surface.sum() == 0 or pred_surface.sum() == 0:
        return float("nan")

    hd_gt_to_pred = dt_pred[gt_surface].max() if gt_surface.sum() > 0 else 0
    hd_pred_to_gt = dt_gt[pred_surface].max() if pred_surface.sum() > 0 else 0

    return float(max(hd_gt_to_pred, hd_pred_to_gt))


def compute_sensitivity(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute sensitivity (recall) = TP / (TP + FN).

    Args:
        pred: Binary prediction mask
        gt: Binary ground truth mask
        smooth: Smoothing factor

    Returns:
        Sensitivity [0, 1]
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    tp = (pred & gt).sum()
    fn = (~pred & gt).sum()

    return float((tp + smooth) / (tp + fn + smooth))


def compute_specificity(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute specificity = TN / (TN + FP).

    Args:
        pred: Binary prediction mask
        gt: Binary ground truth mask
        smooth: Smoothing factor

    Returns:
        Specificity [0, 1]
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    tn = (~pred & ~gt).sum()
    fp = (pred & ~gt).sum()

    return float((tn + smooth) / (tn + fp + smooth))


def compute_all_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    voxel_spacing: Optional[Tuple[float, ...]] = None,
) -> Dict[str, float]:
    """
    Compute all segmentation metrics.

    Args:
        pred: Binary prediction mask
        gt: Binary ground truth mask
        voxel_spacing: Voxel spacing for HD95

    Returns:
        Dict with Dice, IoU, HD95, Sensitivity, Specificity
    """
    # Ensure binary
    pred_bin = (pred > 0.5).astype(np.uint8)
    gt_bin = (gt > 0.5).astype(np.uint8)

    tp = int((pred_bin & gt_bin).sum())
    fp = int((pred_bin & ~gt_bin).sum())
    fn = int((~pred_bin & gt_bin).sum())
    tn = int((~pred_bin & ~gt_bin).sum())

    metrics = {
        "Dice": compute_dice(pred_bin, gt_bin),
        "IoU": compute_iou(pred_bin, gt_bin),
        "HD95_mm": compute_hd95(pred_bin, gt_bin, voxel_spacing),
        "Sensitivity": compute_sensitivity(pred_bin, gt_bin),
        "Specificity": compute_specificity(pred_bin, gt_bin),
        "TP_voxels": tp,
        "FP_voxels": fp,
        "FN_voxels": fn,
        "TN_voxels": tn,
        "Precision": tp / (tp + fp + 1e-6),
        "F1": 2 * tp / (2 * tp + fp + fn + 1e-6),
    }

    return metrics


def evaluate_predictions(
    pred_dir: Path,
    label_dir: Path,
    case_ids: List[str],
) -> Dict[str, Dict]:
    """
    Evaluate predictions against ground truth for multiple cases.

    Args:
        pred_dir: Directory containing prediction .nii.gz files
        label_dir: Directory containing ground truth label .nii.gz files
        case_ids: List of case IDs to evaluate

    Returns:
        Dict mapping case_id → metrics dict
    """
    results = {}
    for cid in case_ids:
        pred_path = pred_dir / f"{cid}.nii.gz"
        label_path = label_dir / f"{cid}.nii.gz"

        if not pred_path.exists():
            print(f"  [SKIP] Prediction not found: {pred_path}")
            continue
        if not label_path.exists():
            print(f"  [SKIP] Label not found: {label_path}")
            continue

        pred_data, _ = load_nifti(pred_path)
        gt_data, _ = load_nifti(label_path)

        # Handle shape mismatch (pred might be a subset)
        if pred_data.shape != gt_data.shape:
            print(f"  [WARN] Shape mismatch for {cid}: pred {pred_data.shape} vs gt {gt_data.shape}")
            # Use the smaller shape
            min_shape = tuple(min(a, b) for a, b in zip(pred_data.shape, gt_data.shape))
            pred_data = pred_data[: min_shape[0], : min_shape[1], : min_shape[2]]
            gt_data = gt_data[: min_shape[0], : min_shape[1], : min_shape[2]]

        import nibabel as nib
        spacing = nib.load(str(pred_path)).header.get_zooms()

        metrics = compute_all_metrics(pred_data, gt_data, voxel_spacing=spacing)
        results[cid] = metrics
        print(f"  {cid}: Dice={metrics['Dice']:.4f}, IoU={metrics['IoU']:.4f}, HD95={metrics['HD95_mm']:.2f}mm")

    return results


def print_metrics_summary(results: Dict[str, Dict]):
    """
    Print summary statistics across all cases.

    Args:
        results: Dict mapping case_id → metrics dict from evaluate_predictions()
    """
    if not results:
        print("\n  No results to summarize.")
        return

    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)

    metric_names = list(results[list(results.keys())[0]].keys())
    all_values = {m: [] for m in metric_names}

    for case_id, metrics in results.items():
        for m in metric_names:
            v = metrics[m]
            if not np.isnan(v):
                all_values[m].append(v)

    for m in metric_names:
        vals = np.array(all_values[m])
        if len(vals) > 0:
            print(f"\n  {m}:")
            print(f"    Mean ± Std:  {vals.mean():.4f} ± {vals.std():.4f}")
            print(f"    Median:      {np.median(vals):.4f}")
            print(f"    Range:       [{vals.min():.4f}, {vals.max():.4f}]")
        else:
            print(f"\n  {m}: No valid values")

    # Best and worst cases by Dice
    dice_vals = {cid: r["Dice"] for cid, r in results.items() if not np.isnan(r["Dice"])}
    if dice_vals:
        best = max(dice_vals, key=dice_vals.get)
        worst = min(dice_vals, key=dice_vals.get)
        print(f"\n  Best case (Dice):  {best} = {dice_vals[best]:.4f}")
        print(f"  Worst case (Dice): {worst} = {dice_vals[worst]:.4f}")

    print("=" * 60)


def plot_results(
    results: Dict[str, Dict],
    output_dir: Path,
    filename: str = "evaluation_boxplot.png",
):
    """
    Generate a boxplot of Dice and IoU scores.

    Args:
        results: Dict mapping case_id → metrics dict
        output_dir: Directory to save the plot
        filename: Output filename
    """
    try:
        import matplotlib.pyplot as plt

        dice_vals = [r["Dice"] for r in results.values() if not np.isnan(r["Dice"])]
        iou_vals = [r["IoU"] for r in results.values() if not np.isnan(r["IoU"])]

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        axes[0].boxplot(dice_vals)
        axes[0].set_title("Dice Score")
        axes[0].set_ylabel("Dice")
        axes[0].set_ylim(0, 1)
        axes[0].axhline(y=np.mean(dice_vals), color="r", linestyle="--", label=f"Mean={np.mean(dice_vals):.3f}")
        axes[0].legend()

        axes[1].boxplot(iou_vals)
        axes[1].set_title("IoU Score")
        axes[1].set_ylabel("IoU")
        axes[1].set_ylim(0, 1)
        axes[1].axhline(y=np.mean(iou_vals), color="r", linestyle="--", label=f"Mean={np.mean(iou_vals):.3f}")
        axes[1].legend()

        fig.suptitle("Liver Tumor Segmentation Results", fontsize=14)
        plt.tight_layout()

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  [OK] Boxplot saved to: {output_path}")

    except ImportError:
        print("\n  [WARN] matplotlib not available; skipping plot generation.")
