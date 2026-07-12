#!/usr/bin/env python3
"""
Step 6: Evaluate Segmentation Results

Computes Dice, IoU, HD95, Sensitivity, Specificity for predictions
against ground truth labels.

Usage:
    # Evaluate predictions against test labels
    python scripts/06_evaluate.py -p /path/to/predictions -l /path/to/labels

    # If you used nnU-Net standard output, it auto-locates labels
    python scripts/06_evaluate.py

    # Save results to CSV
    python scripts/06_evaluate.py --output-csv results.csv
"""

import sys
import json
import argparse
import csv
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    NNUNET_RAW,
    NNUNET_RESULTS,
    DATASET_FULL_NAME,
    RESULTS_FIGURES_DIR,
    print_config,
)
from utils.metrics import evaluate_predictions, print_metrics_summary, plot_results
from utils.nifti_utils import load_nifti


def find_predictions_dir(results_dir: Path, config: str = "2d") -> Path:
    """Auto-locate the predictions directory under nnUNet_results."""
    dataset_dir = results_dir / DATASET_FULL_NAME
    if not dataset_dir.exists():
        return None

    # Look for the trainer directory
    trainer_dirs = list(dataset_dir.glob("nnUNetTrainer*"))
    if not trainer_dirs:
        return None

    # Look for the plans directory
    for td in trainer_dirs:
        plans_dirs = list(td.glob(f"nnUNetPlans__{config}*"))
        for pd in plans_dirs:
            pred_dir = pd / "predictions"
            if pred_dir.exists():
                return pred_dir
            # Check fold subdirectories
            for fold_dir in pd.glob("fold_*"):
                pred_dir = fold_dir / "predictions"
                if pred_dir.exists():
                    return pred_dir

    return None


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate liver tumor segmentation results"
    )
    parser.add_argument(
        "-p", "--pred-dir",
        type=Path,
        default=None,
        help="Directory containing prediction .nii.gz files",
    )
    parser.add_argument(
        "-l", "--label-dir",
        type=Path,
        default=None,
        help="Directory containing ground truth label .nii.gz files",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="2d",
        help="nnU-Net configuration used (default: 2d)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Save per-case metrics to CSV file",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating boxplot",
    )
    args = parser.parse_args()

    print_config()

    # ── Auto-locate predictions ──────────────────────────────────────
    if args.pred_dir:
        pred_dir = Path(args.pred_dir)
    else:
        pred_dir = find_predictions_dir(NNUNET_RESULTS, args.config)
        if pred_dir is None:
            print("\n[ERROR] Could not auto-locate predictions directory.")
            print("Specify it manually with: -p /path/to/predictions")
            sys.exit(1)
        print(f"\n  Auto-located predictions: {pred_dir}")

    if not pred_dir.exists():
        print(f"\n[ERROR] Predictions directory not found: {pred_dir}")
        sys.exit(1)

    # ── Auto-locate labels ───────────────────────────────────────────
    if args.label_dir:
        label_dir = Path(args.label_dir)
    else:
        # Default: labelsTr in the dataset
        label_dir = NNUNET_RAW / DATASET_FULL_NAME / "labelsTr"

    if not label_dir.exists():
        print(f"\n[ERROR] Labels directory not found: {label_dir}")
        print("Specify it manually with: -l /path/to/labels")
        sys.exit(1)

    # ── Find matching prediction-label pairs ─────────────────────────
    pred_files = {f.name.replace(".nii.gz", ""): f for f in pred_dir.glob("*.nii.gz")}
    label_files = {f.name.replace(".nii.gz", ""): f for f in label_dir.glob("*.nii.gz")}

    # Match cases: prediction CASE_XXX ↔ label CASE_XXX
    matched_cases = []
    for pred_id, pred_path in sorted(pred_files.items()):
        if pred_id in label_files:
            matched_cases.append(pred_id)
        else:
            print(f"  [WARN] No matching label for prediction: {pred_id}")

    if not matched_cases:
        print("\n[ERROR] No matching prediction-label pairs found!")
        print(f"  Predictions: {sorted(pred_files.keys())[:5]}...")
        print(f"  Labels:      {sorted(label_files.keys())[:5]}...")
        sys.exit(1)

    print(f"\n  Predictions: {pred_dir} ({len(pred_files)} files)")
    print(f"  Labels:      {label_dir} ({len(label_files)} files)")
    print(f"  Matched:     {len(matched_cases)} cases")

    # ── Evaluate ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PER-CASE METRICS")
    print("=" * 60)

    # Evaluate directly without the evaluate_predictions wrapper
    # since we already have paths matched
    results = {}
    for case_id in matched_cases:
        pred_path = pred_files[case_id]
        label_path = label_files[case_id]

        pred_data, _ = load_nifti(pred_path)
        gt_data, _ = load_nifti(label_path)

        # Handle shape mismatch
        if pred_data.shape != gt_data.shape:
            print(f"  [WARN] Shape mismatch for {case_id}: pred {pred_data.shape} vs gt {gt_data.shape}")
            min_shape = tuple(min(a, b) for a, b in zip(pred_data.shape, gt_data.shape))
            pred_data = pred_data[:min_shape[0], :min_shape[1], :min_shape[2]]
            gt_data = gt_data[:min_shape[0], :min_shape[1], :min_shape[2]]

        import nibabel as nib
        spacing = nib.load(str(pred_path)).header.get_zooms()

        from utils.metrics import compute_all_metrics
        metrics = compute_all_metrics(pred_data, gt_data, voxel_spacing=spacing)
        results[case_id] = metrics
        print(f"  {case_id}: Dice={metrics['Dice']:.4f}, IoU={metrics['IoU']:.4f}, HD95={metrics['HD95_mm']:.2f}mm")

    # ── Print summary ───────────────────────────────────────────────
    print_metrics_summary(results)

    # ── Save CSV ────────────────────────────────────────────────────
    if args.output_csv:
        csv_path = Path(args.output_csv)
        metric_names = list(results[list(results.keys())[0]].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["case_id"] + metric_names)
            for case_id, metrics in sorted(results.items()):
                row = [case_id] + [metrics[m] for m in metric_names]
                writer.writerow(row)
        print(f"\n  [OK] Per-case metrics saved to: {csv_path}")

    # ── Generate plot ────────────────────────────────────────────────
    if not args.no_plot:
        plot_results(results, RESULTS_FIGURES_DIR)

    # ── Summary in JSON ──────────────────────────────────────────────
    json_summary_path = RESULTS_FIGURES_DIR / "evaluation_summary.json"
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Build summary
    summary = {}
    for m in metric_names:
        vals = [results[c][m] for c in results if not np.isnan(results[c][m])]
        if vals:
            summary[m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

    with open(json_summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"  [OK] Summary JSON saved to: {json_summary_path}")

    print("\n" + "=" * 60)
    print("  EVALUATION COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
