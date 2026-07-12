#!/usr/bin/env python3
"""
Step 1: Prepare Data for nnU-Net V2

Two modes:
  A) MCT mode (default): Reads MCT数据集/ patient folders, crops liver ROI using
     liver_mask_pvp.nii.gz, and prepares all phases as separate training cases.
     Tumor labels (mask_pvp.nii.gz) are shared across all phases.
  B) Generic mode: Reads data/raw/ for image-label pairs.

Usage:
    # MCT mode (default)
    python scripts/01_prepare_data.py

    # Generic mode
    python scripts/01_prepare_data.py --mode generic

    # MCT mode with custom settings
    python scripts/01_prepare_data.py --mode mct --margin 20 --phases nc pvp
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    MCT_DATA_DIR,
    RAW_DATA_DIR,
    NNUNET_RAW,
    DATASET_FULL_NAME,
    LABEL_MAP,
    TRAIN_SPLIT,
    RANDOM_SEED,
    LIVER_CROP_MARGIN,
    MCT_PHASES,
    MCT_PHASE_NAMES,
    setup_directories,
    print_config,
)
from utils.data_utils import (
    scan_raw_data,
    scan_mct_data,
    crop_to_liver_roi,
    convert_to_nnunet_format,
    create_dataset_json,
    split_train_test,
)
from utils.nifti_utils import load_nifti, validate_nifti_pair, compute_tumor_statistics


def process_mct_mode(args):
    """
    Process MCT data: crop liver ROI from each phase, share tumor labels.
    Generates one nnU-Net case per (patient, phase) pair.
    """
    mct_dir = Path(args.mct_dir)
    if not mct_dir.exists():
        print(f"\n[ERROR] MCT data directory not found: {mct_dir}")
        sys.exit(1)

    phases = args.phases if args.phases else MCT_PHASES
    margin = args.margin

    print("\n" + "=" * 60)
    print("  MCT DATA PREPARATION")
    print("=" * 60)
    print(f"  Source:      {mct_dir}")
    print(f"  Phases:      {phases} ({', '.join(MCT_PHASE_NAMES.get(p, p) for p in phases)})")
    print(f"  Crop margin: {margin} voxels")

    # ── Scan patient directories ─────────────────────────────────────
    patients = scan_mct_data(mct_dir, phases)

    if len(patients) == 0:
        print("\n[ERROR] No valid patient directories found!")
        sys.exit(1)

    print(f"\n  Found {len(patients)} patients with valid data.")

    # ── Setup output directories ─────────────────────────────────────
    dataset_dir = NNUNET_RAW / DATASET_FULL_NAME
    images_dir = dataset_dir / "imagesTr"
    labels_dir = dataset_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # ── Checkpoint: load progress if resuming ────────────────────────
    checkpoint_file = dataset_dir / ".prepare_checkpoint.json"
    completed = set()
    case_id = 1
    case_ids = []
    all_label_paths = []

    if checkpoint_file.exists() and not args.no_resume:
        import json as _json
        with open(checkpoint_file, "r") as f:
            ckpt = _json.load(f)
        completed = set(ckpt.get("completed", []))
        case_id = ckpt.get("next_case_id", 1)
        case_ids = ckpt.get("case_ids", [])
        print(f"\n  [RESUME] Found checkpoint: {len(completed)} cases already done, "
              f"resuming from case #{case_id}")
    elif args.no_resume and checkpoint_file.exists():
        print("\n  [FRESH START] --no-resume flag set, ignoring existing checkpoint")
        checkpoint_file.unlink()

    stats_per_phase = {p: {"voxels": 0, "slices_with_tumor": 0, "total_slices": 0} for p in phases}
    case_records = []  # for CSV mapping export

    for patient in patients:
        pid = patient["patient_id"]
        liver_mask_path = patient["liver_mask"]
        tumor_mask_path = patient["tumor_mask"]

        # Skip fully-completed patients
        all_phases_for_patient = [
            p for p in phases if p in patient["images"]
        ]
        expected_keys = {f"{pid}_{p}" for p in all_phases_for_patient}
        if expected_keys and expected_keys.issubset(completed):
            print(f"\n  [{pid}] ✓ Already complete, skipping...")
            case_id += len(all_phases_for_patient)
            continue

        print(f"\n  [{pid}] Loading liver mask and tumor mask...")

        # Load liver mask and tumor mask
        liver_data, liver_affine = load_nifti(liver_mask_path)
        tumor_data, tumor_affine = load_nifti(tumor_mask_path)

        # ── Shape alignment ──────────────────────────────────────────
        # MCT data can have mismatched z-extents between liver mask and tumor mask
        # (e.g., liver=105 slices, tumor=74 slices). Crop to common shape.
        if liver_data.shape != tumor_data.shape:
            print(f"    [ALIGN] Shape mismatch: liver {liver_data.shape} vs tumor {tumor_data.shape}")
            common_shape = tuple(min(a, b) for a, b in zip(liver_data.shape, tumor_data.shape))
            liver_data = liver_data[:common_shape[0], :common_shape[1], :common_shape[2]]
            tumor_data = tumor_data[:common_shape[0], :common_shape[1], :common_shape[2]]
            print(f"    [ALIGN] Both cropped to: {common_shape}")

        # Validate: tumor should be subset of liver
        tumor_in_liver = int(tumor_data[liver_data > 0.5].sum())
        tumor_total = int(tumor_data.sum())
        outside_liver = tumor_total - tumor_in_liver
        if outside_liver > 0:
            print(f"    [WARN] {outside_liver}/{tumor_total} tumor voxels outside liver mask — will clip to liver")
            tumor_data[liver_data < 0.5] = 0

        # Get liver bounding box (from liver mask)
        print(f"    Liver mask shape: {liver_data.shape}, "
              f"liver voxels: {int(liver_data.sum())}, "
              f"tumor voxels: {tumor_total}")

        for phase in phases:
            if phase not in patient["images"]:
                continue

            pair_key = f"{pid}_{phase}"
            if pair_key in completed:
                print(f"    → {phase} ({MCT_PHASE_NAMES.get(phase, phase)}) [already done, skip]")
                continue

            phase_path = patient["images"][phase]
            print(f"    → {phase} ({MCT_PHASE_NAMES.get(phase, phase)})")

            try:
                # Load phase image
                img_data, img_affine = load_nifti(phase_path)

                # Align image shape with liver mask (in case mask was cropped)
                if img_data.shape != liver_data.shape:
                    common = tuple(min(a, b) for a, b in zip(img_data.shape, liver_data.shape))
                    # Only crop if image is larger; skip if image is smaller than mask
                    if all(i >= c for i, c in zip(img_data.shape, common)):
                        img_data = img_data[:common[0], :common[1], :common[2]]
                        print(f"      [ALIGN] Image cropped {phase_path.name}: {img_data.shape}")
                    else:
                        print(f"      [SKIP] Image smaller than liver mask: {img_data.shape} vs {liver_data.shape}")
                        continue

                # ── Crop to liver ROI ────────────────────────────────
                img_cropped, crop_slices = crop_to_liver_roi(img_data, liver_data, margin)
                tumor_cropped = tumor_data[crop_slices]

                # Ensure tumor mask is binary
                tumor_cropped = (tumor_cropped > 0.5).astype(np.uint8)

                cropped_shape = img_cropped.shape
                print(f"      Original: {img_data.shape} → Cropped: {cropped_shape}, "
                      f"tumor voxels: {int(tumor_cropped.sum())}")

                # ── Save to nnU-Net format ───────────────────────────
                # Use patient_id + phase as case identifier for traceability
                nnunet_case = f"{pid}_{phase}"

                # Save image
                img_out_path = images_dir / f"{nnunet_case}_0000.nii.gz"
                img_nii = nib.Nifti1Image(img_cropped.astype(np.float32), img_affine)
                nib.save(img_nii, str(img_out_path))

                # Save label
                lbl_out_path = labels_dir / f"{nnunet_case}.nii.gz"
                lbl_nii = nib.Nifti1Image(tumor_cropped, img_affine)
                nib.save(lbl_nii, str(lbl_out_path))

                case_ids.append(nnunet_case)
                all_label_paths.append(lbl_out_path)
                completed.add(pair_key)

                # Record for CSV mapping
                case_records.append({
                    "case_id": nnunet_case,
                    "patient_id": pid,
                    "phase": phase,
                    "phase_name": MCT_PHASE_NAMES.get(phase, phase),
                    "original_shape": str(img_data.shape),
                    "cropped_shape": str(cropped_shape),
                    "tumor_voxels": int(tumor_cropped.sum()),
                })

                # Update stats
                stats_per_phase[phase]["total_slices"] += cropped_shape[2]
                for z in range(cropped_shape[2]):
                    if tumor_cropped[:, :, z].sum() > 0:
                        stats_per_phase[phase]["slices_with_tumor"] += 1
                stats_per_phase[phase]["voxels"] += int(tumor_cropped.sum())

                case_id += 1

                # ── Save checkpoint after each case ──────────────────
                import json as _json
                ckpt = {
                    "completed": sorted(completed),
                    "next_case_id": case_id,
                    "case_ids": case_ids,
                }
                with open(checkpoint_file, "w") as f:
                    _json.dump(ckpt, f)

            except Exception as e:
                print(f"      [ERROR] Failed to process: {e}")
                continue

    # Clean up checkpoint on successful completion
    if checkpoint_file.exists():
        checkpoint_file.unlink()
        print("\n  [OK] Checkpoint cleaned up (all cases completed).")

    # ── Print phase stats ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PER-PHASE STATISTICS")
    print("=" * 60)
    for phase in phases:
        s = stats_per_phase[phase]
        coverage = s["slices_with_tumor"] / max(s["total_slices"], 1)
        print(f"  {phase} ({MCT_PHASE_NAMES.get(phase, phase)}): "
              f"{s['total_slices']} slices, "
              f"tumor in {s['slices_with_tumor']} ({coverage:.1%}), "
              f"total tumor voxels: {s['voxels']}")

    # ── Split train/test ─────────────────────────────────────────────
    train_ids, test_ids = split_train_test(case_ids, dataset_dir, TRAIN_SPLIT, RANDOM_SEED)

    # ── Create dataset.json ──────────────────────────────────────────
    create_dataset_json(
        dataset_dir,
        DATASET_FULL_NAME,
        LABEL_MAP,
        num_training=len(train_ids),
        modality="CT",
        description=(
            f"Liver tumor segmentation on cropped liver ROIs. "
            f"MCT data ({len(patients)} patients, {len(phases)} phases: "
            f"{', '.join(phases)}). "
            f"Tumor labels shared from PVP annotation. "
            f"Liver ROI crop margin: {margin} voxels."
        ),
    )

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  MCT DATA PREPARATION COMPLETE!")
    print("=" * 60)
    print(f"  Patients:             {len(patients)}")
    print(f"  Phases per patient:   {len(phases)}")
    print(f"  Total cases:          {len(case_ids)}")
    print(f"  Training cases:       {len(train_ids)}")
    print(f"  Test cases:           {len(test_ids)}")
    print(f"  Cases with tumor:     {sum(1 for lp in all_label_paths if load_nifti(lp)[0].sum() > 0)}")
    print(f"  Cases without tumor:  {sum(1 for lp in all_label_paths if load_nifti(lp)[0].sum() == 0)}")

    # ── Export case mapping CSV ─────────────────────────────────────────
    import csv as _csv
    csv_path = dataset_dir / "case_mapping.csv"
    fieldnames = ["case_id", "patient_id", "phase", "phase_name",
                  "original_shape", "cropped_shape", "tumor_voxels"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = _csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(case_records)
    print(f"\n  [OK] Case mapping saved to: {csv_path}")


def process_generic_mode(args):
    """
    Generic mode: scan data/raw/ for image-label pairs.
    """
    raw_dir = Path(args.raw_dir)
    if not raw_dir.exists():
        print(f"\n[ERROR] Raw data directory not found: {raw_dir}")
        print("Please create this directory and place your NIfTI files there.")
        sys.exit(1)

    print("\n  Scanning for NIfTI image-label pairs...")
    pairs = scan_raw_data(raw_dir, args.img_suffix, args.lbl_suffix)

    if len(pairs) == 0:
        print("\n[ERROR] No image-label pairs found!")
        sys.exit(1)

    print(f"  Found {len(pairs)} pairs.")

    dataset_dir = NNUNET_RAW / DATASET_FULL_NAME
    case_ids = convert_to_nnunet_format(pairs, dataset_dir, validate=not args.no_validate)

    if len(case_ids) == 0:
        print("\n[ERROR] No valid cases after conversion!")
        sys.exit(1)

    train_ids, test_ids = split_train_test(case_ids, dataset_dir, TRAIN_SPLIT, RANDOM_SEED)

    create_dataset_json(
        dataset_dir,
        DATASET_FULL_NAME,
        LABEL_MAP,
        num_training=len(train_ids),
        modality="CT",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prepare liver tumor data for nnU-Net V2"
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        type=str,
        default="mct",
        choices=["mct", "generic"],
        help="Data source mode: 'mct' = MCT数据集/ patient folders (default), "
             "'generic' = data/raw/ image-label pairs",
    )

    # MCT mode arguments
    mct_group = parser.add_argument_group("MCT mode")
    mct_group.add_argument(
        "--mct-dir",
        type=Path,
        default=MCT_DATA_DIR,
        help=f"Path to MCT数据集/ (default: {MCT_DATA_DIR})",
    )
    mct_group.add_argument(
        "--phases",
        type=str,
        nargs="+",
        default=None,
        help="CT phases to include (default: nc art pvp delay)",
    )
    mct_group.add_argument(
        "--margin",
        type=int,
        default=LIVER_CROP_MARGIN,
        help=f"Margin in voxels around liver ROI (default: {LIVER_CROP_MARGIN})",
    )

    # Generic mode arguments
    generic_group = parser.add_argument_group("Generic mode")
    generic_group.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help=f"Directory with raw NIfTI files (default: {RAW_DATA_DIR})",
    )
    generic_group.add_argument(
        "--img-suffix", type=str, default="_image",
        help="Suffix for image files (default: _image)",
    )
    generic_group.add_argument(
        "--lbl-suffix", type=str, default="_label",
        help="Suffix for label files (default: _label)",
    )

    # Common arguments
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore checkpoint and start fresh (MCT mode only)",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=TRAIN_SPLIT,
        help="Fraction of data for training (default: 1.0 = all 5-fold CV)",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip pair validation (generic mode only)",
    )

    args = parser.parse_args()

    # ── Setup ────────────────────────────────────────────────────────
    print_config()
    setup_directories()

    if args.mode == "mct":
        process_mct_mode(args)
    else:
        process_generic_mode(args)

    print(f"\n  Next step: python scripts/02_check_data.py")
    print(f"  Then:       python scripts/03_plan_and_preprocess.py")


if __name__ == "__main__":
    main()
