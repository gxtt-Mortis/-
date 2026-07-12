#!/usr/bin/env python3
"""
Step 2: Validate Prepared Data

Verifies the integrity of the nnU-Net dataset after preparation.
Checks: file existence, label values, shape consistency, spacing.

Usage:
    python scripts/02_check_data.py
    python scripts/02_check_data.py --dataset-id 100
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    NNUNET_RAW,
    DATASET_ID,
    DATASET_NAME,
    DATASET_FULL_NAME,
    LABEL_MAP,
    print_config,
)
from utils.nifti_utils import load_nifti, validate_nifti_pair, get_nifti_info


def main():
    parser = argparse.ArgumentParser(
        description="Check nnU-Net dataset integrity"
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=NNUNET_RAW / DATASET_FULL_NAME,
        help="Path to the nnU-Net dataset directory",
    )
    args = parser.parse_args()

    print_config()

    dataset_dir = Path(args.dataset_dir)

    # ── Check dataset.json ───────────────────────────────────────────
    json_path = dataset_dir / "dataset.json"
    if not json_path.exists():
        print(f"\n[ERROR] dataset.json not found at: {json_path}")
        print("Run 01_prepare_data.py first!")
        sys.exit(1)

    with open(json_path, "r") as f:
        dataset_json = json.load(f)

    print("\n" + "=" * 60)
    print("  DATASET.JSON")
    print("=" * 60)
    print(f"  Name:            {dataset_json['name']}")
    print(f"  Num training:    {dataset_json['numTraining']}")
    print(f"  Labels:          {dataset_json['labels']}")
    print(f"  Channel names:   {dataset_json['channel_names']}")
    print(f"  File ending:     {dataset_json['file_ending']}")

    # ── Check imagesTr ───────────────────────────────────────────────
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"

    if not images_tr.exists():
        print(f"\n[ERROR] imagesTr directory not found: {images_tr}")
        sys.exit(1)
    if not labels_tr.exists():
        print(f"\n[ERROR] labelsTr directory not found: {labels_tr}")
        sys.exit(1)

    image_files = sorted(images_tr.glob("*.nii.gz"))
    label_files = sorted(labels_tr.glob("*.nii.gz"))

    print(f"\n  imagesTr: {len(image_files)} files")
    print(f"  labelsTr: {len(label_files)} files")

    # ── Check pairing ────────────────────────────────────────────────
    # nnU-Net: imagesTr/CASE_XXX_0000.nii.gz ↔ labelsTr/CASE_XXX.nii.gz
    image_cases = set()
    for img_f in image_files:
        case_id = img_f.name.replace("_0000.nii.gz", "")
        image_cases.add(case_id)

    label_cases = set()
    for lbl_f in label_files:
        case_id = lbl_f.name.replace(".nii.gz", "")
        label_cases.add(case_id)

    paired = image_cases & label_cases
    unpaired_images = image_cases - label_cases
    unpaired_labels = label_cases - image_cases

    print(f"\n  Paired cases:       {len(paired)}")
    print(f"  Unpaired images:    {len(unpaired_images)}")
    print(f"  Unpaired labels:    {len(unpaired_labels)}")

    if unpaired_images:
        print(f"  [WARN] Unpaired images: {sorted(unpaired_images)}")
    if unpaired_labels:
        print(f"  [WARN] Unpaired labels: {sorted(unpaired_labels)}")

    # ── Validate each pair ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PER-CASE VALIDATION")
    print("=" * 60)

    all_valid = True
    spacing_summary = {}
    shape_summary = {}
    tumor_counts = []

    for case_id in sorted(paired):
        img_path = images_tr / f"{case_id}_0000.nii.gz"
        lbl_path = labels_tr / f"{case_id}.nii.gz"

        is_valid, issues = validate_nifti_pair(img_path, lbl_path, verbose=False)

        # Collect info
        try:
            img_info = get_nifti_info(img_path)
            lbl_info = get_nifti_info(lbl_path)

            shape_key = str(img_info["shape"])
            if shape_key not in shape_summary:
                shape_summary[shape_key] = 0
            shape_summary[shape_key] += 1

            spacing_key = f"{img_info['spacing'][0]:.2f}x{img_info['spacing'][1]:.2f}"
            if spacing_key not in spacing_summary:
                spacing_summary[spacing_key] = 0
            spacing_summary[spacing_key] += 1

            lbl_data, _ = load_nifti(lbl_path)
            tumor_counts.append(int(lbl_data.sum()))
        except:
            pass

        if not is_valid:
            all_valid = False
            print(f"  [FAIL] {case_id}: {issues}")
        # Uncomment for verbose output:
        # else:
        #     print(f"  [OK] {case_id}")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DATA SUMMARY")
    print("=" * 60)

    print(f"\n  Shapes found:")
    for shape, count in sorted(shape_summary.items(), key=lambda x: -x[1]):
        print(f"    {shape}: {count} cases")

    print(f"\n  In-plane spacings found:")
    for spacing, count in sorted(spacing_summary.items(), key=lambda x: -x[1]):
        print(f"    {spacing} mm: {count} cases")

    if tumor_counts:
        has_tumor = sum(1 for t in tumor_counts if t > 0)
        print(f"\n  Cases with tumor:    {has_tumor} / {len(tumor_counts)}")
        print(f"  Cases without tumor: {len(tumor_counts) - has_tumor}")

    # ── Check imagesTs (if exists) ───────────────────────────────────
    images_ts = dataset_dir / "imagesTs"
    if images_ts.exists():
        ts_files = list(images_ts.glob("*.nii.gz"))
        print(f"\n  imagesTs: {len(ts_files)} test files")

    # ── Final verdict ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_valid and len(paired) > 0:
        print("  ALL CHECKS PASSED")
        print(f"  Ready for preprocessing: python scripts/03_plan_and_preprocess.py")
    else:
        print("  ISSUES FOUND")
        if not all_valid:
            print("  Some cases failed validation. Review the errors above.")
        if len(paired) == 0:
            print("  No paired image-label cases found!")
    print("=" * 60)


if __name__ == "__main__":
    main()
