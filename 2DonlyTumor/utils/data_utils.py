"""
Data preparation utilities for converting raw NIfTI data to nnU-Net format.
Supports generic image/label pairs AND MCT multi-phase data with liver ROI cropping.
"""

import shutil
import json
import re
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import nibabel as nib

from .nifti_utils import load_nifti, validate_nifti_pair, compute_tumor_statistics


# ═════════════════════════════════════════════════════════════════════════
#  MCT-specific: Liver ROI cropping
# ═════════════════════════════════════════════════════════════════════════

def get_liver_bbox(liver_mask: np.ndarray, margin: int = 15) -> Tuple[slice, slice, slice]:
    """
    Compute the bounding box of the liver from the liver mask, with margin.

    Args:
        liver_mask: 3D binary liver mask (0=background, 1=liver)
        margin: Voxels to expand the bounding box on each side

    Returns:
        (z_slice, y_slice, x_slice) for cropping
    """
    liver_bin = liver_mask > 0.5
    if liver_bin.sum() == 0:
        raise ValueError("Liver mask is empty — no liver voxels found!")

    zz, yy, xx = np.where(liver_bin)
    z_min, z_max = zz.min(), zz.max()
    y_min, y_max = yy.min(), yy.max()
    x_min, x_max = xx.min(), xx.max()

    # Apply margin, clamped to volume bounds
    D, H, W = liver_mask.shape
    z_min = max(0, z_min - margin)
    z_max = min(D - 1, z_max + margin)
    y_min = max(0, y_min - margin)
    y_max = min(H - 1, y_max + margin)
    x_min = max(0, x_min - margin)
    x_max = min(W - 1, x_max + margin)

    return (
        slice(z_min, z_max + 1),
        slice(y_min, y_max + 1),
        slice(x_min, x_max + 1),
    )


def crop_to_liver_roi(
    image: np.ndarray,
    liver_mask: np.ndarray,
    margin: int = 15,
) -> Tuple[np.ndarray, Tuple[slice, slice, slice]]:
    """
    Crop a CT image to the liver ROI based on the liver mask.

    Args:
        image: 3D CT image (any phase)
        liver_mask: 3D binary liver mask (same shape as image)
        margin: Voxels of margin around the liver

    Returns:
        (cropped_image, crop_slices) — crop_slices can be used to crop the label too
    """
    if image.shape != liver_mask.shape:
        raise ValueError(
            f"Shape mismatch: image {image.shape} vs liver mask {liver_mask.shape}"
        )

    z_slice, y_slice, x_slice = get_liver_bbox(liver_mask, margin)
    cropped = image[z_slice, y_slice, x_slice]
    return cropped, (z_slice, y_slice, x_slice)


# ═════════════════════════════════════════════════════════════════════════
#  MCT Dataset Scanner
# ═════════════════════════════════════════════════════════════════════════

def scan_mct_data(
    mct_dir: Path,
    phases: List[str] = None,
) -> List[Dict[str, Path]]:
    """
    Scan the MCT数据集 directory for patient folders.

    Expected structure:
        MCT数据集/
        └── 230218aXX/
            ├── NIFTI/
            │   ├── nc.nii.gz
            │   ├── art.nii.gz
            │   ├── pvp.nii.gz
            │   └── delay.nii.gz
            ├── liver_mask_pvp.nii.gz
            └── mask_pvp.nii.gz

    Args:
        mct_dir: Path to MCT数据集/
        phases: List of phase names to include (default: ["nc", "art", "pvp", "delay"])

    Returns:
        List of patient dicts with keys: patient_id, images, liver_mask, tumor_mask
    """
    if phases is None:
        phases = ["nc", "art", "pvp", "delay"]

    # Natural sort: "230218a2" before "230218a10"
    def _natural_key(p: Path) -> tuple:
        import re
        m = re.match(r'(\d+[a-zA-Z])(\d+)$', p.name)
        if m:
            return (m.group(1), int(m.group(2)))
        return (p.name, 0)

    patients = []
    dirs = sorted(
        [d for d in mct_dir.iterdir() if d.is_dir() and not d.name.startswith('.')],
        key=_natural_key,
    )

    for patient_dir in dirs:
        if not patient_dir.is_dir():
            continue
        if patient_dir.name.startswith("."):
            continue

        patient_id = patient_dir.name
        nifti_dir = patient_dir / "NIFTI"

        # Check for required files
        liver_mask = patient_dir / "liver_mask_pvp.nii.gz"
        tumor_mask = patient_dir / "mask_pvp.nii.gz"

        if not liver_mask.exists():
            print(f"  [WARN] {patient_id}: liver_mask_pvp.nii.gz not found, skipping")
            continue
        if not tumor_mask.exists():
            print(f"  [WARN] {patient_id}: mask_pvp.nii.gz not found, skipping")
            continue

        # Collect available phases
        phase_images = {}
        missing_phases = []
        for phase in phases:
            phase_file = nifti_dir / f"{phase}.nii.gz"
            if phase_file.exists():
                phase_images[phase] = phase_file
            else:
                missing_phases.append(phase)

        if missing_phases:
            print(f"  [WARN] {patient_id}: missing phases: {missing_phases}")

        if len(phase_images) == 0:
            print(f"  [WARN] {patient_id}: no phase images found, skipping")
            continue

        patients.append({
            "patient_id": patient_id,
            "images": phase_images,      # Dict[phase_name → Path]
            "liver_mask": liver_mask,
            "tumor_mask": tumor_mask,
        })

    return patients


# ═════════════════════════════════════════════════════════════════════════
#  Generic: Scan raw data folder for image/label pairs
# ═════════════════════════════════════════════════════════════════════════


def scan_raw_data(raw_dir: Path, img_suffix: str = "_image", lbl_suffix: str = "_label") -> List[Tuple[Path, Path]]:
    """
    Scan the raw data directory for image-label pairs.

    Supports multiple naming conventions:
    1. case_001_image.nii.gz / case_001_label.nii.gz
    2. case_001_0000.nii.gz / case_001.nii.gz (nnU-Net convention already)

    Args:
        raw_dir: Directory containing raw NIfTI files
        img_suffix: Suffix identifying image files
        lbl_suffix: Suffix identifying label files

    Returns:
        List of (image_path, label_path) tuples
    """
    nifti_files = sorted(raw_dir.glob("*.nii.gz"))

    pairs = []
    used_labels = set()

    for img_file in nifti_files:
        fname = img_file.name.replace(".nii.gz", "")

        # Try convention 1: *_image / *_label
        if fname.endswith(img_suffix):
            base = fname[: -len(img_suffix)]
            label_file = raw_dir / f"{base}{lbl_suffix}.nii.gz"
            if label_file.exists():
                pairs.append((img_file, label_file))
                used_labels.add(str(label_file))
            else:
                print(f"  [WARN] No label found for: {img_file.name}")
            continue

        # Try convention 2: *_0000.nii.gz (already nnU-Net style)
        if fname.endswith("_0000"):
            base = fname[: -len("_0000")]
            label_file = raw_dir / f"{base}.nii.gz"
            if label_file.exists():
                pairs.append((img_file, label_file))
                used_labels.add(str(label_file))
            continue

    # Find any label files without matching images
    for lbl_file in nifti_files:
        if str(lbl_file) not in used_labels:
            fname = lbl_file.name
            if lbl_suffix in fname or (not fname.endswith("_0000.nii.gz") and lbl_file not in [p[0] for p in pairs]):
                potential_img = raw_dir / fname.replace(lbl_suffix, img_suffix)
                if not potential_img.exists():
                    print(f"  [WARN] Orphan label file (no matching image): {lbl_file.name}")

    return pairs


def convert_to_nnunet_format(
    pairs: List[Tuple[Path, Path]],
    output_dir: Path,
    dataset_prefix: str = "LIVERTUMOR",
    validate: bool = True,
) -> List[str]:
    """
    Convert raw image-label pairs to nnU-Net naming convention and copy to output dir.

    nnU-Net format:
    - imagesTr/{prefix}_XXX_0000.nii.gz  (image)
    - labelsTr/{prefix}_XXX.nii.gz       (label)

    Args:
        pairs: List of (image_path, label_path)
        output_dir: nnU-Net dataset root (e.g., nnUNet_raw/Dataset100_LiverTumor)
        dataset_prefix: Prefix for case IDs (e.g., "LIVERTUMOR")
        validate: Whether to validate each pair

    Returns:
        List of case IDs that were successfully converted
    """
    images_dir = output_dir / "imagesTr"
    labels_dir = output_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    case_ids = []
    print("\n" + "=" * 60)
    print("  Converting data to nnU-Net format...")
    print("=" * 60)

    for idx, (img_path, lbl_path) in enumerate(pairs, start=1):
        if validate:
            is_valid, issues = validate_nifti_pair(img_path, lbl_path, verbose=False)
            if not is_valid:
                print(f"  [SKIP] {img_path.name}: {issues}")
                continue

        case_id = f"{dataset_prefix}_{idx:03d}"

        # Copy image → imagesTr/CASE_XXX_0000.nii.gz
        img_dest = images_dir / f"{case_id}_0000.nii.gz"
        img_data, img_affine = load_nifti(img_path)
        # Use nibabel to preserve header info
        import nibabel as nib
        src_img = nib.load(str(img_path))
        nib.save(src_img, str(img_dest))

        # Copy label → labelsTr/CASE_XXX.nii.gz
        lbl_dest = labels_dir / f"{case_id}.nii.gz"
        lbl_data, lbl_affine = load_nifti(lbl_path)
        # Ensure integer type for labels
        lbl_img = nib.Nifti1Image(
            lbl_data.astype(np.uint8), lbl_affine
        )
        nib.save(lbl_img, str(lbl_dest))

        case_ids.append(case_id)
        print(f"  [{idx:03d}/{len(pairs):03d}] {img_path.name} → {case_id}")

    print(f"\n  Successfully converted: {len(case_ids)} / {len(pairs)} cases")
    return case_ids


def create_dataset_json(
    dataset_dir: Path,
    dataset_name: str,
    labels: Dict[int, str],
    num_training: int,
    modality: str = "CT",
    file_ending: str = ".nii.gz",
    description: str = "",
) -> Dict:
    """
    Create dataset.json for nnU-Net V2.

    Args:
        dataset_dir: Path to the dataset root directory
        dataset_name: Name of the dataset
        labels: Dict mapping label_id → label_name
        num_training: Number of training cases
        modality: Modality name (CT, MR, etc.)
        file_ending: File extension for images
        description: Dataset description

    Returns:
        The dataset.json content as a dict
    """
    dataset_json = {
        "channel_names": {
            "0": modality,
        },
        "labels": {v: int(k) for k, v in labels.items()},
        "regions_class_order": [int(k) for k in labels.keys() if int(k) > 0],
        "numTraining": num_training,
        "file_ending": file_ending,
        "name": dataset_name,
        "description": description or f"Liver tumor segmentation dataset — {dataset_name}",
    }

    json_path = dataset_dir / "dataset.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=4, ensure_ascii=False)

    print(f"\n  [OK] dataset.json written to: {json_path}")
    print(f"       Training cases: {num_training}")
    print(f"       Labels: {labels}")

    return dataset_json


def split_train_test(
    case_ids: List[str],
    dataset_dir: Path,
    train_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Split cases into training and testing sets.

    When train_ratio == 1.0, all cases are used for training (nnU-Net 5-fold CV).

    Args:
        case_ids: List of case IDs
        dataset_dir: Dataset root directory
        train_ratio: Fraction of data for training
        seed: Random seed

    Returns:
        (train_ids, test_ids)
    """
    if train_ratio >= 1.0:
        print("\n  Using all cases for training (5-fold cross-validation)")
        return case_ids, []

    rng = np.random.RandomState(seed)
    indices = np.arange(len(case_ids))
    rng.shuffle(indices)

    n_train = max(1, int(len(case_ids) * train_ratio))
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    train_ids = [case_ids[i] for i in sorted(train_idx)]
    test_ids = [case_ids[i] for i in sorted(test_idx)]

    # Move test images to imagesTs/
    if test_ids:
        images_tr = dataset_dir / "imagesTr"
        labels_tr = dataset_dir / "labelsTr"
        images_ts = dataset_dir / "imagesTs"
        images_ts.mkdir(parents=True, exist_ok=True)

        for tid in test_ids:
            img_src = images_tr / f"{tid}_0000.nii.gz"
            img_dst = images_ts / f"{tid}_0000.nii.gz"
            if img_src.exists():
                shutil.move(str(img_src), str(img_dst))
            # Keep test labels in labelsTr for evaluation later
            # (nnU-Net uses labelsTs only if available)

    print(f"\n  Train/Test split: {len(train_ids)} / {len(test_ids)}")
    return train_ids, test_ids
