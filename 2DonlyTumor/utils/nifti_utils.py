"""
NIfTI file I/O and validation utilities.
"""

import nibabel as nib
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional


def load_nifti(filepath: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a NIfTI file and return (data_array, affine_matrix).

    Args:
        filepath: Path to .nii or .nii.gz file

    Returns:
        (data, affine) tuple
    """
    img = nib.load(str(filepath))
    data = img.get_fdata()
    affine = img.affine
    return data, affine


def save_nifti(data: np.ndarray, affine: np.ndarray, filepath: Path):
    """
    Save a numpy array as a NIfTI file.

    Args:
        data: 3D numpy array
        affine: Affine transformation matrix
        filepath: Output path
    """
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    nib.save(img, str(filepath))


def get_nifti_info(filepath: Path) -> Dict:
    """
    Get metadata about a NIfTI file.

    Args:
        filepath: Path to .nii/.nii.gz file

    Returns:
        Dict with keys: shape, spacing, dtype, min, max, unique_labels
    """
    data, affine = load_nifti(filepath)
    img = nib.load(str(filepath))

    spacing = tuple(img.header.get_zooms())

    return {
        "filepath": str(filepath),
        "shape": data.shape,
        "spacing": spacing,
        "dtype": str(data.dtype),
        "min": float(data.min()),
        "max": float(data.max()),
        "unique_values": sorted([int(v) for v in np.unique(data)]),
        "voxel_count": int(np.prod(data.shape)),
    }


def is_binary_mask(data: np.ndarray, tolerance: float = 0.01) -> bool:
    """
    Check if a numpy array is a binary mask (only contains 0 and 1 values).

    Args:
        data: Numpy array
        tolerance: Tolerance for floating point comparison

    Returns:
        True if only 0 and 1 values found
    """
    unique = np.unique(data)
    expected = [0, 1]
    if len(unique) > len(expected):
        return False
    for u in unique:
        if not any(abs(u - e) < tolerance for e in expected):
            return False
    return True


def validate_nifti_pair(
    image_path: Path,
    label_path: Path,
    verbose: bool = True,
) -> Tuple[bool, list]:
    """
    Validate an image-label pair for nnU-Net compatibility.

    Checks:
    1. Both files exist and are readable
    2. Same spatial dimensions
    3. Label is binary (0/1 only)
    4. No NaN or Inf values in image

    Args:
        image_path: Path to image NIfTI
        label_path: Path to label NIfTI
        verbose: Print validation messages

    Returns:
        (is_valid, list_of_issues)
    """
    issues = []

    # Check file existence
    if not image_path.exists():
        issues.append(f"Image file missing: {image_path}")
        return False, issues
    if not label_path.exists():
        issues.append(f"Label file missing: {label_path}")
        return False, issues

    try:
        # Load files
        img_data, img_affine = load_nifti(image_path)
        lbl_data, lbl_affine = load_nifti(label_path)

        # Check dimensions match
        if img_data.shape != lbl_data.shape:
            issues.append(
                f"Shape mismatch: image {img_data.shape} vs label {lbl_data.shape}"
            )

        # Check label is binary
        if not is_binary_mask(lbl_data):
            unique = sorted(np.unique(lbl_data).tolist())
            issues.append(f"Label is not binary. Unique values: {unique}")

        # Check for NaN/Inf in image
        if np.any(np.isnan(img_data)):
            issues.append("Image contains NaN values")
        if np.any(np.isinf(img_data)):
            issues.append("Image contains Inf values")

        # Check orientation consistency
        if img_affine.shape != (4, 4) or lbl_affine.shape != (4, 4):
            issues.append("Invalid affine matrix shape")

        # Check for empty slices (all zeros in some slices is OK for CT)
        # But check if label has at least SOME tumor pixels
        if lbl_data.sum() == 0:
            issues.append("Label is entirely empty (no tumor pixels)")

        if verbose and len(issues) == 0:
            print(f"  [OK] {image_path.name} / {label_path.name}")
        elif verbose:
            for issue in issues:
                print(f"  [WARN] {image_path.name}: {issue}")

        return len(issues) == 0, issues

    except Exception as e:
        issues.append(f"Failed to load: {e}")
        return False, issues


def compute_tumor_statistics(label_paths: list) -> Dict:
    """
    Compute statistics about tumor masks across all cases.

    Args:
        label_paths: List of paths to label NIfTI files

    Returns:
        Dict with tumor volume stats
    """
    tumor_volumes_ml = []
    tumor_voxel_counts = []
    total_slices = 0
    tumor_slices = 0

    for lp in label_paths:
        data, _ = load_nifti(lp)
        voxel_volume_ml = np.prod(nib.load(str(lp)).header.get_zooms()) / 1000.0

        tumor_voxels = int(data.sum())
        tumor_volumes_ml.append(tumor_voxels * voxel_volume_ml)
        tumor_voxel_counts.append(tumor_voxels)

        # Count slices with tumor
        for z in range(data.shape[2]):
            total_slices += 1
            if data[:, :, z].sum() > 0:
                tumor_slices += 1

    stats = {
        "num_cases": len(label_paths),
        "tumor_volume_ml": {
            "mean": np.mean(tumor_volumes_ml),
            "std": np.std(tumor_volumes_ml),
            "min": np.min(tumor_volumes_ml),
            "max": np.max(tumor_volumes_ml),
            "median": np.median(tumor_volumes_ml),
        },
        "tumor_voxels": {
            "mean": np.mean(tumor_voxel_counts),
            "std": np.std(tumor_voxel_counts),
            "min": np.min(tumor_voxel_counts),
            "max": np.max(tumor_voxel_counts),
        },
        "slice_coverage": tumor_slices / max(total_slices, 1),
        "cases_without_tumor": sum(1 for v in tumor_voxel_counts if v == 0),
    }

    return stats
