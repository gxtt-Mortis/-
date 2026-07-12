"""
LITS (Liver Tumor Segmentation) dataset with proper medical image preprocessing.

Reference: 3D-PMGNet paper settings for LITS dataset.
- Input: CT volumes, resampled to isotropic spacing
- HU windowing: [-200, 200]
- Normalization: min-max to [0, 1]
- Patch-based training: 128×128×128 random crops
- Classes: 0=background, 1=liver, 2=tumor
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk
import nibabel as nib
from torch.utils.data import Dataset
from typing import Tuple, Optional, Dict, List
from scipy.ndimage import zoom


# ============================================================
# Default LITS preprocessing parameters from the paper
# ============================================================
DEFAULT_TARGET_SPACING = (1.0, 1.0, 1.0)  # mm, isotropic
DEFAULT_WINDOW_MIN = -200   # HU
DEFAULT_WINDOW_MAX = 200    # HU
DEFAULT_PATCH_SIZE = (128, 128, 128)
DEFAULT_NUM_CLASSES = 3     # background, liver, tumor


def resample_volume(
    volume: np.ndarray,
    original_spacing: Tuple[float, ...],
    target_spacing: Tuple[float, ...] = DEFAULT_TARGET_SPACING,
    is_label: bool = False
) -> np.ndarray:
    """
    Resample a 3D volume to target spacing.

    Args:
        volume: 3D numpy array (D, H, W)
        original_spacing: original voxel spacing (z, y, x)
        target_spacing: target voxel spacing (z, y, x)
        is_label: if True, use nearest-neighbor interpolation

    Returns:
        resampled 3D numpy array
    """
    zoom_factors = tuple(o / t for o, t in zip(original_spacing, target_spacing))
    order = 0 if is_label else 3  # nearest for labels, cubic for images
    resampled = zoom(volume.astype(np.float32), zoom_factors, order=order)
    if is_label:
        resampled = np.round(resampled).astype(np.int64)
    return resampled


def clip_and_normalize(
    img: np.ndarray,
    window_min: float = DEFAULT_WINDOW_MIN,
    window_max: float = DEFAULT_WINDOW_MAX
) -> np.ndarray:
    """
    Apply HU windowing and min-max normalization to [0, 1].

    Args:
        img: CT volume (D, H, W), float32
        window_min: lower HU bound
        window_max: upper HU bound

    Returns:
        normalized volume in [0, 1]
    """
    img = np.clip(img, window_min, window_max)
    img = (img - window_min) / (window_max - window_min)
    return img.astype(np.float32)


def random_crop_3d(
    img: np.ndarray,
    seg: np.ndarray,
    patch_size: Tuple[int, int, int],
    fg_prob: float = 0.33
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Random crop with foreground sampling for tumor-aware training.

    Args:
        img: (D, H, W) image volume
        seg: (D, H, W) segmentation volume
        patch_size: (D, H, W) patch dimensions
        fg_prob: probability of foreground-centered crop

    Returns:
        cropped (img, seg)
    """
    d, h, w = img.shape
    pd, ph, pw = patch_size

    if d < pd or h < ph or w < pw:
        raise ValueError(f"Volume shape {(d,h,w)} is smaller than patch size {patch_size}")

    # Try foreground-guided crop
    if np.random.random() < fg_prob and seg.sum() > 0:
        fg_indices = np.argwhere(seg > 0)
        center = fg_indices[np.random.randint(len(fg_indices))]
        cd, ch, cw = center
    else:
        cd, ch, cw = d // 2, h // 2, w // 2

    # Compute crop start within valid bounds
    d0 = max(0, min(cd - pd // 2, d - pd))
    h0 = max(0, min(ch - ph // 2, h - ph))
    w0 = max(0, min(cw - pw // 2, w - pw))

    # Add random jitter
    d0 = np.random.randint(max(0, d0 - pd // 4), min(d0 + pd // 4, d - pd) + 1)
    h0 = np.random.randint(max(0, h0 - ph // 4), min(h0 + ph // 4, h - ph) + 1)
    w0 = np.random.randint(max(0, w0 - pw // 4), min(w0 + pw // 4, w - pw) + 1)

    img_crop = img[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw].copy()
    seg_crop = seg[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw].copy()

    return img_crop, seg_crop


class LITSDataset(Dataset):
    """
    LITS dataset for 3D-PMGNet.

    Expected directory structure:
        data_root/
            imagesTr/          # training CT volumes (image_XXX.nii.gz)
            labelsTr/          # training labels (label_XXX.nii.gz)
            imagesTs/          # (optional) test CT volumes

    Each label file should contain:
        0 = background
        1 = liver
        2 = tumor
    """

    def __init__(
        self,
        data_root: str,
        phase: str = "train",
        case_list: Optional[List[str]] = None,
        target_spacing: Tuple[float, ...] = DEFAULT_TARGET_SPACING,
        window_min: float = DEFAULT_WINDOW_MIN,
        window_max: float = DEFAULT_WINDOW_MAX,
        patch_size: Tuple[int, int, int] = DEFAULT_PATCH_SIZE,
        num_classes: int = DEFAULT_NUM_CLASSES,
        cache_mode: str = "none",  # "none", "disk", "memory"
        cache_dir: Optional[str] = None,
    ):
        """
        Args:
            data_root: root directory of LITS data
            phase: "train" or "val" or "test"
            case_list: optional list of case IDs for cross-validation
            target_spacing: resampling target spacing
            window_min, window_max: HU windowing range
            patch_size: patch size for random cropping during training
            num_classes: number of output classes
            cache_mode: preprocessing cache mode
            cache_dir: directory for disk caching
        """
        super().__init__()
        self.data_root = data_root
        self.phase = phase
        self.target_spacing = target_spacing
        self.window_min = window_min
        self.window_max = window_max
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.cache_mode = cache_mode

        # Set up directories
        if phase in ("train", "val"):
            self.img_dir = os.path.join(data_root, "imagesTr")
            self.seg_dir = os.path.join(data_root, "labelsTr")
        else:  # test
            self.img_dir = os.path.join(data_root, "imagesTs")
            self.seg_dir = None

        # Scan for cases
        all_cases = []
        for fname in sorted(os.listdir(self.img_dir)):
            if fname.startswith("image_") and fname.endswith((".nii", ".nii.gz")):
                case_id = fname.replace("image_", "").replace(".nii.gz", "").replace(".nii", "")
                all_cases.append(case_id)

        # Filter by case_list for cross-validation
        if case_list is not None:
            all_cases = [c for c in all_cases if c in case_list]

        self.case_ids = sorted(all_cases)

        # Preprocessing cache
        self._cache: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], Tuple]] = {}
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.case_ids)

    def _load_nifti(self, path: str, is_label: bool = False) -> np.ndarray:
        """Load a NIfTI file as a numpy array (D, H, W)."""
        try:
            img = sitk.ReadImage(path)
            spacing = img.GetSpacing()[::-1]  # (x,y,z) -> (z,y,x)
            arr = sitk.GetArrayFromImage(img)  # (D, H, W)
            if is_label:
                arr = arr.astype(np.int64)
            else:
                arr = arr.astype(np.float32)
            return arr, spacing
        except Exception:
            nb = nib.load(path)
            spacing = nb.header.get_zooms()[:3][::-1]  # (x,y,z) -> (z,y,x)
            data = nb.get_fdata()
            if is_label:
                data = data.astype(np.int64)
            else:
                data = data.astype(np.float32)
            arr = data.transpose(2, 1, 0)  # (X,Y,Z) -> (Z,Y,X)
            return arr, spacing

    def _preprocess(self, case_id: str) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple]:
        """Load and preprocess a single case. Returns (img, seg, original_spacing)."""
        # Check cache
        cache_key = f"{case_id}_{self.phase}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Disk cache
        if self.cache_dir and self.cache_mode == "disk":
            cache_path = os.path.join(self.cache_dir, f"{cache_key}.npz")
            if os.path.exists(cache_path):
                data = np.load(cache_path)
                img = data["img"]
                seg = data["seg"] if "seg" in data.files else None
                spacing = tuple(data["spacing"])
                return img, seg, spacing

        # Load image
        img_path = os.path.join(self.img_dir, f"image_{case_id}.nii.gz")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.img_dir, f"image_{case_id}.nii")
        img, spacing = self._load_nifti(img_path, is_label=False)

        # Load label (if available)
        seg = None
        if self.seg_dir is not None:
            seg_path = os.path.join(self.seg_dir, f"label_{case_id}.nii.gz")
            if not os.path.exists(seg_path):
                seg_path = os.path.join(self.seg_dir, f"label_{case_id}.nii")
            if os.path.exists(seg_path):
                seg, _ = self._load_nifti(seg_path, is_label=True)

        # Resample to target spacing
        if not np.allclose(spacing, self.target_spacing, atol=0.1):
            img = resample_volume(img, spacing, self.target_spacing, is_label=False)
            if seg is not None:
                seg = resample_volume(seg, spacing, self.target_spacing, is_label=True)

        # 跳过重复归一化：预处理已输出 [0,1]，再归一化会破坏对比度
        # img = clip_and_normalize(img, self.window_min, self.window_max)

        result = (img, seg, spacing)

        # Cache
        if self.cache_mode == "memory":
            self._cache[cache_key] = result
        elif self.cache_dir and self.cache_mode == "disk":
            os.makedirs(self.cache_dir, exist_ok=True)
            cache_path = os.path.join(self.cache_dir, f"{cache_key}.npz")
            save_dict = {"img": img, "spacing": np.array(spacing)}
            if seg is not None:
                save_dict["seg"] = seg
            np.savez_compressed(cache_path, **save_dict)

        return result

    def __getitem__(self, idx: int) -> Dict:
        case_id = self.case_ids[idx]
        img, seg, spacing = self._preprocess(case_id)

        if self.phase == "test":
            # For inference: return full volume as tensor (1, D, H, W)
            img_t = torch.from_numpy(img[None]).float()  # (1, D, H, W)
            return {"image": img_t, "case_id": case_id, "spacing": spacing}

        # Pad or crop to patch_size
        d, h, w = img.shape
        pd, ph, pw = self.patch_size

        # Pad if needed
        pad_d = max(pd - d, 0)
        pad_h = max(ph - h, 0)
        pad_w = max(pw - w, 0)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((pad_d // 2, pad_d - pad_d // 2),
                                (pad_h // 2, pad_h - pad_h // 2),
                                (pad_w // 2, pad_w - pad_w // 2)), mode='constant')
            if seg is not None:
                seg = np.pad(seg, ((pad_d // 2, pad_d - pad_d // 2),
                                    (pad_h // 2, pad_h - pad_h // 2),
                                    (pad_w // 2, pad_w - pad_w // 2)), mode='constant')

        # Random crop for training, center crop for validation
        if self.phase == "train":
            img_patch, seg_patch = random_crop_3d(img, seg, self.patch_size)
        else:
            # Center crop for validation
            d, h, w = img.shape
            d0 = (d - pd) // 2
            h0 = (h - ph) // 2
            w0 = (w - pw) // 2
            img_patch = img[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw].copy()
            seg_patch = seg[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw].copy() if seg is not None else None

        # Convert to tensors
        img_t = torch.from_numpy(img_patch[None]).float()  # (1, D, H, W)
        seg_t = torch.from_numpy(seg_patch[None].astype(np.int64)) if seg_patch is not None else None  # (1, D, H, W)

        return {"image": img_t, "label": seg_t, "case_id": case_id}


class LITSPatchDataset(Dataset):
    """
    Alternative: pre-extract patches and save them, then load from patches directory.
    Useful for large-scale training with fixed patch count per epoch.

    Not used by default; use LITSDataset with phase='train' for on-the-fly patching.
    """
    def __init__(
        self,
        patch_dir: str,
        phase: str = "train",
        num_classes: int = DEFAULT_NUM_CLASSES,
    ):
        self.patch_dir = patch_dir
        self.phase = phase
        self.num_classes = num_classes

        subdir = os.path.join(patch_dir, phase)
        self.patch_files = sorted([
            f for f in os.listdir(subdir) if f.endswith(".npz")
        ])

    def __len__(self):
        return len(self.patch_files)

    def __getitem__(self, idx):
        data = np.load(os.path.join(self.patch_dir, self.phase, self.patch_files[idx]))
        img = torch.from_numpy(data["img"][None]).float()
        seg = torch.from_numpy(data["seg"][None].astype(np.int64))
        return {"image": img, "label": seg, "case_id": self.patch_files[idx]}


def create_cv_splits(
    data_root: str,
    num_folds: int = 5,
    seed: int = 42
) -> List[Tuple[List[str], List[str]]]:
    """
    Create k-fold cross-validation splits for LITS dataset.

    Args:
        data_root: root directory containing imagesTr/
        num_folds: number of CV folds
        seed: random seed

    Returns:
        list of (train_ids, val_ids) tuples
    """
    img_dir = os.path.join(data_root, "imagesTr")
    all_cases = sorted([
        f.replace("image_", "").replace(".nii.gz", "").replace(".nii", "")
        for f in os.listdir(img_dir)
        if f.startswith("image_") and f.endswith((".nii", ".nii.gz"))
    ])

    np.random.seed(seed)
    indices = np.random.permutation(len(all_cases))
    fold_size = len(all_cases) // num_folds
    splits = []

    for fold in range(num_folds):
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < num_folds - 1 else len(all_cases)
        val_indices = indices[val_start:val_end]
        train_indices = np.concatenate([indices[:val_start], indices[val_end:]])

        train_ids = [all_cases[i] for i in train_indices]
        val_ids = [all_cases[i] for i in val_indices]
        splits.append((train_ids, val_ids))

    return splits


# ============================================================
# Self-test
# ============================================================
if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "./data/LITS"

    print("=== LITS Dataset Test ===")
    ds = LITSDataset(root, phase="train")
    print(f"Number of cases: {len(ds)}")
    if len(ds) > 0:
        sample = ds[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Label shape: {sample['label'].shape}")
        print(f"Case ID: {sample['case_id']}")
        print(f"Image range: [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
        unique_labels = torch.unique(sample['label'])
        print(f"Unique labels: {unique_labels.tolist()}")

    # Test CV splits
    splits = create_cv_splits(root, num_folds=5)
    for i, (train_ids, val_ids) in enumerate(splits):
        print(f"Fold {i}: train={len(train_ids)}, val={len(val_ids)}")
