"""
Global configuration for Liver Tumor Segmentation with nnU-Net V2.
All paths and parameters are centralized here.
"""

import os
from pathlib import Path

# ── Project Root ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# ── Data Paths ────────────────────────────────────────────────────────────
# MCT raw data directory (original DICOM + NIfTI from hospital)
MCT_DATA_DIR = PROJECT_ROOT / "MCT数据集"

# Raw data directory — place your NIfTI files here (for generic use)
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# nnU-Net standard directories
NNUNET_RAW = PROJECT_ROOT / "nnUNet_raw"
NNUNET_PREPROCESSED = PROJECT_ROOT / "nnUNet_preprocessed"
NNUNET_RESULTS = PROJECT_ROOT / "nnUNet_results"

# ── Liver ROI Cropping ─────────────────────────────────────────────────────
# Margin (in voxels) to add around liver bounding box when cropping
# 0 = tight crop around liver; 10-20 = include some surrounding context
LIVER_CROP_MARGIN = 15  # voxels

# Phases to include in training
# MCT data: nc=平扫, art=动脉期, pvp=门脉期, delay=延迟期
MCT_PHASES = ["nc", "art", "pvp", "delay"]

# Phase display names
MCT_PHASE_NAMES = {
    "nc": "平扫",
    "art": "动脉期",
    "pvp": "门脉期",
    "delay": "延迟期",
}

# ── Dataset Configuration ─────────────────────────────────────────────────
DATASET_ID = 100
DATASET_NAME = "LiverTumor"
DATASET_FULL_NAME = f"Dataset{DATASET_ID}_{DATASET_NAME}"

# ── Label Definitions ─────────────────────────────────────────────────────
# Binary segmentation: background = 0, tumor = 1
LABEL_MAP = {
    0: "background",
    1: "tumor",
}

# ── GPU Configuration ─────────────────────────────────────────────────────
# Adjust based on your GPU:
#   RTX 4070 Ti (12 GB) → 2D only, no special settings needed
#   RTX 3090/4090 (24 GB) → 2D or 3d_lowres
#   A6000 (48 GB) → 2D or 3d_fullres
GPU_VRAM_GB = 12  # RTX 4070 Ti

# ── nnU-Net Configuration ─────────────────────────────────────────────────
# 2D training (as requested — all 3D volumes are sliced into 2D)
# For 12 GB VRAM (RTX 4070 Ti): 2D is ideal, each slice ~512x512, very low memory
TRAINER = "nnUNetTrainer"  # Use default trainer for 2D

# Training folds (5-fold cross-validation is the nnU-Net default)
FOLDS = (0, 1, 2, 3, 4)

# Number of training epochs — leave as None to use nnU-Net defaults (1000)
MAX_EPOCHS = None

# ── Data Splitting ────────────────────────────────────────────────────────
# Fraction of data for training (rest for testing)
# Set to 1.0 to use the default nnU-Net 5-fold CV on all data
TRAIN_SPLIT = 1.0

# Random seed for reproducibility
RANDOM_SEED = 42

# ── Preprocessing ─────────────────────────────────────────────────────────
# nnU-Net handles preprocessing automatically via plan_and_preprocess.
# These settings control which plans are generated.

# Number of processes for data preprocessing
# 12 GB GPU: 4-8 is safe; lower if CPU RAM < 32 GB
NUM_PROCESSES = 4

# ── Inference ─────────────────────────────────────────────────────────────
# Checkpoint to use for inference
# "checkpoint_final" or "checkpoint_best"
INFERENCE_CHECKPOINT = "checkpoint_best"

# ── Output Visualization ──────────────────────────────────────────────────
RESULTS_FIGURES_DIR = PROJECT_ROOT / "results_figures"

# ── Set Environment Variables for nnU-Net ─────────────────────────────────
os.environ["nnUNet_raw"] = str(NNUNET_RAW)
os.environ["nnUNet_preprocessed"] = str(NNUNET_PREPROCESSED)
os.environ["nnUNet_results"] = str(NNUNET_RESULTS)


def setup_directories():
    """Create all required directories."""
    dirs = [
        RAW_DATA_DIR,
        NNUNET_RAW / DATASET_FULL_NAME / "imagesTr",
        NNUNET_RAW / DATASET_FULL_NAME / "labelsTr",
        NNUNET_RAW / DATASET_FULL_NAME / "imagesTs",
        NNUNET_PREPROCESSED,
        NNUNET_RESULTS,
        RESULTS_FIGURES_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print(f"[OK] All directories created under: {PROJECT_ROOT}")


def print_config():
    """Print the current configuration."""
    print("=" * 60)
    print("  Liver Tumor Segmentation — nnU-Net V2 Configuration")
    print("=" * 60)
    print(f"  Project root:         {PROJECT_ROOT}")
    print(f"  Raw data dir:         {RAW_DATA_DIR}")
    print(f"  nnUNet raw:           {NNUNET_RAW}")
    print(f"  nnUNet preprocessed:  {NNUNET_PREPROCESSED}")
    print(f"  nnUNet results:       {NNUNET_RESULTS}")
    print(f"  Dataset:              {DATASET_FULL_NAME} (ID={DATASET_ID})")
    print(f"  Trainer:              {TRAINER} (2D)")
    print(f"  Labels:               {LABEL_MAP}")
    print(f"  Folds:                {FOLDS}")
    print(f"  Max epochs:           {MAX_EPOCHS or 'nnU-Net default (1000)'}")
    print(f"  Random seed:          {RANDOM_SEED}")
    print(f"  Num processes:        {NUM_PROCESSES}")
    print("=" * 60)


if __name__ == "__main__":
    setup_directories()
    print_config()
