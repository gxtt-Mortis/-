#!/usr/bin/env python3
"""
Step 3: nnU-Net V2 Plan and Preprocess

Runs nnUNetv2_plan_and_preprocess to:
1. Extract dataset fingerprint (spacing, intensity stats)
2. Generate configuration plans (2D, 3d_fullres, 3d_lowres, etc.)
3. Preprocess training data (resampling, normalization, etc.)

Usage:
    # Run all plans (recommended first time)
    python scripts/03_plan_and_preprocess.py

    # Run only 2D plan (faster)
    python scripts/03_plan_and_preprocess.py --plans 2d

    # Dry-run: print commands without executing
    python scripts/03_plan_and_preprocess.py --dry-run
"""

import sys
import subprocess
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATASET_ID,
    DATASET_NAME,
    NNUNET_RAW,
    NNUNET_PREPROCESSED,
    NNUNET_RESULTS,
    NUM_PROCESSES,
    print_config,
)


def run_command(cmd: str, dry_run: bool = False):
    """Run a shell command or print it if dry_run."""
    print(f"\n  [CMD] {cmd}")
    if dry_run:
        print("  [DRY-RUN] Skipping execution.")
        return True

    try:
        subprocess.run(cmd, shell=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"  [ERROR] Command failed with code {e.returncode}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run nnU-Net V2 plan and preprocess"
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        default=DATASET_ID,
        help=f"nnU-Net dataset ID (default: {DATASET_ID})",
    )
    parser.add_argument(
        "--plans",
        type=str,
        default="2d",
        choices=["2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres", "all"],
        help="Which planner configs to verify (default: 2d). Use 'all' for everything.",
    )
    parser.add_argument(
        "--np",
        type=int,
        default=NUM_PROCESSES,
        help=f"Number of processes for preprocessing (default: {NUM_PROCESSES})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify dataset integrity, skip preprocessing",
    )
    args = parser.parse_args()

    print_config()

    # ── Check dataset exists ─────────────────────────────────────────
    dataset_dir = NNUNET_RAW / f"Dataset{args.dataset_id}_{DATASET_NAME}"
    if not dataset_dir.exists():
        print(f"\n[ERROR] Dataset directory not found: {dataset_dir}")
        print("Run 01_prepare_data.py first!")
        sys.exit(1)

    json_path = dataset_dir / "dataset.json"
    if not json_path.exists():
        print(f"\n[ERROR] dataset.json not found!")
        print("Run 01_prepare_data.py first!")
        sys.exit(1)

    # ── Verify dataset integrity ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 3a: Verifying dataset integrity...")
    print("=" * 60)

    verify_cmd = f"nnUNetv2_plan_and_preprocess -d {args.dataset_id} --verify_dataset_integrity"
    if not run_command(verify_cmd, args.dry_run):
        print("\n[ERROR] Dataset integrity check failed!")
        print("Review the errors and fix your data before retrying.")
        print("Run 02_check_data.py for detailed diagnostics.")
        sys.exit(1)

    if args.verify_only:
        print("\n[OK] Dataset integrity verified. Preprocessing skipped (--verify-only).")
        return

    # ── Run plan and preprocess ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 3b: Extracting fingerprint and planning...")
    print("=" * 60)

    # Build command
    cmd_parts = [
        f"nnUNetv2_plan_and_preprocess",
        f"-d {args.dataset_id}",
    ]

    if args.plans != "all":
        cmd_parts.append(f"-c {args.plans}")

    cmd_parts.append(f"-np {args.np}")
    cmd_parts.append("--verbose")

    # Note: nnU-Net V2 uses nnUNet_preprocessed env var for output
    full_cmd = " ".join(cmd_parts)
    print(f"\n  Configuration:")
    print(f"    Plans to generate: {args.plans}")
    print(f"    Number of processes: {args.np}")
    print(f"    Raw data:     {NNUNET_RAW}")
    print(f"    Preprocessed: {NNUNET_PREPROCESSED}")
    print(f"    Results:      {NNUNET_RESULTS}")

    if not run_command(full_cmd, args.dry_run):
        print("\n[ERROR] Plan and preprocess failed!")
        sys.exit(1)

    # ── Done ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PLAN & PREPROCESS COMPLETE!")
    print("=" * 60)
    print(f"\n  Generated plans are in: {NNUNET_PREPROCESSED}")
    print(f"\n  Next step: python scripts/04_train.py --fold 0")
    print(f"  Or train all folds: python scripts/04_train.py --folds 0 1 2 3 4")


if __name__ == "__main__":
    main()
