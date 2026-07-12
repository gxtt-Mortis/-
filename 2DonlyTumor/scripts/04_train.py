#!/usr/bin/env python3
"""
Step 4: Train nnU-Net V2 (2D)

Launches nnUNetv2_train for liver tumor segmentation.

Usage:
    # Train fold 0 (2D)
    python scripts/04_train.py --fold 0

    # Train with custom trainer
    python scripts/04_train.py --fold 0 --trainer nnUNetTrainer_5epochs

    # Train all 5 folds sequentially
    python scripts/04_train.py --folds 0 1 2 3 4

    # Train with a specific GPU
    python scripts/04_train.py --fold 0 --gpu 0

    # Resume from checkpoint
    python scripts/04_train.py --fold 0 --continue
"""

import sys
import subprocess
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATASET_ID,
    DATASET_NAME,
    TRAINER,
    FOLDS,
    NNUNET_RAW,
    NNUNET_PREPROCESSED,
    NNUNET_RESULTS,
    print_config,
)


def run_command(cmd: str, gpu_id: int = None):
    """Run a shell command, optionally setting CUDA_VISIBLE_DEVICES."""
    env = None
    if gpu_id is not None:
        import os
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"\n  [GPU] CUDA_VISIBLE_DEVICES={gpu_id}")

    print(f"\n  [CMD] {cmd}")
    try:
        subprocess.run(cmd, shell=True, check=True, env=env)
        return True
    except subprocess.CalledProcessError as e:
        print(f"  [ERROR] Command failed with code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("\n  [INTERRUPTED] Training stopped by user.")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Train nnU-Net V2 for liver tumor segmentation"
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        default=DATASET_ID,
        help=f"nnU-Net dataset ID (default: {DATASET_ID})",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Single fold to train (e.g., 0)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Multiple folds to train (e.g., 0 1 2 3 4)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="2d",
        choices=["2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres"],
        help="nnU-Net configuration (default: 2d)",
    )
    parser.add_argument(
        "--trainer",
        type=str,
        default=TRAINER,
        help=f"nnU-Net trainer class (default: {TRAINER})",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU device ID to use (sets CUDA_VISIBLE_DEVICES)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size (nnU-Net auto-configures by default). "
             "For 12 GB GPU, try 8-16 if you hit OOM.",
    )
    parser.add_argument(
        "--continue",
        dest="continue_training",
        action="store_true",
        default=False,
        help="Continue training from latest checkpoint",
    )
    parser.add_argument(
        "--np",
        type=int,
        default=None,
        help="Number of processes for data loading (default: auto)",
    )
    args = parser.parse_args()

    # Determine folds
    if args.folds:
        folds = args.folds
    elif args.fold is not None:
        folds = [args.fold]
    else:
        folds = FOLDS
        print(f"\n  No fold specified; will train all folds: {folds}")

    print_config()
    print(f"\n  Training configuration:")
    print(f"    Config:   {args.config}")
    print(f"    Trainer:  {args.trainer}")
    print(f"    Folds:    {folds}")
    print(f"    GPU:      {args.gpu if args.gpu is not None else 'auto'}")

    # ── Check preprocessed data exists ───────────────────────────────
    preprocessed_dir = NNUNET_PREPROCESSED / f"Dataset{args.dataset_id}_{DATASET_NAME}"
    if not preprocessed_dir.exists():
        print(f"\n[ERROR] Preprocessed data not found: {preprocessed_dir}")
        print("Run 03_plan_and_preprocess.py first!")
        sys.exit(1)

    # ── Train each fold ──────────────────────────────────────────────
    for fold in folds:
        print("\n" + "=" * 60)
        print(f"  TRAINING FOLD {fold} / {len(folds)}")
        print("=" * 60)

        cmd_parts = [
            f"nnUNetv2_train",
            str(args.dataset_id),
            args.config,
            str(fold),
            f"-tr {args.trainer}",
        ]

        if args.continue_training:
            cmd_parts.append("--c")

        if args.batch_size is not None:
            cmd_parts.append(f"-batch_size {args.batch_size}")

        if args.np is not None:
            cmd_parts.append(f"-num_processes {args.np}")

        full_cmd = " ".join(cmd_parts)

        success = run_command(full_cmd, gpu_id=args.gpu)
        if not success:
            print(f"\n[ERROR] Training fold {fold} failed!")
            if len(folds) > 1:
                print("Continuing with remaining folds...")
                continue
            else:
                sys.exit(1)

    # ── Done ─────────────────────────────────────────────────────────
    if len(folds) > 1:
        print("\n" + "=" * 60)
        print("  ALL FOLDS TRAINED!")
        print("=" * 60)
        print(f"\n  Results saved to: {NNUNET_RESULTS}")

    # ── Find best fold ───────────────────────────────────────────────
    print(f"\n  To find the best configuration, run:")
    print(f"  nnUNetv2_find_best_configuration {args.dataset_id} -c {args.config}")
    print(f"\n  Then run inference:")
    print(f"  python scripts/05_inference.py")


if __name__ == "__main__":
    main()
