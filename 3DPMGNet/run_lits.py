"""
Convenience script to run the full LITS reproduction pipeline.

Usage:
    # Step 1: Preprocess raw LITS data
    python run_lits.py --step preprocess --raw_dir /path/to/raw/LITS --data_dir ./data/LITS

    # Step 2: Train a single fold
    python run_lits.py --step train --data_dir ./data/LITS --fold 0

    # Step 3: Train all 5 folds (sequentially)
    python run_lits.py --step train_all --data_dir ./data/LITS

    # Step 4: Run inference on validation set
    python run_lits.py --step inference --data_dir ./data/LITS --checkpoint ./output_lits/fold_0/checkpoints/best_model.pth

    # Full pipeline (preprocess + train all + evaluate)
    python run_lits.py --step all --raw_dir /path/to/raw/LITS --data_dir ./data/LITS
"""

import os
import sys
import argparse
import json
import numpy as np
import torch

from dataset_lits import (
    LITSDataset, create_cv_splits,
    DEFAULT_PATCH_SIZE, DEFAULT_NUM_CLASSES,
)
from train_lits import LITSTrainer, run_all_folds
from inference_lits import run_inference


def main():
    parser = argparse.ArgumentParser(
        description="3D-PMGNet LITS Reproduction Pipeline"
    )
    parser.add_argument("--step", type=str, required=True,
                        choices=["preprocess", "train", "train_all",
                                 "inference", "evaluate", "all"],
                        help="Pipeline step to run")

    # Data paths
    parser.add_argument("--raw_dir", type=str, default=None,
                        help="Raw LITS dataset directory (for preprocessing)")
    parser.add_argument("--data_dir", type=str, default="./data/LITS",
                        help="Processed LITS dataset directory")
    parser.add_argument("--output_dir", type=str, default="./output_lits",
                        help="Output directory for models and logs")

    # Training parameters
    parser.add_argument("--epochs", type=int, default=1000,
                        help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Dice loss weight")
    parser.add_argument("--fold", type=int, default=0,
                        help="Fold index for single-fold training")
    parser.add_argument("--num_folds", type=int, default=5,
                        help="Number of CV folds")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    # Model parameters
    parser.add_argument("--mc_samples", type=int, default=5,
                        help="MC samples for probability refinement")
    parser.add_argument("--use_mc_refine", action="store_true", default=True,
                        help="Use MC+Refine")
    parser.add_argument("--no_mc_refine", action="store_false", dest="use_mc_refine",
                        help="Disable MC+Refine")

    # Inference parameters
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint for inference")
    parser.add_argument("--use_tta", action="store_true",
                        help="Use test-time augmentation")
    parser.add_argument("--overlap", type=float, default=0.5,
                        help="Sliding window overlap")

    # System
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device")

    args = parser.parse_args()

    # ============================================================
    # Step: Preprocess
    # ============================================================
    if args.step in ("preprocess", "all"):
        if args.raw_dir is None:
            print("[Error] --raw_dir is required for preprocessing step")
            sys.exit(1)

        print("\n" + "=" * 60)
        print("Step 1: Preprocessing LITS Dataset")
        print("=" * 60)

        from preprocess_lits import main as preprocess_main
        sys.argv = [
            "preprocess_lits.py",
            "--raw_dir", args.raw_dir,
            "--output_dir", args.data_dir,
            "--num_workers", str(args.num_workers),
        ]
        preprocess_main()

    # ============================================================
    # Step: Train (single fold)
    # ============================================================
    if args.step == "train":
        print("\n" + "=" * 60)
        print(f"Step: Training Fold {args.fold}")
        print("=" * 60)

        trainer = LITSTrainer(
            data_root=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            alpha=args.alpha,
            num_workers=args.num_workers,
            fold=args.fold,
            num_folds=args.num_folds,
            mc_samples=args.mc_samples,
            use_mc_refine=args.use_mc_refine,
            seed=args.seed,
        )
        trainer.run()

    # ============================================================
    # Step: Train all folds
    # ============================================================
    if args.step in ("train_all", "all"):
        print("\n" + "=" * 60)
        print("Step: Training All 5 Folds (5-Fold Cross-Validation)")
        print("=" * 60)

        run_all_folds(
            data_root=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            alpha=args.alpha,
            num_workers=args.num_workers,
            mc_samples=args.mc_samples,
            use_mc_refine=args.use_mc_refine,
            seed=args.seed,
        )

    # ============================================================
    # Step: Inference
    # ============================================================
    if args.step in ("inference", "all"):
        if args.checkpoint is None and args.step == "inference":
            # Try to find best model
            for fold in range(args.num_folds):
                ckpt = os.path.join(
                    args.output_dir, f"fold_{fold}",
                    "checkpoints", "best_model.pth"
                )
                if os.path.exists(ckpt):
                    args.checkpoint = ckpt
                    print(f"[Info] Using checkpoint: {ckpt}")
                    break
            if args.checkpoint is None:
                print("[Error] No checkpoint found. Please specify --checkpoint")
                sys.exit(1)

        print("\n" + "=" * 60)
        print("Step: Running Inference")
        print("=" * 60)

        pred_dir = os.path.join(args.output_dir, "predictions")
        run_inference(
            checkpoint_path=args.checkpoint,
            data_root=args.data_dir,
            output_dir=pred_dir,
            num_classes=DEFAULT_NUM_CLASSES,
            patch_size=DEFAULT_PATCH_SIZE,
            overlap=args.overlap,
            mc_samples=args.mc_samples,
            use_mc_refine=args.use_mc_refine,
            use_tta=args.use_tta,
            has_labels=True,
            device=args.device,
        )

    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
