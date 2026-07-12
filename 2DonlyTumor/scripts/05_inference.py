#!/usr/bin/env python3
"""
Step 5: Run Inference with Trained nnU-Net V2 Model

Predicts tumor masks on test images using the best trained model.

Usage:
    # Predict on test set (using best configuration)
    python scripts/05_inference.py

    # Predict on a specific input folder
    python scripts/05_inference.py -i /path/to/images -o /path/to/output

    # Predict with a specific fold
    python scripts/05_inference.py --fold 0

    # Predict using 3D model instead of 2D
    python scripts/05_inference.py --config 3d_fullres

    # Use a specific checkpoint
    python scripts/05_inference.py --checkpoint checkpoint_final
"""

import sys
import subprocess
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATASET_ID,
    DATASET_NAME,
    DATASET_FULL_NAME,
    NNUNET_RAW,
    NNUNET_PREPROCESSED,
    NNUNET_RESULTS,
    INFERENCE_CHECKPOINT,
    print_config,
)


def run_command(cmd: str, gpu_id: int = None):
    """Run a shell command."""
    env = None
    if gpu_id is not None:
        import os
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"\n  [CMD] {cmd}")
    try:
        subprocess.run(cmd, shell=True, check=True, env=env)
        return True
    except subprocess.CalledProcessError as e:
        print(f"  [ERROR] Command failed with code {e.returncode}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run nnU-Net V2 inference for liver tumor segmentation"
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        default=DATASET_ID,
        help=f"nnU-Net dataset ID (default: {DATASET_ID})",
    )
    parser.add_argument(
        "-i", "--input",
        type=Path,
        default=None,
        help="Input folder containing images to predict. "
             "If not specified, uses imagesTs from the dataset.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output folder for predictions. "
             "If not specified, creates one under nnUNet_results.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="2d",
        choices=["2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres"],
        help="nnU-Net configuration (default: 2d)",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Specific fold to use. If not specified, uses the best configuration.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=INFERENCE_CHECKPOINT,
        choices=["checkpoint_final", "checkpoint_best", "checkpoint_latest"],
        help=f"Checkpoint to use (default: {INFERENCE_CHECKPOINT})",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU device ID to use",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.5,
        help="Step size for sliding window prediction (default: 0.5)",
    )
    parser.add_argument(
        "--disable-tta",
        action="store_true",
        help="Disable test-time augmentation (faster but less accurate)",
    )
    parser.add_argument(
        "--save-probabilities",
        action="store_true",
        help="Save probability maps in addition to binary masks",
    )
    args = parser.parse_args()

    print_config()

    # ── Determine input/output paths ─────────────────────────────────
    dataset_dir = NNUNET_RAW / DATASET_FULL_NAME

    if args.input:
        input_dir = Path(args.input)
    else:
        input_dir = dataset_dir / "imagesTs"
        if not input_dir.exists() or len(list(input_dir.glob("*.nii.gz"))) == 0:
            # Fall back to imagesTr
            input_dir = dataset_dir / "imagesTr"
            print(f"\n  imagesTs not found or empty; using imagesTr for inference.")

    if not input_dir.exists():
        print(f"\n[ERROR] Input directory not found: {input_dir}")
        sys.exit(1)

    input_files = list(input_dir.glob("*.nii.gz"))
    if len(input_files) == 0:
        print(f"\n[ERROR] No .nii.gz files found in: {input_dir}")
        sys.exit(1)

    print(f"\n  Input:  {input_dir} ({len(input_files)} files)")
    print(f"  Config: {args.config}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  TTA: {'off' if args.disable_tta else 'on'}")

    # ── First, find best configuration ───────────────────────────────
    if args.fold is None:
        print("\n" + "=" * 60)
        print("  Finding best configuration...")
        print("=" * 60)
        find_cmd = (
            f"nnUNetv2_find_best_configuration {args.dataset_id} "
            f"-c {args.config} "
            f"-tr nnUNetTrainer"
        )
        run_command(find_cmd, args.gpu)
    else:
        print(f"\n  Using specified fold: {args.fold}")

    # ── Run prediction ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RUNNING INFERENCE...")
    print("=" * 60)

    # Build predict command
    cmd_parts = [
        f"nnUNetv2_predict",
        f"-d {args.dataset_id}",
        f"-i {input_dir}",
        f"-c {args.config}",
    ]

    if args.fold is not None:
        cmd_parts.append(f"-f {args.fold}")

    cmd_parts.append(f"-chk {args.checkpoint}")

    if args.output:
        output_dir = Path(args.output)
        cmd_parts.append(f"-o {output_dir}")
    else:
        # Default output under results
        if args.fold is not None:
            output_dir = (
                NNUNET_RESULTS
                / DATASET_FULL_NAME
                / f"nnUNetTrainer__nnUNetPlans__{args.config}"
                / f"fold_{args.fold}"
                / "predictions"
            )
        else:
            output_dir = (
                NNUNET_RESULTS
                / DATASET_FULL_NAME
                / f"nnUNetTrainer__nnUNetPlans__{args.config}"
                / "predictions"
            )
        cmd_parts.append(f"-o {output_dir}")

    cmd_parts.append(f"--step_size {args.step_size}")

    if args.disable_tta:
        cmd_parts.append("--disable_tta")

    if args.save_probabilities:
        cmd_parts.append("--save_probabilities")

    full_cmd = " ".join(cmd_parts)
    success = run_command(full_cmd, args.gpu)

    if not success:
        print("\n[ERROR] Inference failed!")
        sys.exit(1)

    # ── Done ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  INFERENCE COMPLETE!")
    print("=" * 60)
    print(f"\n  Predictions saved to: {output_dir}")
    print(f"\n  Next step: python scripts/06_evaluate.py -p {output_dir}")


if __name__ == "__main__":
    main()
