#!/usr/bin/env python3
"""
Cleanup: Remove DICOM directories from MCT dataset.
After conversion to NIfTI and nnU-Net preprocessing, DICOM files are no longer needed.
This frees up disk space while keeping all NIfTI files intact.

Usage:
    # Dry-run: see what would be deleted
    python scripts/cleanup_dicom.py --dry-run

    # Actually delete
    python scripts/cleanup_dicom.py
"""

import sys
import shutil
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import MCT_DATA_DIR


def get_dir_size(path: Path) -> int:
    """Get total size of a directory in bytes."""
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def human_size(bytes_val: int) -> str:
    """Convert bytes to human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_val < 1024:
            return f"{bytes_val:.1f} {unit}"
        bytes_val /= 1024
    return f"{bytes_val:.1f} TB"


def main():
    parser = argparse.ArgumentParser(description="Remove DICOM files from MCT dataset")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be deleted without actually deleting",
    )
    parser.add_argument(
        "--mct-dir",
        type=Path,
        default=MCT_DATA_DIR,
        help=f"Path to MCT dataset (default: {MCT_DATA_DIR})",
    )
    args = parser.parse_args()

    mct_dir = Path(args.mct_dir)
    if not mct_dir.exists():
        print(f"[ERROR] Directory not found: {mct_dir}")
        sys.exit(1)

    print("=" * 60)
    print("  DICOM CLEANUP")
    print("=" * 60)

    total_saved = 0
    deleted = 0
    skipped = 0

    for patient_dir in sorted(mct_dir.iterdir()):
        if not patient_dir.is_dir() or patient_dir.name.startswith("."):
            continue

        dicom_dir = patient_dir / "DICOM"
        if not dicom_dir.exists():
            print(f"  [{patient_dir.name}] No DICOM dir, skip")
            skipped += 1
            continue

        size = get_dir_size(dicom_dir)
        print(f"  [{patient_dir.name}] DICOM: {human_size(size)}", end="")

        if not args.dry_run:
            shutil.rmtree(dicom_dir)
            print(" — deleted ✓")
        else:
            print(" — [DRY-RUN, not deleted]")

        total_saved += size
        deleted += 1

    print("\n" + "=" * 60)
    if args.dry_run:
        print(f"  DRY-RUN: {deleted} DICOM dirs, {skipped} skipped")
        print(f"  Would free: {human_size(total_saved)}")
    else:
        print(f"  Done: {deleted} DICOM dirs deleted, {skipped} skipped")
        print(f"  Freed: {human_size(total_saved)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
