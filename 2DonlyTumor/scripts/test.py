#!/usr/bin/env python3
"""
独立测试流水线 — 5 折集成 + 四期相投票。

功能:
    1. 自动检测已训练的 fold（1-5 个都行）
    2. 每个 fold 单独推理（保存概率图）
    3. 多 fold 概率图平均 → fold 集成
    4. 同一患者四期相多数投票 → phase 集成
    5. 分别评估：单 fold、fold 集成、phase 集成

用法:
    # 完整跑
    python scripts/test.py --fold 0

    # 跳过裁剪（已处理过）
    python scripts/test.py --skip-prepare

    # 指定 checkpoint
    python scripts/test.py --checkpoint checkpoint_best.pth
"""

import sys
import json
import argparse
import subprocess
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    MCT_DATA_DIR,
    MCT_PHASES,
    MCT_PHASE_NAMES,
    LIVER_CROP_MARGIN,
    DATASET_ID,
    NNUNET_RESULTS,
)
from itertools import permutations

from utils.data_utils import scan_mct_data, crop_to_liver_roi
from utils.nifti_utils import load_nifti
from utils.metrics import compute_all_metrics


def align_axes(vol, ref_shape):
    if vol is None or vol.shape == ref_shape:
        return vol
    for perm in permutations(range(3)):
        c = np.transpose(vol, perm)
        if c.shape == ref_shape:
            return np.ascontiguousarray(c)
    best, best_score = vol, 0
    for perm in permutations(range(3)):
        c = np.transpose(vol, perm)
        s = tuple(min(a, b) for a, b in zip(c.shape, ref_shape))
        if sum(s) > best_score:
            best, best_score = c, sum(s)
    return np.ascontiguousarray(best)


def detect_folds() -> list:
    """检测哪些 fold 已训练完成，返回 fold 编号列表 [0, 1, ...]"""
    model_dir = (
        NNUNET_RESULTS / "Dataset100_LiverTumor"
        / "nnUNetTrainer__nnUNetPlans__2d"
    )
    folds = []
    for f in range(5):
        chk = model_dir / f"fold_{f}" / "checkpoint_best.pth"
        chk2 = model_dir / f"fold_{f}" / "checkpoint_final.pth"
        if chk.exists() or chk2.exists():
            folds.append(f)
    return folds


def hard_vote(prob_maps: list, threshold: float = 0.5) -> np.ndarray:
    """
    对多个二值 mask 做硬投票（多数决）。

    3+ → 1, 2 vs 2 → 0（保守：平局判背景）
    """
    stack = np.stack([(p > threshold).astype(np.int8) for p in prob_maps], axis=0)
    votes = stack.sum(axis=0)
    n = len(prob_maps)
    return (votes > n / 2).astype(np.uint8)


def soft_vote(prob_maps: list) -> np.ndarray:
    """对多个概率图取平均，再二值化。"""
    stack = np.stack(prob_maps, axis=0)
    mean_prob = stack.mean(axis=0)
    return (mean_prob > 0.5).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="独立测试流水线（5折集成 + 四期相投票）")
    parser.add_argument("--mct-dir", type=Path, default=MCT_DATA_DIR,
                        help="测试用的 MCT 数据目录")
    parser.add_argument("--output", type=Path, default=Path("test_output"),
                        help="测试输出目录（默认 test_output/）")
    parser.add_argument("--fold", type=int, default=None,
                        help="只用某个 fold（默认自动检测所有已训练的 fold）")
    parser.add_argument("--config", type=str, default="2d",
                        help="nnU-Net 配置（默认 2d）")
    parser.add_argument("--checkpoint", type=str, default="checkpoint_best.pth",
                        help="Checkpoint 名（默认 checkpoint_best.pth）")
    parser.add_argument("--skip-prepare", action="store_true",
                        help="跳过数据裁剪")
    parser.add_argument("--skip-inference", action="store_true",
                        help="跳过推理，复用已有 per-fold 预测和概率图")
    parser.add_argument("--skip-phase-ensemble", action="store_true",
                        help="跳过四期相集成")
    parser.add_argument("--keep-npz", action="store_true",
                        help="保留概率图（默认清理，节约磁盘）")
    parser.add_argument("--gpu", type=int, default=None,
                        help="指定 GPU")
    args = parser.parse_args()

    mct_dir = Path(args.mct_dir)
    output_dir = Path(args.output)
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"

    # ── 检测可用 folds ──
    if args.fold is not None:
        folds = [args.fold]
    else:
        folds = detect_folds()
    if not folds:
        print("[ERROR] 没有找到任何已训练的 fold！")
        print(f"  请在 {NNUNET_RESULTS}/Dataset100_LiverTumor/nnUNetTrainer__nnUNetPlans__2d/ 下检查")
        sys.exit(1)
    print(f"\n  可用 folds: {folds} ({len(folds)}/5)")

    # ============================================================
    # Step 1: 裁剪测试数据
    # ============================================================
    if not args.skip_prepare:
        print("\n" + "=" * 60)
        print("  STEP 1: 裁剪测试数据到肝脏 ROI")
        print("=" * 60)

        patients = scan_mct_data(mct_dir, MCT_PHASES)
        if not patients:
            print("[ERROR] 没找到测试患者！")
            sys.exit(1)
        print(f"  找到 {len(patients)} 个测试患者")

        if output_dir.exists():
            shutil.rmtree(output_dir)
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)

        for patient in patients:
            pid = patient["patient_id"]
            liver_data, _ = load_nifti(patient["liver_mask"])
            tumor_data, _ = load_nifti(patient["tumor_mask"])

            if liver_data.shape != tumor_data.shape:
                c = tuple(min(a, b) for a, b in zip(liver_data.shape, tumor_data.shape))
                liver_data = liver_data[:c[0], :c[1], :c[2]]
                tumor_data = tumor_data[:c[0], :c[1], :c[2]]
            tumor_data[liver_data < 0.5] = 0

            for phase in MCT_PHASES:
                if phase not in patient["images"]:
                    continue
                try:
                    img_data, img_affine = load_nifti(patient["images"][phase])
                    if img_data.shape != liver_data.shape:
                        c = tuple(min(a, b) for a, b in zip(img_data.shape, liver_data.shape))
                        if all(i >= c for i, c in zip(img_data.shape, c)):
                            img_data = img_data[:c[0], :c[1], :c[2]]
                        else:
                            continue
                    img_cropped, crop_slices = crop_to_liver_roi(
                        img_data, liver_data, margin=LIVER_CROP_MARGIN)
                    tumor_cropped = (tumor_data[crop_slices] > 0.5).astype(np.uint8)

                    case_name = f"{pid}_{phase}"
                    nib.save(nib.Nifti1Image(img_cropped.astype(np.float32), img_affine),
                             str(images_dir / f"{case_name}_0000.nii.gz"))
                    nib.save(nib.Nifti1Image(tumor_cropped, img_affine),
                             str(labels_dir / f"{case_name}.nii.gz"))
                except Exception as e:
                    print(f"    [{pid}] {phase}: ERROR {e}")
        print("  裁剪完成。")
    else:
        print("\n" + "=" * 60)
        print("  STEP 1: 跳过裁剪（--skip-prepare）")
        print("=" * 60)
        if not images_dir.exists():
            print("[ERROR] images/ 目录不存在")
            sys.exit(1)

    # ============================================================
    # ============================================================
    # Step 2: 推理（可用 --skip-inference 跳过）
    # ============================================================
    if not args.skip_inference:
        print("\n" + "=" * 60)
        print("  STEP 2: 多 fold 推理")
        print("=" * 60)

        env = None
        if args.gpu is not None:
            import os
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

        fold_pred_dirs = {}
        for f in folds:
            pred_dir = output_dir / f"predictions_fold{f}"
            print(f"\n  --- Fold {f} ---")
            cmd = (
                f"nnUNetv2_predict -d {DATASET_ID} "
                f"-i {images_dir} -o {pred_dir} "
                f"-c {args.config} -f {f} "
                f"-chk {args.checkpoint} "
                f"--save_probabilities --verbose"
            )
            print(f"  [CMD] {cmd}")
            result = subprocess.run(cmd, shell=True, env=env)
            if result.returncode != 0:
                print(f"  [WARN] Fold {f} 推理失败，跳过")
                continue
            fold_pred_dirs[f] = pred_dir

        if not fold_pred_dirs:
            print("[ERROR] 所有 fold 推理都失败了！")
            sys.exit(1)
    else:
        print("\n" + "=" * 60)
        print("  STEP 2: 跳过（--skip-inference），复用已有预测")
        print("=" * 60)
        fold_pred_dirs = {}
        for f in folds:
            d = output_dir / f"predictions_fold{f}"
            if d.exists() and list(d.glob("*.npz")):
                fold_pred_dirs[f] = d
        if not fold_pred_dirs:
            print("[ERROR] 没有找到已有预测，请先跑一次不带 --skip-inference")
            sys.exit(1)
        print(f"  找到 {len(fold_pred_dirs)} 个 fold 的已有预测")

    # ============================================================
    # Step 3: Fold 集成（多 fold 概率图平均）
    # ============================================================
    print("\n" + "=" * 60)
    print("  STEP 3: Fold 集成")
    print("=" * 60)

    # 收集所有 case
    case_names = sorted(set(
        f.name.replace(".nii.gz", "").replace(".npz", "")
        for d in fold_pred_dirs.values()
        for f in d.glob("*.npz")
    ))

    ensemble_dir = output_dir / "predictions_ensemble"
    ensemble_dir.mkdir(exist_ok=True)

    for case_name in case_names:
        # 加载各 fold 的概率图
        prob_maps = []
        ref_affine = None
        for f in folds:
            if f not in fold_pred_dirs:
                continue
            npz_path = fold_pred_dirs[f] / f"{case_name}.npz"
            if not npz_path.exists():
                continue
            data = np.load(npz_path)
            # nnU-Net 保存的 .npz: {'probabilities': (C, H, W) or (C, D, H, W)}
            prob = data["probabilities"]
            if prob.ndim == 3:  # (C, H, W)
                prob = prob[1]  # 取肿瘤通道 (index 1)
            elif prob.ndim == 4:  # (C, D, H, W)
                prob = prob[1]
            prob_maps.append(prob)
            data.close()

            # 从 nii.gz 获取 affine
            nii_path = fold_pred_dirs[f] / f"{case_name}.nii.gz"
            if nii_path.exists() and ref_affine is None:
                ref_affine = nib.load(str(nii_path)).affine

        if not prob_maps:
            continue

        # 平均概率 → 二值 mask
        ensemble_prob = np.stack(prob_maps, axis=0).mean(axis=0)
        ensemble_mask = (ensemble_prob > 0.5).astype(np.uint8)

        # 保存
        if ref_affine is not None:
            nib.save(nib.Nifti1Image(ensemble_mask, ref_affine),
                     str(ensemble_dir / f"{case_name}.nii.gz"))

    n_ensemble = len(list(ensemble_dir.glob("*.nii.gz")))
    print(f"  Fold 集成完成: {n_ensemble} 个预测")

    # ============================================================
    # Step 4: 四期相概率图加权集成（软集成）
    # ============================================================
    phase_ensemble_dir = output_dir / "predictions_phase_ensemble"

    if not args.skip_phase_ensemble:
        print("\n" + "=" * 60)
        print("  STEP 4: 四期相概率图加权集成（软集成）")
        print("=" * 60)

        # 4.1 获取权重（优先 per-fold）
        weights_path = Path("phase_weights.json")
        per_fold_w = {}
        global_weights = {ph: 0.25 for ph in MCT_PHASES}
        if weights_path.exists():
            with open(weights_path) as f:
                pw = json.load(f)
            global_weights = pw.get("weights", global_weights)
            per_fold_w = pw.get("per_fold_weights", {})
            if per_fold_w:
                print("  权重来源: phase_weights.json（每 fold 独立权重）")
            else:
                print("  权重来源: phase_weights.json（全局权重）")
        else:
            print("  [WARN] phase_weights.json 不存在，等权重")

        if per_fold_w:
            for fk in sorted(per_fold_w.keys()):
                ww = per_fold_w[fk]["weights"]
                w_str = " ".join(f"{ph}={ww[ph]:.3f}" for ph in MCT_PHASES)
                print(f"    Fold {fk}: {w_str}")
        else:
            for ph in MCT_PHASES:
                print(f"    {ph}: weight={global_weights[ph]:.3f}")

        # 4.2 从概率图构建每患者软集成
        phase_ensemble_dir.mkdir(exist_ok=True)

        # 按患者分组
        patient_cases = defaultdict(list)
        for case_name in case_names:
            for ph in MCT_PHASES:
                if case_name.endswith(f"_{ph}"):
                    pid = case_name[:-(len(ph)+1)]
                    patient_cases[pid].append((ph, case_name))
                    break
            else:
                patient_cases[case_name].append(("unknown", case_name))

        n_ensemble = 0
        for pid, phase_list in patient_cases.items():
            if len(phase_list) < 2:
                _, case_name = phase_list[0]
                src = ensemble_dir / f"{case_name}.nii.gz"
                if src.exists():
                    shutil.copy(str(src), str(phase_ensemble_dir / f"{pid}.nii.gz"))
                continue

            # 对这个患者的每个期相，先从多 fold 概率图集成
            ref_affine = None
            present_phases = []

            # 第一阶段：对每个 fold 独立做四期相加权集成
            fold_ensemble_probs = []
            for f in folds:
                if f not in fold_pred_dirs:
                    continue
                fold_w = per_fold_w.get(str(f), {}).get("weights", global_weights)

                fold_weighted = None
                fold_w_total = 0.0
                for ph, case_name in phase_list:
                    w = fold_w.get(ph, 0.25)
                    if ph not in present_phases:
                        present_phases.append(ph)
                    npz_path = fold_pred_dirs[f] / f"{case_name}.npz"
                    if not npz_path.exists():
                        continue
                    data = np.load(npz_path)
                    prob = data["probabilities"]
                    if prob.ndim == 4:
                        prob = prob[1]
                    elif prob.ndim == 3:
                        prob = prob[1]
                    data.close()
                    if fold_weighted is None:
                        fold_weighted = prob.astype(np.float64) * w
                    else:
                        c = tuple(min(a,b) for a,b in zip(fold_weighted.shape, prob.shape))
                        fold_weighted = fold_weighted[:c[0], :c[1], :c[2]]
                        fold_weighted += prob[:c[0], :c[1], :c[2]].astype(np.float64) * w
                    fold_w_total += w
                    if ref_affine is None:
                        nii_path = fold_pred_dirs[f] / f"{case_name}.nii.gz"
                        if nii_path.exists():
                            ref_affine = nib.load(str(nii_path)).affine

                if fold_weighted is not None and fold_w_total > 0:
                    fold_weighted /= fold_w_total
                    fold_ensemble_probs.append(fold_weighted)

            if not fold_ensemble_probs:
                continue

            # 第二阶段：各 fold 结果取平均
            final_prob = np.stack([p for p in fold_ensemble_probs], axis=0).mean(axis=0)
            result = (final_prob > 0.5).astype(np.uint8)
            n_ensemble += 1

            out = phase_ensemble_dir / f"{pid}.nii.gz"
            if ref_affine is not None:
                nib.save(nib.Nifti1Image(result, ref_affine), str(out))

            has_all_4 = len(present_phases) == 4
            print(f"  [{pid}] {present_phases} "
                  f"({'✓ 四期相齐全' if has_all_4 else f'{len(present_phases)}/4 期相'})")

        # 默认清理概率图（可用 --keep-npz 保留）
        if not args.keep_npz:
            n_deleted = 0
            size_saved = 0
            for f, pred_dir in fold_pred_dirs.items():
                for npz in pred_dir.glob("*.npz"):
                    size_saved += npz.stat().st_size
                    npz.unlink()
                    n_deleted += 1
            if n_deleted > 0:
                print(f"  清理了 {n_deleted} 个概率图，释放 {size_saved / 1024**3:.1f} GB")
        else:
            print("  保留概率图（--keep-npz）")

        print(f"\n  四期相概率图集成完成: {n_ensemble} 个患者")
    else:
        print("\n  STEP 4: 跳过四期相集成（--skip-phase-ensemble）")

    # ============================================================
    # Step 5: 评估（分别评估各种方案）
    # ============================================================
    print("\n" + "=" * 60)
    print("  STEP 5: 评估")
    print("=" * 60)

    label_files = {f.name.replace(".nii.gz", ""): f
                   for f in labels_dir.glob("*.nii.gz")}

    def run_eval(pred_dir, label_suffix="", print_label=""):
        """评估一个预测目录"""
        if not pred_dir.exists():
            return None

        pred_files = {f.name.replace(".nii.gz", ""): f for f in pred_dir.glob("*.nii.gz")}

        # 匹配：pred_id 与 label_id 对比
        # 对于四期相集成，pred 是 {pid}，label 是 {pid}_{phase}
        matched = []
        for pred_id in pred_files:
            if label_suffix == "":
                # 标准匹配: pred_id == label_id
                if pred_id in label_files:
                    matched.append((pred_id, pred_id))
            else:
                # 四期相集成: pred {pid} 对应 4 个 label {pid}_{phase}
                for lbl_id in label_files:
                    if lbl_id.startswith(pred_id + "_"):
                        matched.append((pred_id, lbl_id))

        if not matched:
            print(f"\n  {print_label}: 无匹配对")
            return {}

        results = {}
        for pred_id, lbl_id in matched:
            pred_data, _ = load_nifti(pred_files[pred_id])
            gt_data, _ = load_nifti(label_files[lbl_id])
            pred_data = align_axes(pred_data, gt_data.shape)

            if pred_data.shape != gt_data.shape:
                mins = tuple(min(a, b) for a, b in zip(pred_data.shape, gt_data.shape))
                pred_data = pred_data[:mins[0], :mins[1], :mins[2]]
                gt_data = gt_data[:mins[0], :mins[1], :mins[2]]

            spacing = nib.load(str(pred_files[pred_id])).header.get_zooms()
            metrics = compute_all_metrics(pred_data, gt_data, voxel_spacing=spacing)
            results[f"{pred_id}←{lbl_id}"] = metrics

        # 打印汇总
        dice_vals = [r["Dice"] for r in results.values() if not np.isnan(r["Dice"])]
        if dice_vals:
            print(f"\n  [{print_label}] n={len(dice_vals)}, "
                  f"Dice={np.mean(dice_vals):.4f}±{np.std(dice_vals):.4f}")

        return results

    # ── 各 fold 单独评估 ──
    all_fold_results = {}
    for f, pred_dir in fold_pred_dirs.items():
        res = run_eval(pred_dir, print_label=f"Fold {f}")
        if res:
            for k, v in res.items():
                all_fold_results[f"fold{f}_{k}"] = v

    # ── Fold 集成评估 ──
    ensemble_results = run_eval(ensemble_dir, print_label="Fold 集成")

    # ── 四期相集成评估 ──
    if not args.skip_phase_ensemble:
        phase_results = run_eval(
            phase_ensemble_dir,
            label_suffix="_phase",
            print_label="四期相集成"
        )

    # ============================================================
    # 按期相拆分的详细统计（用 fold 集成结果）
    # ============================================================
    if ensemble_results:
        print("\n" + "=" * 60)
        print("  Fold 集成 — 按期相 Dice")
        print("=" * 60)

        perf_phase = {ph: [] for ph in MCT_PHASES}
        for case_id, metrics in ensemble_results.items():
            dice = metrics["Dice"]
            if np.isnan(dice):
                continue
            # case_id like "230218a1_nc←230218a1_nc" or just "230218a1_nc"
            clean_id = case_id.split("←")[0]
            for ph in MCT_PHASES:
                if clean_id.endswith(f"_{ph}"):
                    perf_phase[ph].append(dice)
                    break

        for ph in MCT_PHASES:
            if perf_phase[ph]:
                vals = perf_phase[ph]
                print(f"  {MCT_PHASE_NAMES.get(ph, ph):6s}: "
                      f"mean={np.mean(vals):.4f}±{np.std(vals):.4f}, "
                      f"min={np.min(vals):.4f}, n={len(vals)}")
            else:
                print(f"  {MCT_PHASE_NAMES.get(ph, ph):6s}: 无样本")

    # ============================================================
    # 保存汇总 JSON
    # ============================================================
    def build_summary(results, name):
        if not results:
            return {}
        metric_names = list(next(iter(results.values())).keys())
        s = {}
        for m in metric_names:
            vals = [r[m] for r in results.values() if not np.isnan(r[m])]
            if vals:
                s[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                        "median": float(np.median(vals)), "n": len(vals)}
        return s

    full_summary = {
        "folds_available": folds,
        "n_folds": len(folds),
        "per_fold": {f"fold_{f}": build_summary(
            {k: v for k, v in all_fold_results.items() if k.startswith(f"fold{f}_")},
            f"fold_{f}"
        ) for f in fold_pred_dirs},
        "fold_ensemble": build_summary(ensemble_results or {}, "ensemble"),
    }
    if not args.skip_phase_ensemble:
        full_summary["phase_ensemble"] = build_summary(
            phase_results if 'phase_results' in dir() else {}, "phase_ensemble")

    json_path = output_dir / "test_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    print(f"\n  [OK] JSON 汇总: {json_path}")

    # ============================================================
    # 输出路径汇总
    # ============================================================
    print(f"\n  {'='*60}")
    print(f"  输出目录: {output_dir}/")
    print(f"    各 fold 预测:  predictions_fold*/")
    print(f"    Fold 集成:     predictions_ensemble/")
    if not args.skip_phase_ensemble:
        print(f"    四期相集成:   predictions_phase_ensemble/")
    print(f"    汇总:          test_summary.json")
    print(f"\n  [DONE] 训练数据完全没有被改动。")


if __name__ == "__main__":
    main()
