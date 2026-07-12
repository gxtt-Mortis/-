#!/usr/bin/env python3
"""
从训练数据（5折验证集）计算四期相权重，不碰测试集。

原理:
    对每个 fold，用该 fold 的模型推理其验证集，按期相统计 Dice。
    5 折平均得到各期相的可靠 Dice，再 softmax 得到权重。

用法:
    python scripts/compute_phase_weights.py
    → 输出 weights.json，供 test.py 使用
"""

import sys
import json
import numpy as np
import subprocess
import tempfile
import shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    NNUNET_RAW, NNUNET_PREPROCESSED, NNUNET_RESULTS,
    DATASET_ID, DATASET_NAME, MCT_PHASES, MCT_PHASE_NAMES,
)
from itertools import permutations

from utils.nifti_utils import load_nifti
from utils.metrics import compute_dice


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


def main():
    # 检测可用 folds
    model_dir = (
        NNUNET_RESULTS / f"Dataset{DATASET_ID}_{DATASET_NAME}"
        / "nnUNetTrainer__nnUNetPlans__2d"
    )
    folds = []
    for f in range(5):
        if (model_dir / f"fold_{f}" / "checkpoint_best.pth").exists() or \
           (model_dir / f"fold_{f}" / "checkpoint_final.pth").exists():
            folds.append(f)

    if not folds:
        print("[ERROR] 没有已训练的 fold！")
        return
    print(f"  可用 folds: {folds}")

    # 读 split 文件
    splits_path = NNUNET_PREPROCESSED / f"Dataset{DATASET_ID}_{DATASET_NAME}" / "splits_final.json"
    if not splits_path.exists():
        print(f"[ERROR] splits_final.json 不存在: {splits_path}")
        return

    with open(splits_path) as f:
        splits = json.load(f)
    print(f"  共 {len(splits)} 个 split")

    # 扫描训练数据
    images_tr = NNUNET_RAW / f"Dataset{DATASET_ID}_{DATASET_NAME}" / "imagesTr"
    labels_tr = NNUNET_RAW / f"Dataset{DATASET_ID}_{DATASET_NAME}" / "labelsTr"

    # 建立 case → (image_path, label_path, phase) 映射
    case_map = {}
    for img_f in images_tr.glob("*_0000.nii.gz"):
        case_id = img_f.name.replace("_0000.nii.gz", "")
        lbl_f = labels_tr / f"{case_id}.nii.gz"
        if lbl_f.exists():
            for ph in MCT_PHASES:
                if case_id.endswith(f"_{ph}"):
                    case_map[case_id] = (img_f, lbl_f, ph)
                    break

    if not case_map:
        print("[ERROR] 训练数据不完整")
        return

    # 对每个 fold，推理其验证集
    tmp_dir = Path(tempfile.mkdtemp(prefix="phase_weights_"))
    phase_dice_per_fold = {ph: [] for ph in MCT_PHASES}

    for fold in folds:
        # 获取该 fold 的验证集 case IDs，按期相采样（各期相最多 N 个）
        MAX_PER_PHASE = 15  # 每期相最多采样数，5折共 75 个/期相足够稳定
        val_all = {c for c in set(splits[fold]["val"]) if c in case_map}
        sampled = set()
        for ph in MCT_PHASES:
            ph_cases = [c for c in val_all if case_map[c][2] == ph]
            n = min(len(ph_cases), MAX_PER_PHASE)
            sampled.update(np.random.choice(ph_cases, n, replace=False) if ph_cases else [])
        val_cases = sampled

        if not val_cases:
            print(f"  Fold {fold}: 无验证集 case")
            continue

        print(f"  Fold {fold}: 采样 {len(val_cases)}/{len(val_all)} 个验证 case")

        # 创建临时输入目录（放验证集图像）
        fold_input = tmp_dir / f"fold{fold}_input"
        fold_output = tmp_dir / f"fold{fold}_output"
        fold_input.mkdir(parents=True)

        for case_id in val_cases:
            img_src, _, _ = case_map[case_id]
            shutil.copy(str(img_src), str(fold_input / f"{case_id}_0000.nii.gz"))

        # 推理
        print(f"\n  Fold {fold}: 推理 {len(val_cases)} 个验证 case...")
        cmd = (
            f"nnUNetv2_predict -d {DATASET_ID} "
            f"-i {fold_input} -o {fold_output} "
            f"-c 2d -f {fold} -chk checkpoint_best.pth --verbose"
        )
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  [WARN] Fold {fold} 推理失败")
            print(f"  STDERR: {result.stderr[-500:]}")
            print(f"  STDOUT: {result.stdout[-500:]}")
            continue

        # 计算 Dice
        fold_phase_dice = {ph: [] for ph in MCT_PHASES}
        for pred_f in fold_output.glob("*.nii.gz"):
            case_id = pred_f.name.replace(".nii.gz", "")
            if case_id not in val_cases:
                continue
            _, lbl_path, ph = case_map[case_id]
            pred_d, _ = load_nifti(pred_f)
            gt_d, _ = load_nifti(lbl_path)
            pred_d = align_axes(pred_d, gt_d.shape)
            if pred_d.shape != gt_d.shape:
                c = tuple(min(a, b) for a, b in zip(pred_d.shape, gt_d.shape))
                pred_d = pred_d[:c[0], :c[1], :c[2]]
                gt_d = gt_d[:c[0], :c[1], :c[2]]
            fold_phase_dice[ph].append(compute_dice(pred_d, gt_d))

        for ph in MCT_PHASES:
            if fold_phase_dice[ph]:
                mean_d = float(np.mean(fold_phase_dice[ph]))
                phase_dice_per_fold[ph].append(mean_d)
                print(f"    {MCT_PHASE_NAMES.get(ph, ph)}: {mean_d:.4f} "
                      f"(n={len(fold_phase_dice[ph])})")

    # ── 汇总：全局平均 ──
    folded_dice = {}
    for ph in MCT_PHASES:
        vals = phase_dice_per_fold[ph]
        if vals:
            folded_dice[ph] = float(np.mean(vals))

    # ── 每个 fold 独立的 softmax 权重 ──
    per_fold_weights = {}
    for fold in folds:
        fold_w = {}
        fold_dice_vals = {}
        for ph in MCT_PHASES:
            # 用该 fold 的验证集 Dice
            d = phase_dice_per_fold[ph][folds.index(fold)] if phase_dice_per_fold[ph] else 0.5
            fold_dice_vals[ph] = float(d)
        dice_arr = np.array([max(fold_dice_vals.get(ph, 0.5), 0.01) for ph in MCT_PHASES])
        exp_dice = np.exp(dice_arr * 3)
        for i, ph in enumerate(MCT_PHASES):
            fold_w[ph] = float(exp_dice[i] / exp_dice.sum())
        per_fold_weights[str(fold)] = {"dice": fold_dice_vals, "weights": fold_w}

    # ── 全局 softmax 权重（折中） ──
    dice_arr = np.array([max(folded_dice.get(ph, 0.5), 0.01) for ph in MCT_PHASES])
    exp_dice = np.exp(dice_arr * 3)
    weights = {ph: float(exp_dice[i] / exp_dice.sum())
               for i, ph in enumerate(MCT_PHASES)}

    print(f"\n  各期相全局权重（用于兼容）:")
    for ph in MCT_PHASES:
        print(f"    {MCT_PHASE_NAMES.get(ph, ph):6s}: weight={weights[ph]:.3f}")
    print(f"\n  每 Fold 权重:")
    for fk, fw in sorted(per_fold_weights.items()):
        w_str = "  ".join(f"{ph}={fw['weights'][ph]:.3f}" for ph in MCT_PHASES)
        print(f"    Fold {fk}: {w_str}")

    # 保存
    output = {
        "source": "5-fold training validation sets",
        "per_phase_dice": folded_dice,
        "weights": weights,
        "per_fold_weights": per_fold_weights,
    }
    out_path = Path("phase_weights.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  [OK] 权重已保存到: {out_path}")

    # 清理
    shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    main()
