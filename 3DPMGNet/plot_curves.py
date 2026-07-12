"""
训练曲线可视化：从 CSV 日志读取数据，画 loss/Dice 曲线。

用法:
    # 画单 fold
    python plot_curves.py --csv ./output_lits/fold_0/training_log.csv

    # 对比多个 fold
    python plot_curves.py --csv_dir ./output_lits --folds 0 1 2 3 4
"""

import os
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional


def smooth(data: np.ndarray, window: int = 5) -> np.ndarray:
    """滑动平均平滑"""
    if window <= 1 or len(data) < window:
        return data
    kernel = np.ones(window) / window
    smoothed = np.convolve(data, kernel, mode='same')
    # 边界用原值
    half = window // 2
    smoothed[:half] = data[:half]
    smoothed[-half:] = data[-half:]
    return smoothed


def load_csv(csv_path: str) -> Dict[str, np.ndarray]:
    """加载 CSV 日志，返回 {列名: 数据数组}"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到: {csv_path}")

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        columns = None
        rows = []
        for row in reader:
            rows.append(row)
            if columns is None:
                columns = list(row.keys())

    data = {}
    for col in columns:
        vals = []
        for row in rows:
            v = row.get(col)
            v = str(v).strip() if v is not None else ''
            if not v or '\x00' in v:
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(v))
                except (ValueError, TypeError):
                    vals.append(np.nan)
        data[col] = np.array(vals)

    return data


def plot_single_fold(csv_path: str, output_path: Optional[str] = None, smooth_window: int = 10):
    """画单个 fold 的训练曲线"""
    data = load_csv(csv_path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = data.get("epoch", np.arange(len(data.get("train_loss", []))))

    # --- 左上: Train Loss ---
    ax = axes[0, 0]
    if "train_loss" in data:
        ax.plot(epochs, data["train_loss"], alpha=0.3, color='tab:blue', linewidth=0.5, label='raw')
        ax.plot(epochs, smooth(data["train_loss"], smooth_window), color='tab:blue', linewidth=1.5, label='smoothed')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- 右上: Train Dice ---
    ax = axes[0, 1]
    dice_keys = [k for k in data if k.startswith("train_dice")]
    for key in dice_keys:
        label = key.replace("train_", "")
        ax.plot(epochs, smooth(data[key], smooth_window), linewidth=1.5, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Train Dice (per class)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- 左下: Val Dice ---
    ax = axes[1, 0]
    val_dice_keys = [k for k in data if k.startswith("val_dice")]
    # 过滤掉 NaN 的 epoch
    for key in val_dice_keys:
        mask = ~np.isnan(data[key])
        if mask.sum() > 0:
            label = key.replace("val_", "")
            ax.plot(epochs[mask], data[key][mask], marker='.', markersize=3, linewidth=1.5, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Validation Dice (per class)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- 右下: LR ---
    ax = axes[1, 1]
    if "lr" in data:
        ax.plot(epochs, data["lr"], color='tab:orange', linewidth=1)
        ax.set_yscale('log')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = csv_path.replace(".csv", ".png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图片已保存: {output_path}")
    return output_path


def plot_multiple_folds(csv_dir: str, folds: List[int] = [0, 1, 2, 3, 4],
                        output_path: Optional[str] = None, smooth_window: int = 10):
    """对比多个 fold 的曲线"""
    n_folds = len(folds)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    colors = plt.cm.tab10(np.linspace(0, 1, n_folds))

    all_data = {}
    for fold in folds:
        csv_path = os.path.join(csv_dir, f"fold_{fold}", "training_log.csv")
        try:
            all_data[fold] = load_csv(csv_path)
            print(f"Fold {fold}: {len(all_data[fold].get('epoch', []))} epochs")
        except FileNotFoundError:
            print(f"Fold {fold}: 未找到日志文件")

    # --- 左上: Train Loss ---
    ax = axes[0, 0]
    for fold, color in zip(all_data.keys(), colors):
        data = all_data[fold]
        epochs = data.get("epoch", [])
        if "train_loss" in data:
            ax.plot(epochs, smooth(data["train_loss"], smooth_window),
                    color=color, linewidth=1.5, alpha=0.8, label=f'Fold {fold}')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train Loss (all folds)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- 右上: Train Avg Dice ---
    ax = axes[0, 1]
    for fold, color in zip(all_data.keys(), colors):
        data = all_data[fold]
        epochs = data.get("epoch", [])
        if "train_dice_avg" in data:
            ax.plot(epochs, smooth(data["train_dice_avg"], smooth_window),
                    color=color, linewidth=1.5, alpha=0.8, label=f'Fold {fold}')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Train Avg Dice (all folds)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- 左下: Val Avg Dice ---
    ax = axes[1, 0]
    for fold, color in zip(all_data.keys(), colors):
        data = all_data[fold]
        epochs = data.get("epoch", [])
        if "val_dice_avg" in data:
            mask = ~np.isnan(data["val_dice_avg"])
            if mask.sum() > 0:
                ax.plot(epochs[mask], data["val_dice_avg"][mask],
                        color=color, marker='.', markersize=3, linewidth=1.5,
                        alpha=0.8, label=f'Fold {fold}')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Validation Avg Dice (all folds)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- 右下: Val Per-class (均值±标准差) ---
    ax = axes[1, 1]
    # 找所有 fold 的共有 val_dice 类别
    class_keys = set()
    for data in all_data.values():
        class_keys.update(k for k in data if k.startswith("val_dice_") and k != "val_dice_avg")
    class_keys = sorted(class_keys)

    max_len = max(len(d.get("epoch", [])) for d in all_data.values())
    for key in class_keys:
        # 对齐到相同长度
        curves = []
        for data in all_data.values():
            if key in data:
                curve = data[key]
                curves.append(curve)
        if curves:
            min_len = min(len(c) for c in curves)
            aligned = np.array([c[:min_len] for c in curves])
            mean_curve = np.nanmean(aligned, axis=0)
            std_curve = np.nanstd(aligned, axis=0)
            x_axis = np.arange(min_len)
            label = key.replace("val_", "")
            line, = ax.plot(x_axis, mean_curve, linewidth=1.5, label=label)
            ax.fill_between(x_axis, mean_curve - std_curve, mean_curve + std_curve,
                            alpha=0.15, color=line.get_color())

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Val Per-class Dice (mean ± std across folds)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = os.path.join(csv_dir, "cv_curves.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图片已保存: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="画训练曲线")
    parser.add_argument("--csv", type=str, default=None,
                        help="单个 CSV 日志文件路径")
    parser.add_argument("--csv_dir", type=str, default="./output_lits",
                        help="包含多个 fold 子目录的输出目录")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="要对比的 fold 列表")
    parser.add_argument("--smooth", type=int, default=10,
                        help="滑动平均窗口大小")
    parser.add_argument("--output", type=str, default=None,
                        help="输出图片路径")
    parser.add_argument("--mode", type=str, default="all",
                        choices=["single", "multi", "all"],
                        help="single=单fold, multi=多fold对比, all=全部")
    args = parser.parse_args()

    # 设置中文字体（可选）
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    if args.mode in ("single", "all"):
        if args.csv:
            plot_single_fold(args.csv, args.output, args.smooth)
        elif args.csv_dir:
            for fold in args.folds:
                csv_path = os.path.join(args.csv_dir, f"fold_{fold}", "training_log.csv")
                if os.path.exists(csv_path):
                    out = os.path.join(args.csv_dir, f"fold_{fold}", "training_curves.png")
                    plot_single_fold(csv_path, out, args.smooth)

    if args.mode in ("multi", "all"):
        plot_multiple_folds(args.csv_dir, args.folds, args.output, args.smooth)


if __name__ == "__main__":
    main()
