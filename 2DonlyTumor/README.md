# nnU-Net 2D 肝脏肿瘤分割 + 两级后处理集成

基于 **nnU-Net V2** 框架的 2D 肝脏肿瘤分割系统，创新性地引入 **五折模型集成 + 加权四期相融合** 两级后处理机制，将肿瘤 Dice 从单模型 0.519 提升至 **0.604**。

> **主方案** | 显存 ~5GB | RTX 4070 Ti 可运行 | Dice **0.604** (硬投票)

---

## 核心特点

- **全自动配置**: 基于 nnU-Net V2，无需手工设计网络/调参
- **两级后处理集成**: Fold概率图集成 + 四期相加权融合
- **软集成 vs 硬投票**: 两种策略可切换，硬投票 Dice 0.604 更优
- **显存友好**: 2D 模型仅需 ~5GB 显存
- **期相自学习权重**: 从验证集自动计算，避免数据泄露
- **期相缺失兼容**: 2-3个期相也可降级推理

---

## 工作流程

```
MCT数据集 (268患者x4期相)
    |
    v
[1] 肝脏ROI 3D裁剪 (+15voxel边距, 去除80%背景)
    |
    v
[2] nnU-Net V2 自动规划 (2D配置)
    |
    v
[3] 5折交叉验证训练 -> 5个独立模型
    |
    v
[4] 两级后处理集成:
    Fold内: 四期相加权融合 (PVP>ART>DELAY>NC)
    Fold间: 软集成(概率平均) / 硬投票(多数决)
    |
    v
[5] Dice/IoU/HD95评估 + 可视化
```

---

## 文件结构

```
2DonlyTumor/
├── README.md
├── requirements.txt
├── environment.yml
├── config/
│   └── settings.py              # 全局配置 (路径/参数/期相)
├── utils/
│   ├── __init__.py
│   ├── nifti_utils.py           # NIfTI 读写校验
│   ├── data_utils.py            # 数据转换核心
│   └── metrics.py               # Dice/IoU/HD95计算
└── scripts/
    ├── 01_prepare_data.py       # 数据准备 (MCT->nnU-Net格式)
    ├── 02_check_data.py         # 数据完整性验证
    ├── 03_plan_and_preprocess.py # nnU-Net 自动规划+预处理
    ├── 04_train.py              # 5折交叉验证训练
    ├── 05_inference.py          # 单模型推理
    ├── 06_evaluate.py           # 结果评估
    ├── compute_phase_weights.py # 期相权重计算 (核心创新)
    ├── test.py                  # 测试流水线 (软集成)
    ├── test_hard_vote.py        # 测试流水线 (硬投票)
    ├── visualize.py             # 可视化模块
    └── cleanup_dicom.py         # DICOM清理工具
```

---

## 环境配置

```bash
# Conda 安装
conda env create -f environment.yml
conda activate livertumor-nnunet

# 设置环境变量 (必须)
export nnUNet_raw="$(pwd)/nnUNet_raw"
export nnUNet_preprocessed="$(pwd)/nnUNet_preprocessed"
export nnUNet_results="$(pwd)/nnUNet_results"
```

---

## 数据准备

MCT 数据集目录结构:

```
MCT数据集/
├── 患者A/
│   ├── NIFTI/
│   │   ├── nc.nii.gz          # 平扫
│   │   ├── art.nii.gz         # 动脉期
│   │   ├── pvp.nii.gz         # 门脉期
│   │   └── delay.nii.gz       # 延迟期
│   ├── liver_mask_pvp.nii.gz   # 肝脏掩膜 (必须)
│   └── mask_pvp.nii.gz         # 肿瘤掩膜 (必须)
```

---

## 完整运行流程

```bash
# 激活环境
conda activate livertumor-nnunet

# === 训练阶段 ===
# 1. 数据准备
python scripts/01_prepare_data.py --mode mct

# 2. 数据验证
python scripts/02_check_data.py

# 3. nnU-Net 自动规划
python scripts/03_plan_and_preprocess.py --plans 2d

# 4. 训练 (5折)
nohup python scripts/04_train.py --folds 0 1 2 3 4 > train.log 2>&1 &

# === 测试阶段 ===
# 5. 计算期相权重
python scripts/compute_phase_weights.py

# 6a. 软集成方案
python scripts/test.py

# 6b. 硬投票方案
python scripts/test_hard_vote.py

# 7. 评估与可视化
python scripts/06_evaluate.py
python scripts/visualize.py
```

---

## 后处理集成详解

### 期相权重计算

```
compute_phase_weights.py:
1. 每Fold推理验证集 -> 按期相统计Dice
2. 5Fold均值 -> softmax归一化 -> phase_weights.json

结果:
  PVP (门脉期):  Dice=0.76, weight=0.34
  ART (动脉期):  Dice=0.63, weight=0.23
  DELAY (延迟期): Dice=0.62, weight=0.22
  NC (平扫):    Dice=0.60, weight=0.21
```

### 软集成 vs 硬投票

| 特性 | 软集成 | 硬投票 |
|------|--------|--------|
| 概率信息 | 全程保留，最后二值化 | 两阶段二值化 |
| 置信度 | 0.95=/=0.51 | 都视为1 |
| Precision | 0.832 | **0.852** |
| **Dice** | 0.578 | **0.604** |

---

## 实验结果

| 方法 | Dice | IoU | HD95 | Sensitivity | Precision |
|------|------|-----|------|-------------|-----------|
| 单Fold均值 | 0.519 | 0.403 | 70.5 | 0.486 | 0.655 |
| Fold集成 | 0.527 | 0.412 | 63.5 | 0.477 | 0.675 |
| **硬投票+四期相** | **0.604** | **0.477** | **51.0** | 0.515 | **0.852** |
| 软集成+四期相 | 0.578 | 0.459 | 53.4 | 0.489 | 0.832 |

### 按期相 Dice

| Fold | NC | ART | **PVP** | DELAY |
|------|-----|-----|---------|-------|
| Mean | 0.454 | 0.471 | **0.699** | 0.454 |

---

## 硬件要求

| GPU | 显存 | 配置 | 说明 |
|-----|------|------|------|
| RTX 4070 Ti | 12 GB | 2D | 默认，推荐 |
| RTX 3090/4090 | 24 GB | 2D/3d_lowres | 可尝试3D |
| A6000/A100 | 48+ GB | 2D/3d_fullres | 全分辨率3D |

---

## 参考文献

1. Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 2021.
2. Ronneberger O, et al. U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*, 2015.
