# 肝脏肿瘤分割 — 基于深度学习的CT影像自动分割系统

中山大学 生物医学工程学院 · 医学图像处理课程项目

---

## 项目简介

本项目围绕**腹部增强CT影像的肝脏肿瘤自动分割**任务，探索并对比了两类深度学习方案：

| 方案 | 框架 | 维度 | 肿瘤Dice | 特点 |
|------|------|------|----------|------|
| **nnU-Net 2D + 后处理集成** | nnU-Net V2 | 2D | **0.604** | 显存友好(~5GB)、训练高效、两级后处理集成 |
| **3D-PMGNet** | 自研(PyTorch) | 3D | 0.05 | 概率图引导、SOTA架构、高显存需求 |

最终选用 **nnU-Net 2D + 五折集成 + 加权四期相融合** 作为主方案，肿瘤分割Dice达到 **0.604**（硬投票），在消费级GPU上即可运行。

---

## 仓库结构

```
.
├── README.md                         # 本文件
├── 3DPMGNet/                         # 3D-PMGNet 方案 (备选/实验性)
│   ├── README.md                     # 3D-PMGNet 详细说明
│   ├── requirements.txt              # Python 依赖
│   ├── environment.yml               # Conda 环境配置
│   └── *.py                          # 核心代码文件
└── 2DonlyTumor/                      # nnU-Net 2D 方案 (主方案)
    ├── README.md                     # nnU-Net 2D 详细说明
    ├── requirements.txt              # Python 依赖
    ├── environment.yml               # Conda 环境配置
    ├── config/
    │   └── settings.py               # 全局配置中心
    ├── utils/                        # 工具函数库
    │   ├── __init__.py
    │   ├── nifti_utils.py            # NIfTI 文件读写与校验
    │   ├── data_utils.py             # 数据转换核心 (MCT->nnU-Net)
    │   └── metrics.py                # 评估指标 (Dice/IoU/HD95)
    └── scripts/                      # 训练+推理+后处理流水线
        ├── 01_prepare_data.py        # 数据准备 (MCT数据集->nnU-Net格式)
        ├── 02_check_data.py          # 数据完整性验证
        ├── 03_plan_and_preprocess.py # nnU-Net 自动规划与预处理
        ├── 04_train.py               # 5折交叉验证训练
        ├── 05_inference.py           # 单模型推理
        ├── 06_evaluate.py            # 结果评估
        ├── compute_phase_weights.py  # 期相权重自动计算 (核心创新)
        ├── test.py                   # 集成测试 (软集成方案)
        ├── test_hard_vote.py         # 集成测试 (硬投票方案)
        ├── visualize.py              # 可视化模块
        └── cleanup_dicom.py          # DICOM清理工具
```

---

## 快速开始

### 环境要求

- **OS**: Linux (Ubuntu 20.04+) / Windows 11 (WSL2)
- **GPU**: NVIDIA RTX 4070 Ti (12GB) 或更高
- **CUDA**: 12.4+
- **Python**: 3.10+

### 安装

```bash
# 克隆仓库
git clone https://github.com/gxtt-Mortis/-.git
cd -

# 主方案：nnU-Net 2D (推荐)
cd 2DonlyTumor
conda env create -f environment.yml
conda activate livertumor-nnunet

# 设置 nnU-Net 环境变量
export nnUNet_raw="$(pwd)/nnUNet_raw"
export nnUNet_preprocessed="$(pwd)/nnUNet_preprocessed"
export nnUNet_results="$(pwd)/nnUNet_results"
```

### 运行 (nnU-Net 2D 主方案)

```bash
cd 2DonlyTumor

# 步骤1-2: 数据准备与验证
python scripts/01_prepare_data.py --mode mct
python scripts/02_check_data.py

# 步骤3: nnU-Net 自动规划
python scripts/03_plan_and_preprocess.py --plans 2d

# 步骤4: 5折交叉验证训练
nohup python scripts/04_train.py --folds 0 1 2 3 4 > train.log 2>&1 &

# 步骤5: 测试推理 (含两级后处理集成)
python scripts/compute_phase_weights.py   # 先计算期相权重
python scripts/test.py                     # 软集成
python scripts/test_hard_vote.py           # 硬投票

# 步骤6: 评估与可视化
python scripts/06_evaluate.py
python scripts/visualize.py
```

---

## 核心创新：两级后处理集成策略

在标准 nnU-Net 单模型推理基础上，创新性地引入两级后处理集成机制：

### 第一级：五折模型集成 (Model Ensemble)
5个独立训练的 Fold 模型分别推理 -> 软集成(概率图平均) / 硬投票(多数决)

### 第二级：加权四期相融合 (Phase-weighted Fusion)
利用 PVP/ART/DELAY/NC 四个造影期相的互补信息，按验证集 Dice 自动分配权重：

| 期相 | 验证Dice | 权重 | 作用 |
|------|----------|------|------|
| **PVP** (门脉期) | 0.76 | **0.34** | 主导期相，肝脏-肿瘤对比度最高 |
| ART (动脉期) | 0.63 | 0.23 | 富血供肿瘤显影好 |
| DELAY (延迟期) | 0.62 | 0.22 | 部分特殊类型肿瘤显示佳 |
| NC (平扫) | 0.60 | 0.21 | 无造影剂辅助，参考价值最低 |

> 权重完全来自训练验证集，全程不碰测试集标签，严格避免数据泄露。

### 软集成 vs 硬投票

| 特性 | 软集成 (Soft Ensemble) | 硬投票 (Hard Voting) |
|------|----------------------|---------------------|
| 概率信息 | 全程保留，最后一步二值化 | 两阶段各二值化一次 |
| 置信度区分 | 0.95 =/= 0.51 | 都视为"1"，丢失置信度 |
| Precision | 0.832 | **0.852** |
| 最终Dice | 0.578 | **0.604** |

---

## 实验结果

### 测试集性能 (54例患者, 216期相-病例)

| 方法 | Tumor Dice | IoU | HD95(mm) | Sensitivity | Specificity | Precision |
|------|-----------|-----|----------|-------------|-------------|-----------|
| 单Fold (均值) | 0.519+/-0.292 | 0.403 | 70.5 | 0.486 | 0.9993 | 0.655 |
| Fold集成 (5折) | 0.527+/-0.298 | 0.412 | 63.5 | 0.477 | 0.9995 | 0.675 |
| **硬投票 + 四期相** | **0.604+/-0.258** | **0.477** | **51.0** | 0.515 | 0.9998 | **0.852** |
| 软集成 + 四期相 | 0.578+/-0.283 | 0.459 | 53.4 | 0.489 | 0.9998 | 0.832 |
| 3D-PMGNet | 0.050 | - | - | - | - | - |

### 按期相 Dice (各Fold均值)

| Fold | NC (平扫) | ART (动脉期) | **PVP (门脉期)** | DELAY (延迟期) |
|------|-----------|-------------|-----------------|---------------|
| Fold 0 | 0.477 | 0.476 | **0.709** | 0.459 |
| Fold 1 | 0.418 | 0.467 | **0.670** | 0.424 |
| Fold 2 | 0.431 | 0.463 | **0.705** | 0.460 |
| Fold 3 | 0.471 | 0.467 | **0.682** | 0.449 |
| Fold 4 | 0.471 | 0.482 | **0.729** | 0.480 |

> PVP（门脉期）在全部5个Fold中均显著优于其他期相，验证了四期相加权策略的必要性。

---

## 数据集

本项目使用 **MCT-LTDiag2026** 多期相CT数据集：
- **268例** 肝脏肿瘤患者的增强CT扫描
- 完整四期相：NC / ART / PVP / DELAY
- 肝脏 + 肿瘤双重金标准标注
- 预处理：3D肝脏包围盒裁剪 + 15体素边距

---

## 技术栈

| 层级 | 技术 |
|------|------|
| 深度学习框架 | PyTorch 2.4, nnU-Net V2 |
| 3D框架 (备选) | MONAI 1.2+ |
| 医学图像处理 | SimpleITK, NiBabel, connected-components-3d |
| 评估指标 | Dice, IoU, HD95, Sensitivity, Specificity |
| 可视化 | Matplotlib, Seaborn |
| 环境管理 | Conda (environment.yml) |

---

## 团队成员与贡献

| 成员 | 学号 | 主要贡献 |
|------|------|----------|
| **冯涛** | 23335017 | 项目架构设计、nnU-Net训练流水线、后处理算法实现 |
| **吕天朗** | 23335048 | 数据预处理、肝脏ROI裁剪、可视化模块 |
| **黄健金** | 22312029 | 文献调研与综述、实验评估与统计分析 |
| **陈璟瀚** | 22312029 | 3D-PMGNet探索实验、PPT制作与汇报 |

---

## 参考文献

1. Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 2021.
2. Zhu Z, et al. Probability Map-Guided Network for 3D Volumetric Medical Image Segmentation. *IEEE TIP*, 2025.
3. Han X. Automatic Liver Lesion Segmentation Using A Deep Convolutional Neural Network Method. *ISBI*, 2017.
4. Christ P F, et al. Automatic Liver and Tumor Segmentation of CT and MRI Volumes using Cascaded Fully Convolutional Neural Networks. *MICCAI*, 2017.
5. Ronneberger O, et al. U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*, 2015.

---

## 许可

本项目仅用于学术研究与教育目的。数据集版权归原始提供方所有。
