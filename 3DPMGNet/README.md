# 3D-PMGNet 肝脏肿瘤分割方案 (实验性)

基于论文 "**Probability Map-Guided Network for 3D Volumetric Medical Image Segmentation**" (Zhu et al., IEEE TIP 2025) 的肝脏肿瘤分割实验方案。

> **实验结论**: 3D-PMGNet 在 MCT 多期相数据集上肿瘤 Dice 仅 0.05，该方案已被弃用。保留此代码供架构研究与对比参考。推荐使用本仓库的 `2DonlyTumor/` 方案。

---

## 架构概览

```
输入 CT (1x128x128x128)
    |
    v
UXNET Backbone (3D ConvNeXt 编码器, 4级多尺度特征)
    |
    v
MC+Refine 模块 (蒙特卡洛采样 + 动态阈值 + 高斯平滑)
    |
    v
ProbPromptFusion (概率图-特征融合 + 3D傅里叶位置编码)
    |
    v
UNETR-style Decoder (上采样 + 跳跃连接融合)
    |
    v
输出 Head (背景/肝脏/肿瘤 3类)
```

### 核心文件说明

| 文件 | 功能 |
|------|------|
| `pmg_encoder.py` | UXNET 3D ConvNeXt 编码器 backbone |
| `MC_network_backbone.py` | PMGNet 完整模型组装 (编码器+解码器+MC+Refine) |
| `mc_refine.py` | MC采样 + Refine分割优化模块 |
| `PosFuse.py` | 概率图-特征融合模块 (ProbPromptFusion) |
| `train_lits.py` | LiTS 数据集训练主程序 |
| `inference_lits.py` | 滑动窗口推理与评估 |
| `dataset_lits.py` | 数据加载与数据增强 |
| `preprocess_lits.py` | CT预处理 (重采样/窗宽窗位/归一化) |
| `run_lits.py` | 一键运行管道入口 |
| `plot_curves.py` | 训练曲线可视化 |

---

## 环境配置

```bash
# Conda
conda env create -f environment.yml
conda activate pmgnet_lits

# Pip
pip install -r requirements.txt
```

关键依赖: PyTorch>=2.0, MONAI>=1.2, SimpleITK>=2.2, NiBabel>=5.0

---

## 运行流程

```bash
# 1. 预处理
python preprocess_lits.py \
    --input_image_dir ./data/LITS/imagesTr \
    --input_label_dir ./data/LITS/labelsTr \
    --output_dir ./data/LITS_processed

# 2. 训练 (5折交叉验证)
python train_lits.py --data_root ./data/LITS_processed --fold 0 --batch_size 1

# 3. 推理
python inference_lits.py \
    --checkpoint ./output_lits/fold_0/checkpoints/best_model.pth \
    --data_root ./data/LITS_processed
```

---

## 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 输入尺寸 | 128x128x128 | 3D CT patch |
| 类别数 | 3 | 背景(0)/肝脏(1)/肿瘤(2) |
| Backbone | UXNET | depths=[2,2,2,2], dims=[48,96,192,384] |
| 损失函数 | 0.5xDice+0.5xCE | 组合损失 |
| 优化器 | AdamW | lr=1e-4, weight_decay=1e-5 |
| 学习率调度 | Cosine Annealing | T_max=1000 |
| Batch size | 1-2 | 128^3 受显存限制 |
| Epochs | 1000 | 论文设定 |
| 混合精度 | AMP (FP16) | 省显存 |
| MC samples | 5 | 蒙特卡洛采样次数 |
| CT窗宽窗位 | [-200, 200] HU | 预处理裁剪 |
| 模型参数量 | ~36.75M | - |

---

## MCT数据集失败原因分析

3D-PMGNet 在本项目 MCT 数据集上肿瘤 Dice 仅 0.05，原因：

1. **概率图引导失效**: 概率图依赖肝脏位置先验（腹腔中位置固定），但肿瘤在肝内位置随机，引导机制无法有效定位
2. **数据量不足**: 268例对128^3 patch的3D模型偏小，严重过拟合（训练集0.2 vs 验证集0.05）
3. **patch尺寸瓶颈**: 128^3对大肿瘤全局感知不足，对小肿瘤分辨率不够
4. **训练效率低**: 1小时仅约10 epoch，单fold 1000 epoch需数天

---

## 参考文献

Zhu Z, Zhang Z, Qi G, Li Y, Yang P, Liu Y. Probability Map-Guided Network for 3D Volumetric Medical Image Segmentation. *IEEE Trans Image Process*. 2025;34:7222-7234.

```bibtex
@article{zhu2025pmgnet,
  title={Probability Map-Guided Network for 3D Volumetric Medical Image Segmentation},
  author={Zhu, Zhiqin and Zhang, Zimeng and Qi, Guanqiu and Li, Yuanyuan and Yang, Pan and Liu, Yu},
  journal={IEEE Transactions on Image Processing},
  year={2025}, volume={34}, pages={7222--7234}
}
```
