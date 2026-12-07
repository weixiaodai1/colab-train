# Colab Training Template (CIFAR-10 + ResNet)

一套可直接用于 Google Colab GPU 与本地开发的 PyTorch 图像分类训练模板，默认基于 **CIFAR-10** 数据集与 **ResNet-18**，内置 **AMP 混合精度训练** 与 **CosineAnnealingLR** 余弦退火学习率调度。

## 目录结构

```text
.
├── configs/
│   └── default.yaml      # 数据、模型与训练超参数配置
├── src/
│   ├── __init__.py
│   ├── model.py          # ResNet 模型构建（支持 resnet18/34/50 与 CIFAR stem）
│   └── utils.py          # 随机种子、设备选择与权重保存/恢复工具
├── train.py              # 主训练脚本（含 AMP、CosineAnnealingLR、TensorBoard）
├── colab_run.ipynb       # Google Colab 一键运行入口
├── requirements.txt      # 依赖清单
└── .gitignore
```

## 在 Google Colab 中运行

1. 打开 [colab_run.ipynb](https://colab.research.google.com/github/weixiaodai1/colab-train/blob/main/colab_run.ipynb)。
2. 在菜单栏选择 **代码执行程序 -> 更改运行时类型 -> T4 GPU**。
3. 按顺序运行单元格，或执行：

```bash
!git clone https://github.com/weixiaodai1/colab-train.git
%cd colab-train
!pip install -r requirements.txt
!python train.py --config configs/default.yaml
```

## 常用参数

```bash
# 覆盖训练轮数、Batch Size、学习率
python train.py --config configs/default.yaml --epochs 30 --batch-size 128 --lr 0.1

# 从断点恢复训练
python train.py --config configs/default.yaml --resume checkpoints/last.pt

# 关闭混合精度训练
python train.py --config configs/default.yaml --no-amp
```
