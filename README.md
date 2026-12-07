# Colab Training Template

一套可直接用于 Google Colab 与本地开发的 PyTorch 训练项目模板。

## 目录结构

```text
.
├── configs/
│   └── default.yaml      # 训练与模型超参数配置
├── src/
│   ├── __init__.py
│   ├── model.py          # 模型定义
│   └── utils.py          # 随机种子、设备选择与权重保存工具
├── train.py              # 主训练脚本
├── colab_run.ipynb       # Google Colab 一键运行入口
├── requirements.txt      # 依赖清单
└── .gitignore
```

## 在 Google Colab 中运行

1. 打开 [Google Colab](https://colab.research.google.com/)，导入仓库中的 `colab_run.ipynb`（或新建 Notebook）。
2. 在菜单栏选择 **代码执行程序 -> 更改运行时类型 -> GPU**。
3. 运行：

```bash
!git clone https://github.com/weixiaodai1/colab-train.git
%cd colab-train
!pip install -r requirements.txt
!python train.py --config configs/default.yaml
```

## 本地运行

```bash
pip install -r requirements.txt
python train.py --config configs/default.yaml --epochs 5
```
