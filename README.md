# 基于改进ConvNeXt-Tiny的玉米叶片病害识别

本项目是自然语言处理课程大作业的配套 GitHub 风格代码，课题为“基于改进ConvNeXt-Tiny的玉米叶片病害识别与中文诊断生成研究”。

项目不使用 YOLO 或目标检测框架，采用图像分类路线，重点体现模型改进：

1. `ConvNeXt-Tiny` 作为主干分类网络。
2. 在高层特征后加入 `CBAM` 注意力模块。
3. 使用 `Focal Loss + 类别权重` 缓解类别不均衡和难样本问题。
4. 使用轻量分类头降低过拟合。
5. 使用中文知识库生成诊断说明。
6. 提供 Grad-CAM 可解释性脚本。

## 1. 项目结构

```text
corn_leaf_disease_convnext_code/
├── configs/
│   └── classes.json
├── data/
│   └── corn_disease_knowledge_base.json
├── src/
│   ├── dataset.py
│   ├── diagnosis.py
│   ├── gradcam.py
│   ├── infer.py
│   ├── losses.py
│   ├── rule_based_demo.py
│   └── train.py
├── src/models/
│   ├── __init__.py
│   └── convnext_cbam.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 2. 数据集格式

采用 ImageFolder 格式：

```text
datasets/corn/
├── train/
│   ├── Corn_Cercospora_leaf_spot/
│   ├── Corn_Common_rust/
│   ├── Corn_Northern_Leaf_Blight/
│   └── Corn_healthy/
├── val/
│   ├── Corn_Cercospora_leaf_spot/
│   ├── Corn_Common_rust/
│   ├── Corn_Northern_Leaf_Blight/
│   └── Corn_healthy/
└── test/
    ├── Corn_Cercospora_leaf_spot/
    ├── Corn_Common_rust/
    ├── Corn_Northern_Leaf_Blight/
    └── Corn_healthy/
```

类别名需要与 `configs/classes.json` 中的 `id` 一致。

## 3. 安装依赖

```bash
pip install -r requirements.txt
```

如果没有安装 PyTorch，也可以先运行规则诊断演示：

```bash
python src/rule_based_demo.py --label Corn_Common_rust --score 0.91
```

## 4. 训练模型

```bash
python src/train.py ^
  --data-dir datasets/corn ^
  --classes configs/classes.json ^
  --epochs 30 ^
  --batch-size 32 ^
  --lr 1e-4 ^
  --use-focal-loss ^
  --output checkpoints/corn_convnext_cbam.pt
```

## 5. 单张图片推理

```bash
python src/infer.py ^
  --image path/to/corn_leaf.jpg ^
  --checkpoint checkpoints/corn_convnext_cbam.pt ^
  --classes configs/classes.json ^
  --knowledge-base data/corn_disease_knowledge_base.json
```

## 6. 生成Grad-CAM热力图

```bash
python src/gradcam.py ^
  --image path/to/corn_leaf.jpg ^
  --checkpoint checkpoints/corn_convnext_cbam.pt ^
  --output outputs/gradcam.jpg
```

## 7. 代码创新点对应

| 创新点 | 对应文件 |
| --- | --- |
| ConvNeXt-Tiny分类主干 | `src/models/convnext_cbam.py` |
| CBAM注意力机制 | `src/models/convnext_cbam.py` |
| Focal Loss与类别权重 | `src/losses.py` |
| 轻量分类头 | `src/models/convnext_cbam.py` |
| 中文诊断文本生成 | `src/diagnosis.py` |
| Grad-CAM可解释性 | `src/gradcam.py` |

## 8. 说明

该仓库适合作为课程作业配套代码。大型数据集和训练权重建议不要上传 GitHub，可在 README 中说明下载来源和本地保存路径。
