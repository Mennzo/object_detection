 # 🎯 Synthetic Shapes Object Detection  
### *Faster R-CNN + Explainable AI on Geometric Shapes*

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Torchvision-0.15+-blueviolet?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" />
</p>

---

## 📝 Overview

A minimal yet complete object detection pipeline that trains **Faster R-CNN** on a synthetic dataset of circles ⭕ and squares 🟦. Built for rapid experimentation, it covers the full deep-learning lifecycle: data generation → training → inference → evaluation → **explainability**.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🎨 **Synthetic Data Engine** | Procedurally generates 256×256 RGB images with randomized circles & squares |
| 🧠 **Transfer Learning** | COCO-pretrained ResNet-50 FPN backbone with a custom 3-class head |
| 📊 **Rich Evaluation** | IoU, Precision, Recall & **mAP** via `torchmetrics` |
| 🔍 **XAI Ready** | Grad-CAM + pixel-level Saliency maps for model interpretability |
| ⚡ **Colab Optimized** | Zero setup; runs on CPU or CUDA out-of-the-box |

---

## 🏗️ Pipeline Architecture

```
┌─────────────┐     ┌─────────────────┐     ┌──────────────┐
│  🎨 Dataset │────▶│  🧠 Faster R-CNN │────▶│  📊 Metrics   │
│  (PIL Draw) │     │  ResNet-50 FPN   │     │  IoU / mAP   │
└─────────────┘     └─────────────────┘     └──────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  🔍 Explain    │
                    │ Grad-CAM /     │
                    │ Saliency Map   │
                    └─────────────────┘
```

---

## 🚀 Quick Start

```python
# 1. Generate dataset
dataset = ShapesDataset(num_images=1000)

# 2. Load pretrained backbone + custom head
model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=3)

# 3. Train
for epoch in range(5):
    ...
    
# 4. Evaluate
metric = MeanAveragePrecision()
metric.update(preds, targets)
print(metric.compute())

# 5. Explain
grad_cam = generate_gradcam(model, image)  # 🔥 heatmap overlay
```

---

## 📊 Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| 🟩 **IoU** | Overlap quality between predicted & ground-truth boxes |
| 🎯 **Precision** | TP / (TP + FP) — accuracy of positive predictions |
| 🔁 **Recall** | TP / (TP + FN) — coverage of true objects |
| 📈 **mAP** | Mean Average Precision across IoU thresholds |

---

## 🔬 Explainability (XAI)

| Method | What it shows |
|--------|---------------|
| **Grad-CAM** | Which *feature-map regions* the model cares about |
| **Saliency** | Which *raw pixels* most influence the class score |

<p align="center">
  <code>Original Image</code> &nbsp;+&nbsp; <code>🔥 Heatmap</code> &nbsp;=&nbsp; <code>🧐 Overlay</code>
</p>

---

## 📦 Dependencies

```text
torch >= 1.13
torchvision >= 0.14
numpy
Pillow
matplotlib
torchmetrics
```

---

## 🎓 Perfect For

- 🏫 Learning object detection from scratch  
- 🧪 Prototyping detection heads on controlled data  
- 🔍 Studying CNN attention via Grad-CAM  

---

<p align="center">
  <b>⭐ Star if you find it useful!</b><br>
  <sub>Made with 🧠 & ☕ for the Colab community</sub>
</p>
