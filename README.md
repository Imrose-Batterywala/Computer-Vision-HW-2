# NYCU Computer Vision 2026 HW2

- **Student ID:** 314540010
- **Name:** Imrose Batterywala

## Introduction

This project trains a Deformable DETR detector with a ResNet-50 backbone for COCO-style digit detection.

## Environment Setup

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py \
  --output-dir outputs/deformable-detr-digits \
  --epochs 50 \
  --train-batch-size 4 \
  --eval-batch-size 8 \
  --lr-transformer 2e-4 \
  --lr-backbone 2e-5
```

### Inference

```bash
python predict.py \
  --checkpoint-dir outputs/deformable-detr-digits/best \
  --images-dir data/test \
  --output-json predictions.json \
  --batch-size 8
```

## Performance Snapshot

### Leaderboard Snapshot

![Leaderboard snapshot 1](artifacts/leader_1.png)

![Leaderboard snapshot 2](artifacts/leader_2.png)

### Training Curve

![Training curve](artifacts/deformable_detr_ap_curve.png)

### Confusion Matrix

![Confusion matrix](artifacts/deformable_detr_confusion_matrix.png)
