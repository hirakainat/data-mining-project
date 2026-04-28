# 🚨 CCTV Traffic Accident Analysis using Data Mining
### ACCIDENT @ CVPR 2026 — Kaggle Competition | BS Data Science, 6th Semester

> Automatically detect **when**, **where**, and **what type** of traffic accident 
> occurred — directly from CCTV surveillance footage — using deep learning and 
> data mining techniques.

---

## 👥 Group Members
| Name | Roll No |
|---|---|
| Faryal Zahra | 23L-2551 |
| Areeba Noor | 23L-2562 |
| Hira Khalid | 23L-2594 |

---

## 🏆 Competition Results

**Competition:** [ACCIDENT @ CVPR 2026 (Kaggle)](https://kaggle.com)  
**Test Set:** 2,027 real-world CCTV videos

| Metric | Score |
|---|---|
| ⏱️ Temporal Score (T) | **0.9654** (mean error: 0.56s) |
| 📍 Spatial Score (S) | **0.7937** (mean error: 46.2 px) |
| 🏷️ Class Score (C) | **0.6205** (62.1% accuracy) |
| 🎯 Harmonic Mean (H) | **0.5603** *(Kaggle metric)* |

---

## 🧠 Problem Statement

Given a CCTV video clip of a traffic accident, predict:
1. **WHEN** — `accident_time` (in seconds) — Temporal Localization  
2. **WHERE** — `center_x, center_y` (normalized coordinates) — Spatial Localization  
3. **WHAT** — collision type (rear-end / t-bone / sideswipe / head-on / single) — Classification

---

## 📦 Dataset

- **Training:** 2,211 synthetic CCTV videos (CARLA simulator)
- **Test:** 2,027 real-world CCTV videos (unlabeled)
- **Resolution:** 1920×1080 px | **Cameras:** 147 overhead viewpoints
- **Weather:** clear, sunset, night, wet, rain
- **Maps:** Town03, Town04, Town05, Town06, Town07, Town10HD

| Class | Count | % |
|---|---|---|
| rear-end | 794 | 35.9% |
| head-on | 588 | 26.6% |
| sideswipe | 405 | 18.3% |
| t-bone | 358 | 16.2% |
| single | 66 | 3.0% |

---

## 🔬 Two Approaches

### Approach 1 — EfficientNet + BiLSTM (Baseline)
- **Feature Extraction:** EfficientNetB0 (pretrained on ImageNet)
- **Temporal Model:** Bidirectional LSTM (128 units × 2)
- **Spatial Model:** Attention pooling over frame features
- **Classification:** Global Average Pooling + Dense + Softmax
- **Loss:** Harmonic mean of T_loss + S_loss + C_loss

### Approach 2 — YOLO + Transformer (Final/Improved) ✅
- **Object Detection:** YOLOv8-nano (vehicle bounding boxes per frame)
- **Feature Extraction:** EfficientNetB0 + YOLO (32 frames × 7 features)
- **Temporal Model:** 4-layer Transformer Encoder (8-head self-attention)
- **Spatial Model:** Dual-path (Transformer attention + YOLO cx/cy direct)
- **Domain Adaptation:** AdaIN style transfer (synthetic → real CCTV look)
- **Training:** 60 epochs, 2× Tesla T4 GPU (MirroredStrategy)
- **TTA:** 5-prediction weighted average at inference

---

## ⚙️ Data Mining Techniques Applied

| # | Technique |
|---|---|
| 1 | Pattern Discovery — motion peak detection |
| 2 | Feature Extraction — deep CNN (EfficientNetB0) |
| 3 | Object Detection — YOLOv8 vehicle detection |
| 4 | Multi-class Classification — 5 collision types |
| 5 | Temporal Mining — accident frame localization |
| 6 | Anomaly Detection — accidents as motion anomalies |
| 7 | Domain Adaptation — AdaIN style transfer |
| 8 | Data Augmentation — JPEG, blur, saturation, AdaIN |
| 9 | Imbalanced Learning — sqrt-scaled class weights |
| 10 | Metric Optimization — harmonic mean loss |
| 11 | Ensemble Methods — Test-Time Augmentation (5×) |
| 12 | Multi-task Learning — joint 3-task shared backbone |

---

## 📁 File Structure
---

## 🚀 How to Reproduce

1. Open Kaggle Notebook with **ACCIDENT @ CVPR 2026** dataset attached
2. Set accelerator to **T4 × 2**
3. Run cells **1 → 10** in order

**Estimated Runtime:**
- Frame extraction: ~40 min
- Feature extraction: ~90 min  
- Training: ~3–4 hours
- Inference (TTA ×5): ~15 min
- **Total: ~6–7 hours**

---

## 🛠️ Requirements

```bash
pip install ultralytics
```

| Library | Version |
|---|---|
| TensorFlow | 2.16 |
| Keras | 3 |
| PyTorch | (for YOLOv8) |
| ultralytics | latest |
| opencv-python | latest |
| scikit-learn, scipy, pandas, numpy | latest |

---

## 📊 Evaluation Metric
Final_Score = 3 / (1/T + 1/S + 1/C)   ← Harmonic Mean
T = max(0, 1 - |pred_time - gt_time| / duration)
S = max(0, 1 - sqrt((pred_cx-gt_cx)² + (pred_cy-gt_cy)²))
C = 1.0 if correct class else 0.0
> ⚠️ If **any one** of T, S, or C = 0 → Final Score = 0. This is why all three heads must improve jointly.

---

*BSCS 6th Semester | Data Mining Course | 2026* 
