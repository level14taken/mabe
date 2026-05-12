# MABe 2022 — Mouse Behavior Recognition

Competition solution for the [MABe 2022: Mouse Behavior Challenge](https://www.aicrowd.com/challenges/mabe-2022-mouse-behavior-recognition) on AICrowd. The task is to classify 37 mouse behaviors from 2D body-keypoint tracking data across 19 labs.

---

## Problem

- **Input**: 2D keypoint coordinates (7 body parts × up to 4 mice per video, tracked at variable FPS)
- **Output**: Frame-level binary predictions for 37 behaviors (26 pair interactions + 11 self-behaviors)
- **Dataset**: ~196 hours of video — 847 labeled videos + 7,942 unlabeled across 19 labs
- **Evaluation**: Macro-averaged F1 per lab, averaged across all labs
- **Key challenge**: Extreme class imbalance (12,612:1 ratio), lab-specific behavior distributions, sparse rare classes (<100 examples for 7 behaviors)

---

## Approach

### 1. Primary — Feature Engineering + Gradient Boosting
Train one XGBoost model per behavior (37 total) on handcrafted features derived from keypoint sequences.

**Features (~510 total):**
- `pair_features_augmented.py` — ~380 features: inter-mouse distances, velocities, approach/chase detection, facing angles, speed correlation, state machines (60–240 frame windows)
- `self_features_augmented.py` — ~130 features: position percentiles, speed states, long-range dynamics

All temporal features are FPS-aware (scaled by actual recording FPS, not a fixed 30fps assumption).

**Training:**
- Stratified K-fold per behavior
- Inverse-frequency class weighting
- Per-behavior threshold tuning to maximize F1
- Streaming batch loading (Polars lazy eval) for behaviors with >9.5M rows

### 2. Experimental — MS-G3D (Graph CNN)
Skeleton-based action recognition using multi-scale graph convolution. Mouse skeleton modeled as a 14-node graph (7 keypoints × 2 mice), with inter-mouse edges for interaction behaviors. Binary classification per behavior.

### 3. Baseline — 1D CNN
Temporal window CNN (±100 frames context) on raw keypoint sequences. Used as a reference and for ensembling experiments.

---

## Project Structure

```
mabe/
├── mabe-starter-train-ja.ipynb       # Main training: feature engineering + XGBoost (37 models)
├── mabe-starter-inference-ja.ipynb   # Inference: frame-level predictions → interval format
├── mabe-lgb-xgb-catboost.ipynb       # Ensemble: LightGBM + XGBoost + CatBoost
│
├── pair_features_augmented.py        # ~380 pair interaction features
├── self_features_augmented.py        # ~130 self-behavior features
├── TRAINING_FIX_PAIR.py              # Memory-efficient streaming training (pair behaviors)
├── TRAINING_FIX_SELF.py              # Memory-efficient streaming training (self behaviors)
│
├── metric.py                         # Custom lab-aware F1-Beta evaluation
├── analyze_class_distribution.py     # Class imbalance analysis utilities
│
├── dl/                               # Deep learning experiments
│   ├── baseline.ipynb                # 1D CNN on temporal windows (Keras)
│   ├── baseline_colab.ipynb          # Colab-compatible version
│   ├── mabe-multitask.ipynb          # Multi-task learning experiments
│   ├── mabe-data-to-numpy.ipynb      # Data conversion utilities
│   └── mabe-model-evaluation.ipynb   # Evaluation helpers
│
├── MS-G3D/                           # Graph CNN skeleton-based approach (PyTorch)
│   ├── graph/calms21_mouse.py        # 14-node mouse skeleton graph definition
│   ├── feeders/feeder_calms21.py     # CalMS21 → MS-G3D data loader
│   ├── model/msg3d.py                # Multi-scale GCN model
│   └── config/calms21-task3/         # Per-behavior YAML configs
│
└── mab-e-baselines-master/           # AICrowd official CalMS21 baselines
    ├── train_task1/2/3.py            # Task-specific training scripts
    ├── configs/                      # 1D CNN architecture configs
    └── trainers/mab_e_trainer.py     # Training loop with checkpointing
```

> The `*.md` files in the root (`ANNOTATION_SUMMARY.md`, `DATA_ANALYSIS_SUMMARY.md`, etc.) are internal implementation notes documenting data analysis and engineering decisions made during development.

---

## Pipeline

```
1. Load tracking data (parquet: video_frame, mouse_id, bodypart, x, y)
2. Build pairwise sequences (up to 12 per video across 4 mice)
3. Generate features → pair_features_augmented.py + self_features_augmented.py
4. Train 37 XGBoost models (one per behavior) with class weighting
5. Tune per-behavior thresholds on OOF predictions
6. Run inference → convert frame-level predictions to interval format
7. Submit submission.csv
```

---

## Setup

```bash
pip install polars pandas numpy xgboost lightgbm catboost scikit-learn tqdm pyyaml
# For deep learning experiments:
pip install tensorflow keras torch torchvision tensorboardX
```

Data must be downloaded from the AICrowd competition page and placed in `/kaggle/input/` (Kaggle kernel format) or paths updated in the notebooks.

---

## Key Design Decisions

| Decision | Reason |
|----------|--------|
| Per-behavior models | Behavior-specific feature importance and class distributions differ significantly |
| FPS-aware features | Labs record at different speeds; fixed-frame windows produce inconsistent temporal context |
| Streaming batch loading | Some behaviors produce >28GB feature matrices — full in-memory loading causes OOM |
| Binary classification per behavior | Multi-class approach collapses rare classes; binary allows independent threshold tuning |
