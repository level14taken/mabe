# MS-G3D Adaptation for CalMS21 Task 3 - Summary

## ✅ Completed Adaptation

I've successfully adapted the MS-G3D (Multi-Scale Graph Convolutional Network) architecture for the CalMS21 mouse behavior dataset, Task 3.

## 📁 What Was Created

### 1. **Mouse Skeleton Graph** (`graph/calms21_mouse.py`)
- Defines graph structure for **14 nodes** (7 keypoints × 2 mice)
- Intra-mouse connections for each skeleton
- Inter-mouse connection between neck keypoints
- Proper adjacency matrix generation

### 2. **Data Feeder** (`feeders/feeder_calms21.py`)
- Converts CalMS21 format → MS-G3D format: **(N, C, T, V, M)**
- Handles binary classification for Task 3
- Sliding window approach (64 frames ≈ 2 seconds)
- Data augmentation: rotation, shift, move
- Normalization based on image dimensions (1024×570)

### 3. **Configuration Files** (`config/calms21-task3/`)
Created 7 YAML configs for each Task 3 behavior:
- `train_approach.yaml` (weight: 20)
- `train_disengaged.yaml` (weight: 50)
- `train_groom.yaml` (weight: 5)
- `train_intromission.yaml` (weight: 3)
- `train_mount_attempt.yaml` (weight: 100)
- `train_sniff_face.yaml` (weight: 20)
- `train_whiterearing.yaml` (weight: 10)

All configs use hyperparameters from the paper (Section F.6).

### 4. **Training Script** (`train_calms21_task3.sh`)
Convenient bash script to train individual or all behaviors

### 5. **Documentation** (`CALMS21_ADAPTATION.md`)
Comprehensive guide covering:
- Architecture details
- Installation
- Data preparation
- Training & testing
- Troubleshooting

## 🚀 Quick Start

```bash
cd MS-G3D

# 1. Place CalMS21 data
mkdir -p data
cp /path/to/calms21_task3_*.npy ./data/

# 2. Train on a specific behavior
./train_calms21_task3.sh groom

# 3. Or train all 7 behaviors
./train_calms21_task3.sh all
```

## 📊 Key Adaptations

### From Human → Mouse

| Aspect | Original (Human) | Adapted (Mouse) |
|--------|------------------|-----------------|
| Nodes | 25 | 14 (7×2 mice) |
| Num Classes | 60 actions | 2 (binary) |
| Data Format | NTU RGB+D | CalMS21 |
| Graph | Human skeleton | Mouse + inter-mouse |

### Hyperparameters (from Paper)

```yaml
batch_size: 128
learning_rate: 0.1
epochs: 10
window_size: 64 frames
weight_decay: 0.0003
optimizer: SGD + Nesterov
lr_schedule: [6, 8]
```

## 🎯 Expected Performance

Based on CalMS21 paper Table 10:
- **Average F1**: ~0.32
- **Average MAP**: ~0.35

Performance varies significantly by behavior due to extreme class imbalance.

## 📦 File Structure

```
MS-G3D/
├── graph/
│   └── calms21_mouse.py             # ✨ NEW: Mouse graph
├── feeders/
│   └── feeder_calms21.py            # ✨ NEW: CalMS21 loader
├── config/
│   └── calms21-task3/               # ✨ NEW: 7 behavior configs
├── train_calms21_task3.sh           # ✨ NEW: Training script
├── CALMS21_ADAPTATION.md            # ✨ NEW: Documentation
└── data/                            # Place .npy files here
    ├── calms21_task3_train.npy
    └── calms21_task3_test.npy
```

## 🔑 Key Features

1. ✅ **Proper Graph Topology**: Matches mouse skeleton structure
2. ✅ **Binary Classification**: Task 3 setup (behavior present/absent)
3. ✅ **Class Weights**: Handles extreme imbalance (Table 7)
4. ✅ **Data Augmentation**: Rotation, shift, move
5. ✅ **Paper-Compliant**: Uses exact hyperparameters from Section F.6
6. ✅ **Ready to Train**: Just add data and run

## 🐛 Potential Issues to Watch

1. **Class Imbalance**: Some behaviors are very rare (<1% frames)
   - Solution: Class weights already configured

2. **Memory Usage**: Batch size 128 may require 11GB+ GPU
   - Solution: Use `--half` flag or reduce batch size

3. **Data Conversion**: CalMS21 → MS-G3D format happens in feeder
   - No preprocessing needed, but first epoch may be slower

## 📚 References

- **Original MS-G3D**: [github.com/kenziyuliu/MS-G3D](https://github.com/kenziyuliu/MS-G3D)
- **CalMS21 Dataset**: [data.caltech.edu/records/1991](https://data.caltech.edu/records/1991)
- **Paper**: "The Multi-Agent Behavior Dataset: Mouse Dyadic Social Interactions" (arXiv:2104.02710)

## ✅ Next Steps

1. Download CalMS21 Task 3 data
2. Place in `MS-G3D/data/` directory
3. Run training script
4. Monitor performance and adjust if needed

The adaptation is **complete and ready to use**! 🎉
