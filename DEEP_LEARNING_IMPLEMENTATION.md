# Deep Learning Implementation for MABe Competition

## Overview
This implementation combines the Task 2 baseline's 1D CNN architecture with Kaggle competition data format.

## Files Created

### 1. Data Conversion
**File**: `prepare_kaggle_data_for_baseline.py`
- Converts Kaggle parquet files → baseline .npy format
- Handles mouse pair generation (all permutations)
- Maps body parts (18 → 7 core parts required by baseline)
- Converts interval annotations → frame-level labels
- **Output**: `data/kaggle_train.npy`, `data/kaggle_test.npy`

### 2. Model Configuration
**File**: `mab-e-baselines-master/configs/kaggle_task2_config.py`
- Architecture: 1D CNN (proven best in paper)
- Context: ±100 frames (200 total)
- Frame gap: 2 (samples every other frame)
- Augmentation: True (rotations, flips)
- Batch size: 128
- Learning rate: 1e-4 (fine-tuning rate)
- Epochs: 20

### 3. Training Script
**File**: `train_kaggle_dl.py`
- Loads converted .npy data
- Uses baseline's training loop
- Optional pretrained model loading
- Model checkpointing & early stopping
- Saves results to `results/kaggle_dl/`

### 4. Inference Script (TODO)
**File**: `predict_kaggle_dl.py` (to be created)
- Load trained model
- Process test sequences
- Generate frame-level predictions
- Convert to intervals using `predict_multiclass_adaptive()`
- Create submission.csv

## Workflow

### Step 1: Convert Data
```bash
# Convert full training data
python prepare_kaggle_data_for_baseline.py

# Or test with subset first
python prepare_kaggle_data_for_baseline.py --max-videos 50

# Or just test data
python prepare_kaggle_data_for_baseline.py --train-only
```

**Output**:
- `data/kaggle_train.npy`: Training sequences
- `data/kaggle_test.npy`: Test sequences

### Step 2: Train Model
```bash
# Basic training
python train_kaggle_dl.py

# With custom parameters
python train_kaggle_dl.py --epochs 30 --batch-size 256

# With pretrained model (transfer learning)
python train_kaggle_dl.py --pretrained results/task1/model.h5
```

**Output**:
- `results/kaggle_dl/model_best.h5`: Best model checkpoint
- `results/kaggle_dl/kaggle_model_seed_42_model.h5`: Final model
- `results/kaggle_dl/*_results.csv`: Metrics

### Step 3: Generate Predictions (TODO)
```bash
python predict_kaggle_dl.py --model results/kaggle_dl/model_best.h5
```

**Output**:
- `submission.csv`

## Current Status

✅ **Completed**:
1. Data conversion pipeline
2. Model configuration
3. Training script
4. Tested with 5 videos (54 sequences created)

⏳ **Remaining**:
1. Inference script (`predict_kaggle_dl.py`)
2. Full data conversion (all 848 labeled videos)
3. Model training
4. Hyperparameter tuning

## Data Format Details

### Input (Kaggle Format)
```
train_tracking/{lab_id}/{video_id}.parquet
├── Columns: video_frame, mouse_id, bodypart, x, y
└── Long format (one row per body part per frame)

train_annotation/{lab_id}/{video_id}.parquet
├── Columns: agent_id, target_id, action, start_frame, stop_frame
└── Interval format
```

### Output (Baseline Format)
```python
{
    'annotator-id_0': {
        'sequence_0': {
            'keypoints': np.array(shape=(n_frames, 2, 7, 2)),  # 2 mice, 7 parts, x/y
            'annotations': np.array(shape=(n_frames,)),         # frame-level labels
            'metadata': {
                'video_id': int,
                'agent_id': int,
                'target_id': int,
                'vocab': {'action': idx, ...},
                'fps': float,
                ...
            }
        },
        ...
    }
}
```

## Body Part Mapping

Required baseline parts (7):
1. body_center ✓ (always available)
2. nose ✓ (always available)
3. tail_base ✓ (always available)
4. ear_left ✓ (or forepaw_left)
5. ear_right ✓ (or forepaw_right)
6. lateral_left ✓ (or forepaw_left)
7. lateral_right ✓ (or forepaw_right)

Missing parts are filled with NaN.

## Model Architecture

```
Input: (201, 28)  # 201 frames × 28 features (2 mice × 7 parts × 2 coords)
├── BatchNormalization
├── Conv1D(128, kernel=5) + Dropout(0.5)
├── Conv1D(64, kernel=5) + Dropout(0.5)
├── Conv1D(32, kernel=5) + Dropout(0.5)
├── Flatten
└── Dense(num_classes, activation='softmax')

Loss: Categorical cross-entropy
Optimizer: Adam (lr=1e-4)
Metrics: F1 score
```

## Expected Results

Based on baseline paper:
- **Task 2 F1 scores**: 0.4-0.6 (varies by behavior)
- **Better for**: attack, chase (high frequency)
- **Worse for**: rare behaviors (submit, avoid)

## Next Steps

1. **Create inference script** - Highest priority
2. **Run full data conversion** - Process all 848 videos
3. **Train baseline model** - Get initial results
4. **Hyperparameter tuning** - Improve performance
5. **Ensemble with GBM** - Combine with Kaggle baseline

## Notes

- Label imbalance: ~99% of frames are "other" (no specific behavior)
- Might need class weights or focal loss
- Consider training separate binary classifiers per action
- Post-processing crucial: temporal smoothing, minimum duration filtering

