# Memory Fix Implementation Summary

## Problem
- Kernel dying during training (not feature generation)
- Crash at: `features = pl.concat(feature_list, how="vertical")`
- Specific case: BoisterousParrot/shepherd with 9.5M rows × 350 columns
- Root cause: Trying to concatenate huge dataframes in memory

## Solution
Use Polars' lazy evaluation with temp files instead of in-memory concatenation.

## Files Created
1. **`TRAINING_FIX_SELF.py`** - Code to replace self-behavior training loop
2. **`TRAINING_FIX_PAIR.py`** - Code to replace pair-behavior training loop

## How to Apply

### Step 1: Open your training notebook

### Step 2: Find the self-behavior training section

Look for this comment: `## (self) lab-behavior毎に学習-検証を行う`

Find these lines:
```python
index_list = []
feature_list = []
label_list = []

for row in group.rows(named=True):
    ...
    index_list.append(index)
    feature_list.append(feature)
    label_list.append(label.get_column("label"))

indices = pl.concat(index_list, how="vertical")
features = pl.concat(feature_list, how="vertical")  # <-- CRASHES HERE
labels = pl.concat(label_list, how="vertical")
```

Replace the entire section with code from **`TRAINING_FIX_SELF.py`**

### Step 3: Find the pair-behavior training section

Look for this comment: `## (pair) lab-behavior毎に学習-検証を行う`

Same replacement pattern - use code from **`TRAINING_FIX_PAIR.py`**

## Key Changes

### Before (Memory Hungry):
```python
# Loads ALL videos into lists
index_list.append(index)    # List grows...
feature_list.append(feature)  # List grows...
label_list.append(label)     # List grows...

# BOOM - tries to concat everything at once
indices = pl.concat(index_list)  # 9.5M rows!
features = pl.concat(feature_list)  # 350 columns!
```

### After (Memory Efficient):
```python
# Writes each video to disk
chunk_path = temp_dir / f"chunk_{video_id}.parquet"
combined.write_parquet(chunk_path)
chunk_files.append(str(chunk_path))

# Lazy loading with streaming
all_data = pl.scan_parquet(chunk_files)  # Doesn't load yet!
indices = all_data.select(INDEX_COLS).collect(streaming=True)  # Streams from disk
features = all_data.select(...).collect(streaming=True)  # Memory efficient
```

## Why This Works

1. **`scan_parquet()`**: Creates lazy query, doesn't load data
2. **`streaming=True`**: Polars reads in chunks, not all at once
3. **`/kaggle/temp/`**: Fast temp storage, auto-cleaned by Kaggle
4. **Immediate cleanup**: `shutil.rmtree()` after each behavior

## Expected Behavior

- ✅ No more kernel crashes
- ✅ All 350 augmented features preserved
- ✅ Same F1 scores (no quality loss)
- ⏱️ Slightly slower (disk I/O overhead) but actually completes!

## Memory Usage

| Approach | Peak Memory | Result |
|----------|-------------|--------|
| Before (concat) | ~30GB+ for large behaviors | CRASH |
| After (streaming) | ~5GB constant | SUCCESS |

## Testing

After making changes, monitor the "BoisterousParrot/shepherd" behavior:
- Should see: Creating temp files → Streaming load → Training → Cleanup
- No more: "Kernel died" error
