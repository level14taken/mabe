"""
Replace the pair-behavior training loop with this memory-efficient version.

Find this section in your notebook (after "## (pair) lab-behavior毎に学習-検証を行う"):
    index_list = []
    feature_list = []
    label_list = []

    for row in group.rows(named=True):
        ...
        index_list.append(index)
        feature_list.append(feature)
        label_list.append(label.get_column("label"))

    indices = pl.concat(index_list, how="vertical")
    features = pl.concat(feature_list, how="vertical")
    labels = pl.concat(label_list, how="vertical")

Replace with the code below:
"""

import shutil
from pathlib import Path

# Use Kaggle's temp directory
temp_base = Path("/kaggle/temp")
temp_dir = temp_base / lab_id / behavior
temp_dir.mkdir(exist_ok=True, parents=True)

chunk_files = []

for row in group.rows(named=True):
    video_id = row["video_id"]
    agent = row["agent"]
    target = row["target"]

    agent_mouse_id = int(re.search(r"mouse(\d+)", agent).group(1))
    target_mouse_id = int(re.search(r"mouse(\d+)", target).group(1))

    data = pl.scan_parquet(WORKING_DIR / "pair_features" / f"{video_id}.parquet").filter(
        (pl.col("agent_mouse_id") == agent_mouse_id) & (pl.col("target_mouse_id") == target_mouse_id)
    )
    index = data.select(INDEX_COLS).collect(engine="streaming")
    feature = data.select(pl.exclude(INDEX_COLS)).collect(engine="streaming")

    # read annotation
    annotation_path = TRAIN_ANNOTATION_DIR / lab_id / f"{video_id}.parquet"
    if annotation_path.exists():
        annotation = (
            pl.scan_parquet(annotation_path)
            .filter(
                (pl.col("action") == behavior)
                & (pl.col("agent_id") == agent_mouse_id)
                & (pl.col("target_id") == target_mouse_id)
            )
            .collect()
        )
    else:
        annotation = pl.DataFrame(
            schema={
                "agent_id": pl.Int8,
                "target_id": pl.Int8,
                "action": str,
                "start_frame": pl.Int16,
                "stop_frame": pl.Int16,
            }
        )

    label_frames = set()
    for annotation_row in annotation.rows(named=True):
        label_frames.update(range(annotation_row["start_frame"], annotation_row["stop_frame"]))
    label = index.select(pl.col("video_frame").is_in(label_frames).cast(pl.Int8).alias("label"))

    if label.get_column("label").sum() == 0:
        continue

    # Save to temp file instead of appending to list
    chunk_path = temp_dir / f"chunk_{video_id}_{agent_mouse_id}_{target_mouse_id}.parquet"
    combined = index.hstack(feature).with_columns(label.get_column("label"))
    combined.write_parquet(chunk_path)
    chunk_files.append(str(chunk_path))

if not chunk_files:
    shutil.rmtree(temp_dir, ignore_errors=True)
    elapsed_time = datetime.timedelta(seconds=int(time.perf_counter() - start_time))
    tqdm.write(f"{0:>10,}|{0:>10,}|{0:>10,}|{'-':>10}|{str(elapsed_time):>15}|", end="\n")
    continue

# Memory-efficient loading with streaming
all_data = pl.scan_parquet(chunk_files)
indices = all_data.select(INDEX_COLS).collect(streaming=True)
features = all_data.select(pl.exclude(INDEX_COLS + ["label"])).collect(streaming=True)
labels = all_data.select("label").collect(streaming=True).get_column("label")

# Clean up immediately
shutil.rmtree(temp_dir, ignore_errors=True)

# Continue with existing training code...
tqdm.write(f"{len(indices):>10,}|{labels.sum():>10,}|{len(features.columns):>10,}|", end="")

f1 = train_validate(lab_id, behavior, indices, features, labels)
tqdm.write(f"{f1:>10.2f}|", end="")

elapsed_time = datetime.timedelta(seconds=int(time.perf_counter() - start_time))
tqdm.write(f"{str(elapsed_time):>15}|", end="\n")

# Aggressive cleanup
del indices, features, labels
gc.collect()
