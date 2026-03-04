import numpy as np
from collections import Counter

print("Loading kaggle_train.npy...")
data = np.load('kaggle_train.npy', allow_pickle=True).item()

annotator_data = data['annotator-id_1']

print(f"\nTotal sequences: {len(annotator_data)}")

# Get vocabulary from first sequence
sample_key = list(annotator_data.keys())[0]
global_vocab = annotator_data[sample_key]['metadata']['global_vocab']

print(f"\nGlobal vocabulary ({len(global_vocab)} classes):")
print(global_vocab)

# Collect all annotations
all_annotations = []
for seq_key, seq_data in annotator_data.items():
    all_annotations.extend(seq_data['annotations'].tolist())

all_annotations = np.array(all_annotations)

print(f"\n{'='*80}")
print("CLASS DISTRIBUTION IN TRAINING DATA")
print(f"{'='*80}")

# Count occurrences
class_counts = Counter(all_annotations)

# Create reverse vocab mapping
inv_vocab = {v: k for k, v in global_vocab.items()}

# Calculate percentages
total_frames = len(all_annotations)
print(f"\nTotal frames: {total_frames:,}")

print(f"\n{'Class ID':<10} {'Class Name':<25} {'Frame Count':<15} {'Percentage':<10}")
print("-" * 70)

# Sort by class ID
for class_id in sorted(global_vocab.values()):
    count = class_counts.get(class_id, 0)
    class_name = inv_vocab.get(class_id, f'unknown_{class_id}')
    percentage = 100 * count / total_frames
    print(f"{class_id:<10} {class_name:<25} {count:<15,} {percentage:>6.2f}%")

print("-" * 70)

# Classes with zero frames
classes_with_data = set(class_counts.keys())
classes_in_vocab = set(global_vocab.values())
missing_classes = classes_in_vocab - classes_with_data

if missing_classes:
    print(f"\n{'='*80}")
    print(f"CLASSES WITH ZERO FRAMES ({len(missing_classes)} classes)")
    print(f"{'='*80}")
    for class_id in sorted(missing_classes):
        class_name = inv_vocab.get(class_id, f'unknown_{class_id}')
        print(f"  {class_id:2d}. {class_name}")
else:
    print(f"\n✅ All {len(global_vocab)} classes have at least some training data!")

# Classes with very few frames (< 0.1%)
print(f"\n{'='*80}")
print(f"RARE CLASSES (< 0.1% of frames)")
print(f"{'='*80}")
rare_threshold = 0.001 * total_frames
for class_id in sorted(global_vocab.values()):
    count = class_counts.get(class_id, 0)
    if 0 < count < rare_threshold:
        class_name = inv_vocab.get(class_id, f'unknown_{class_id}')
        percentage = 100 * count / total_frames
        print(f"  {class_id:2d}. {class_name:<25} {count:,} frames ({percentage:.4f}%)")
