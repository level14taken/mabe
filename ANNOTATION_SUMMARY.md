# MABe Training Data Analysis - Annotation Summary

## Overview

This document summarizes the training data annotations for the mouse behavior detection task, including self-behaviors.

---

## Raw Data Statistics

### Videos and Events
- **Total videos with labels:** 848
- **Total behavior events:** 83,620
- **Total frames with behaviors:** 5,327,345
- **Average duration per event:** 63.71 frames

### Breakdown by Interaction Type

| Type | Events | % of Events | Frames | % of Frames |
|------|--------|-------------|---------|-------------|
| **Pair interactions** (mouse→mouse) | 74,818 | 89.5% | 4,718,204 | 88.6% |
| **Self behaviors** (mouse→self) | 8,802 | 10.5% | 609,141 | 11.4% |

---

## Behavior Types (37 unique behaviors)

### Pair Behaviors (26 types)
Interactions between two different mice:
- `allogroom`, `approach`, `attack`, `attemptmount`, `avoid`, `chase`, `chaseattack`
- `defend`, `disengage`, `dominance`, `dominancegroom`, `dominancemount`
- `ejaculate`, `escape`, `flinch`, `follow`, `intromit`, `mount`
- `reciprocalsniff`, `shepherd`, `sniff`, `sniffbody`, `sniffface`, `sniffgenital`
- `submit`, `tussle`

### Self Behaviors (11 types)
Individual mouse behaviors:
- `biteobject`, `climb`, `dig`, `exploreobject`, `freeze`
- `genitalgroom`, `huddle`, `rear`, `rest`, `run`, `selfgroom`

---

## Top 10 Most Common Behaviors (Raw Data)

| Rank | Behavior | Type | Events | Frames | Avg Duration |
|------|----------|------|--------|--------|--------------|
| 1 | sniff | pair | 37,837 | 2,150,590 | 56.8 frames |
| 2 | sniffgenital | pair | 7,862 | 703,931 | 89.5 frames |
| 3 | attack | pair | 7,462 | 518,870 | 69.5 frames |
| 4 | **rear** | **self** | **4,408** | **230,889** | **52.4 frames** |
| 5 | sniffbody | pair | 3,518 | 103,274 | 29.4 frames |
| 6 | approach | pair | 3,270 | 85,968 | 26.3 frames |
| 7 | sniffface | pair | 2,811 | 71,527 | 25.4 frames |
| 8 | mount | pair | 2,747 | 284,931 | 103.7 frames |
| 9 | escape | pair | 2,071 | 90,304 | 43.6 frames |
| 10 | reciprocalsniff | pair | 1,492 | 40,682 | 27.3 frames |

**Note:** `rear` (self-behavior) is the 4th most common behavior overall!

---

## Training Data (Pairwise Sequences)

### Sequence Statistics
- **Total training sequences:** 490
- **Average events per sequence:** 62.6
- **Total training events (with duplication):** 30,659
- **Total training points (frames):** 1,661,385

### How Sequences Are Created
For each video with 4 mice, we create 12 pairwise sequences:
- Mouse1→Mouse2, Mouse1→Mouse3, Mouse1→Mouse4
- Mouse2→Mouse1, Mouse2→Mouse3, Mouse2→Mouse4
- Mouse3→Mouse1, Mouse3→Mouse2, Mouse3→Mouse4
- Mouse4→Mouse1, Mouse4→Mouse2, Mouse4→Mouse3

Each sequence contains:
- **Pair behaviors** between the agent and target
- **Self-behaviors** of the agent mouse

---

## Top 15 Behaviors in Training Sequences

| Rank | Behavior | Type | Events | % Events | Frames | % Frames | Avg Duration |
|------|----------|------|--------|----------|--------|----------|--------------|
| 1 | **rear** | **self** | **6,632** | **21.63%** | **357,002** | **21.49%** | **53.8 frames** |
| 2 | sniff | pair | 5,688 | 18.55% | 226,681 | 13.64% | 39.9 frames |
| 3 | sniffgenital | pair | 2,265 | 7.39% | 111,671 | 6.72% | 49.3 frames |
| 4 | approach | pair | 2,111 | 6.89% | 59,368 | 3.57% | 28.1 frames |
| 5 | escape | pair | 1,778 | 5.80% | 83,088 | 5.00% | 46.7 frames |
| 6 | attack | pair | 1,641 | 5.35% | 127,792 | 7.69% | 77.9 frames |
| 7 | reciprocalsniff | pair | 1,492 | 4.87% | 40,682 | 2.45% | 27.3 frames |
| 8 | sniffface | pair | 1,223 | 3.99% | 19,972 | 1.20% | 16.3 frames |
| 9 | **dig** | **self** | **1,114** | **3.63%** | **78,042** | **4.70%** | **70.1 frames** |
| 10 | **selfgroom** | **self** | **1,075** | **3.51%** | **65,964** | **3.97%** | **61.4 frames** |
| 11 | defend | pair | 1,017 | 3.32% | 70,645 | 4.25% | 69.5 frames |
| 12 | **climb** | **self** | **1,010** | **3.29%** | **60,334** | **3.63%** | **59.7 frames** |
| 13 | chase | pair | 763 | 2.49% | 25,622 | 1.54% | 33.6 frames |
| 14 | avoid | pair | 530 | 1.73% | 25,674 | 1.55% | 48.4 frames |
| 15 | **huddle** | **self** | **299** | **0.98%** | **24,148** | **1.45%** | **80.8 frames** |

---

## Key Insights

### Self-Behaviors Are Important!
- **`rear` is the #1 most common behavior** in training sequences (21.63% of all events)
- Self-behaviors account for **~34%** of all training events when duplicated across sequences
- Without self-behaviors, we would miss critical information about individual mouse actions

### Training Data Distribution
The data is **highly imbalanced**:
- Top 3 behaviors account for ~48% of all training events
- Many rare behaviors (<1% of events): `ejaculate`, `attemptmount`, `allogroom`, etc.
- This may require:
  - Class weighting during training
  - Focal loss or other techniques for rare classes
  - Careful evaluation metrics (not just accuracy)

### Frame-Level Training
- **1,661,385 total training frames** (at 25-30 fps, this is ~15-18 hours of video)
- Each frame is a training point with a behavior label
- Some behaviors are very short (flinch: 9.1 frames avg) vs very long (intromit: 582.7 frames avg)

---

## Data Quality Notes

1. **Event duplication:** Each behavior event appears in multiple pairwise sequences
   - Example: If Mouse1 rears, this appears in sequences: Mouse1→Mouse2, Mouse1→Mouse3, Mouse1→Mouse4
   - Raw events: 83,620 → Training events: 30,659 (duplication factor ~0.37)

2. **Missing behaviors:** Some behaviors may not appear in certain labs/datasets
   - Only 3 `ejaculate` events in the entire dataset
   - May need to handle unseen behaviors at test time

3. **Sequence length:** Sequences must have ≥100 frames to be included in training
   - This filters out very short videos

---

## Recommendations

1. ✅ **Include self-behaviors** - Critical for complete behavior modeling (already implemented)

2. **Handle class imbalance:**
   - Use class weights inversely proportional to frequency
   - Consider focal loss for rare behaviors
   - Report per-class metrics, not just overall accuracy

3. **Data augmentation:**
   - Temporal jittering
   - Spatial transformations (already in baseline)
   - Consider synthesizing rare behaviors

4. **Evaluation strategy:**
   - Stratified validation split by behavior frequency
   - Track metrics for rare vs common behaviors separately
   - Use F1-score or mAP instead of accuracy

5. **Model capacity:**
   - With 37 classes and imbalanced data, may need sufficient model capacity
   - Consider hierarchical classification (pair vs self, then specific behavior)
