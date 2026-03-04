# MABe Competition Dataset Analysis Summary

## Dataset Overview

**Total Data:**
- 8,789 videos in metadata (train.csv)
- 847 labeled annotation files
- 8,789 tracking files (including unlabeled)
- **~196 hours** of labeled video data
- **83,620 total annotations** across all behaviors

---

## 1. LABELED vs UNLABELED DATA

### Labeled Data (847 files, 196 hours)
Consists of annotations from 19 different labs/datasets:
- **Public datasets:** CalMS21 (task1, task2, supplemental), CRIM13
- **Private datasets:** 15 different research labs

### Unlabeled Data (7,942 files)
- **MABe22_keypoints:** 5,320 files (PUBLIC, UNLABELED)
- **MABe22_movies:** 2,606 files (PUBLIC, UNLABELED)
- **Other:** Some tracking files have no corresponding annotations

**Key Insight:** Massive unlabeled dataset (7,942 files) vs labeled (847 files) = **9.4x more unlabeled data**
- Strong opportunity for **semi-supervised learning, self-supervised pretraining, or pseudo-labeling**

---

## 2. DATA HOURS BY LAB

| Lab | Files | Hours | Annotations | Ann/Hour | Type |
|-----|-------|-------|-------------|----------|------|
| CalMS21_supplemental | 297 | 51.34 | 30,868 | 601.3 | PUBLIC |
| BoisterousParrot | 8 | 44.00 | 201 | 4.6 | Private |
| CalMS21_task2 | 76 | 13.81 | 6,336 | 458.8 | PUBLIC |
| JovialSwallow | 52 | 13.00 | 3,180 | 244.6 | Private |
| TranquilPanther | 25 | 11.43 | 2,379 | 208.1 | Private |
| CalMS21_task1 | 101 | 9.08 | 7,393 | 813.8 | PUBLIC |
| ElegantMink | 19 | 8.43 | 1,260 | 149.5 | Private |
| AdaptableSnail | 17 | 7.46 | 3,407 | 457.0 | Private |
| PleasantMeerkat | 35 | 5.83 | 918 | 153.0 | Private |
| InvincibleJellyfish | 33 | 5.24 | 2,137 | 408.1 | Private |
| SparklingTapir | 54 | 4.49 | 1,171 | 235.1 | Private |
| GroovyShrew | 17 | 4.17 | 6,126 | 1,467.8 | Private |
| Others | - | <4 hrs each | - | - | Mix |

**Key Insight:**
- **Public data dominates volume:** 55.5% of annotations (74.23 hours)
- **BoisterousParrot anomaly:** 44 hours but only 201 annotations (extremely sparse)
- **GroovyShrew is dense:** 1,467 annotations/hour (high quality)
- **NiftyGoldfinch is dense:** 2,825 annotations/hour (highest quality)

---

## 3. CLASS IMBALANCE & DATA SCARCITY

### Overall Distribution (37 unique behaviors)

**Top 10 Most Common:**
1. **sniff** - 37,837 (45.25%) - Dominates the dataset
2. sniffgenital - 7,862 (9.40%)
3. attack - 7,462 (8.92%)
4. rear - 4,408 (5.27%)
5. sniffbody - 3,518 (4.21%)
6. approach - 3,270 (3.91%)
7. sniffface - 2,811 (3.36%)
8. mount - 2,747 (3.29%)
9. escape - 2,071 (2.48%)
10. reciprocalsniff - 1,492 (1.78%)

### SEVERE CLASS IMBALANCE

**Imbalance Ratio: 12,612:1** (sniff vs ejaculate)

**Behaviors with <100 examples (CRITICAL SCARCITY):**
1. **ejaculate** - 3 examples (ElegantMink only) ⚠️
2. **biteobject** - 33 examples (NiftyGoldfinch only)
3. **allogroom** - 45 examples (2 labs)
4. **genitalgroom** - 50 examples (CalMS21_task1 only)
5. **dominancegroom** - 53 examples (InvincibleJellyfish only)
6. **run** - 76 examples (GroovyShrew only)
7. **submit** - 86 examples (AdaptableSnail only)

**Behaviors with 100-300 examples (MODERATE SCARCITY):**
- freeze (105), exploreobject (105), tussle (122), chaseattack (124)
- flinch (184), shepherd (201), attemptmount (223), follow (233)
- rest (233), huddle (299), disengage (279), dominance (329)

**Key Insight:**
- **19 out of 37 behaviors have <500 examples** (51% of behaviors are rare)
- **7 behaviors have <100 examples** (essentially impossible to learn with standard methods)
- **Single-lab behaviors:** Many rare behaviors appear in only 1 lab, making them lab-specific

---

## 4. ANNOTATOR DIFFERENCES

### Lab-Specific Behavior Sets

Each lab annotated different behaviors based on their research focus:

**Reproductive behaviors (CalMS21, ElegantMink, TranquilPanther):**
- sniff, sniffgenital, mount, intromit, attemptmount, ejaculate

**Aggressive behaviors (AdaptableSnail, PleasantMeerkat, SparklingTapir):**
- attack, chase, chaseattack, defend, escape, avoid, submit

**Social behaviors (CRIM13, GroovyShrew, NiftyGoldfinch):**
- approach, disengage, allogroom, selfgroom, reciprocalsniff, huddle

**Specialized (BoisterousParrot):**
- Only "shepherd" behavior (201 examples)

### Annotation Density Varies Wildly

| Lab | Annotations/Hour | Quality Assessment |
|-----|------------------|-------------------|
| NiftyGoldfinch | 2,825.2 | Very dense, many behaviors |
| GroovyShrew | 1,467.8 | Very dense |
| CalMS21_task1 | 813.8 | Dense |
| CRIM13 | 773.1 | Dense |
| CalMS21_supplemental | 601.3 | Moderate |
| BoisterousParrot | **4.6** | **Extremely sparse** ⚠️ |

**Key Insight:**
- **Annotation style varies 600x** between labs (4.6 to 2,825 ann/hour)
- Some labs annotate continuously, others only rare events
- This creates **domain shift** and **label distribution shift** across labs

---

## 5. DATA QUALITY INDICATORS

### Tracking Data Quality
- **Format:** Consistent parquet format with video_frame, mouse_id, bodypart, x, y
- **NaN values:** Very low (<1%) in sampled files
- **Tracking method:** Primarily DeepLabCut

### Annotation Format
- **Consistent structure:** All use [agent_id, target_id, action, start_frame, stop_frame]
- **Temporal annotations:** Start/stop frames indicate behavioral episodes
- **No missing data:** All expected columns present

### CalMS21 Duplication Issue
Per competition description: "Some tracking files in CalMS21 set are largely duplicated -- these were annotated by multiple individuals for different sets of behaviors."

**CalMS21 breakdown:**
- **task1:** 101 files, 9 behaviors (sniff-focused)
- **task2:** 76 files, 3 behaviors (sniff, attack, mount only)
- **supplemental:** 297 files, 10 behaviors (most comprehensive)

Likely some videos appear multiple times with different behavior annotations.

### Tracking vs Annotation Mismatch

**Labs with missing annotations:**
- **SparklingTapir:** 69 tracking files, 54 annotation files (15 missing) ⚠️
- **PleasantMeerkat:** 36 tracking files, 35 annotation files (1 missing)

---

## 6. KEY CHALLENGES & RECOMMENDATIONS

### Challenge 1: Extreme Class Imbalance
**Problem:** "sniff" has 12,612x more examples than "ejaculate"
**Recommendations:**
- Use class weights or focal loss
- Oversample rare classes
- Consider hierarchical classification (group similar behaviors)
- May need to exclude ultra-rare behaviors (<10 examples)

### Challenge 2: Massive Unlabeled Data
**Problem:** 7,942 unlabeled vs 847 labeled files
**Recommendations:**
- **Semi-supervised learning:** Pseudo-labeling, consistency regularization
- **Self-supervised pretraining:** Train on MABe22 keypoints first
- **Contrastive learning:** Learn representations from unlabeled data

### Challenge 3: Lab-Specific Behaviors
**Problem:** Many behaviors only appear in 1-2 labs
**Recommendations:**
- Meta-learning or domain adaptation approaches
- Lab-conditional models
- Transfer learning from common behaviors to rare ones

### Challenge 4: Annotation Density Variation
**Problem:** 600x variation in annotation density (4.6 to 2,825 ann/hour)
**Recommendations:**
- Sample balancing across labs
- Weighting by annotation density
- Consider removing BoisterousParrot (too sparse)

### Challenge 5: Limited Training Data
**Problem:** Only 196 hours total, spread across 37 behaviors and 19 labs
**Recommendations:**
- Data augmentation (temporal, spatial)
- Use public CalMS21 data as baseline (55% of data)
- Multi-task learning across related behaviors

---

## 7. PUBLIC vs PRIVATE DATA SPLIT

| Category | Annotations | Percentage | Hours |
|----------|-------------|------------|-------|
| **Public** (CalMS21, CRIM13) | 46,389 | 55.5% | 76.55 |
| **Private** (15 labs) | 37,231 | 44.5% | 119.42 |

**Key Insight:**
- Can train baseline models on public data alone
- Private data adds diversity but also complexity
- Test set likely contains mix of both

---

## 8. NEXT STEPS FOR MODELING

### Immediate Actions:
1. **Remove ultra-rare classes:** Consider dropping 7 behaviors with <100 examples
2. **Baseline on public data:** Start with CalMS21 + CRIM13 (55.5% of data)
3. **Check for CalMS21 duplicates:** Identify and handle duplicated videos
4. **Feature engineering:** Extract movement, distance, speed from keypoints

### Advanced Strategies:
1. **Self-supervised pretraining** on MABe22 unlabeled data
2. **Hierarchical classification:** Group behaviors by type (social, aggressive, etc.)
3. **Multi-task learning:** Predict behavior type + specific behavior
4. **Temporal modeling:** Use LSTMs/Transformers for sequence modeling
5. **Domain adaptation:** Handle lab-specific distributions

### Critical Questions to Answer:
- Are there actual duplicate videos in CalMS21? Need to verify
- What's the test set distribution? (labs, behaviors, time periods)
- Can we use MABe22 movies for video-based pretraining?
- Should we treat this as multi-label (multiple simultaneous behaviors)?

---

## Summary Statistics

- **Total annotations:** 83,620
- **Total labeled files:** 847
- **Total tracking files:** 8,789
- **Unlabeled files:** 7,942 (9.4x more than labeled)
- **Labeled hours:** 195.97 hours
- **Unique behaviors:** 37
- **Labs/datasets:** 19 labeled, 2 unlabeled
- **Class imbalance ratio:** 12,612:1
- **Severely scarce behaviors (<100 ex):** 7
- **Public data:** 55.5%
- **Private data:** 44.5%
