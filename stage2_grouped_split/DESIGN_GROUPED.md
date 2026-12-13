# Paper 4: retraining on a BUSI split that keeps repeated frames together
Plan written 12 Dec 2026, before any training on this split.

## Why
In the first split (`rerun/`), 52 of 156 test images showed the same frame as a training or validation image. Removing them changed the main BUSI result (ResUNet vs composite network no longer significant). Removing test images afterwards does not repair training and model selection, so all models are trained again.

**What was already known when this plan was written:** all results of the first split, with and without the repeated frames, and the BUS-BRA results of those models. This plan is therefore "written before the retraining", not blind to earlier results. Models, loss, settings and endpoints are copied unchanged from `rerun/DESIGN.md`, so nothing is tuned to the earlier results.

## Split (`split_grouped.csv`, made by `make_split.py`, seed 2026)
- **Groups:** images linked directly or through other images by (a) a pair score above the threshold of the duplicate check, except pairs that were judged unrelated on viewing, or (b) a viewed pair judged "same frame" or "possibly same patient". Not all flagged train-train pairs were viewed. A wrong link only keeps two unrelated images together, which does no harm.
- 779 images form 579 groups. Groups are divided 70 / 10 / 20, stratified by class.
- The 8 groups with mixed labels (for example the same frame as benign and as malignant) all go to training.
- Training uses every image of its groups. Validation and test use **one image per group** (the first by file number), so test images are independent of each other as far as the check can tell. The other images of those groups are not used.

| | Benign | Malignant | Normal | Total |
|---|---|---|---|---|
| Training | 314 | 153 | 97 | 564 |
| Validation | 31 | 17 | 9 | 57 |
| Test | 62 | 35 | 18 | 115 |
| Not used | 30 | 4 | 9 | 43 |

## Training
Unchanged: 12 configurations x 3 seeds (0, 1, 2) = 36 runs; minimum 50 epochs; same loss rule (the positive-pixel weight is computed again from the new training set), optimiser, augmentation, inference and metrics. All runs use `fast_elastic` and the 50-epoch minimum from the start. Order: main comparison (21 runs), then ablations (15 runs).

## Analysis
- **Primary endpoint:** lesion Dice on the 97 BUSI test images with a lesion, averaged over 3 seeds. Composite network vs 6 baselines: Wilcoxon, Holm over 6, mean difference with 95% bootstrap CI (10,000 resamples). "Better" needs Holm p < 0.05 and a CI without 0.
- **Secondary:** (a) the same on BUS-BRA, own Holm family; (b) five ablations on BUSI, own Holm family; (c) PU-UNet vs ResUNet on BUSI and BUS-BRA, Holm over 2 (exploratory in the first analysis, planned here).
- **Descriptive:** false alarms on the 18 normal images, calibration, uncertainty, missed lesions.

## Reporting
- These results become the main results of the paper **whatever they show**. The first split is reported in the supplement, with the size of the change.
- If only the main comparison is finished, the ablation is reported from the first split and labelled so.
- No run is dropped or repeated because of its result. A technical failure is repeated only if it did not finish, and is logged.

## Limits known now
97 lesion images give less power than 129. BUSI has no patient identifiers. Copies that were rotated, or both cropped and rescaled, can be missed.

## Change log
- **13 Dec 2026 (after the statistics had been run):** `MATPUSeg_s1` stalled. Its validation Dice is identical (0.393240) from epoch 30 to its stop at epoch 50 while the loss stays finite, so the weights no longer changed. Likely cause: the mixed-precision gradient scaler skipped all updates after non-finite gradients (not logged, so not proven). The run finished, so by the reporting rule it is kept in all main results. **Exploratory addition:** all comparisons repeated without this run (`analysis/frozen_seed.py`, `14_exploratory_without_frozen_seed.csv`). No other run of either stage shows this pattern, except the failed BCE + Dice run (seed 0) of the first stage, which was already reported.
