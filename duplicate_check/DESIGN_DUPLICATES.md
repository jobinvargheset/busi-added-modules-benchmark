# Paper 4: near-duplicate check on BUSI (rule written 12 Dec 2026, before any output was seen)

**Why:** the rerun removed only exact copies (1 image). Near-copies in both the training and test sets would inflate BUSI scores.

## Search
All pairs of the 779 images are scored, as they are and with one image mirrored left to right:
- **Whole image:** correlation of the fine texture after both images are resized to 128 x 128. Finds copies with another size, brightness or contrast, or with added markers.
- **Shift / crop:** highest cross-correlation of the fine texture at one quarter of the original size. Finds cropped or shifted copies.

**Threshold:** the highest score found between BUSI images and 150 random BUS-BRA images (seed 2026). These come from different patients, so none of them can be a copy. A BUSI pair above either threshold is *flagged*.

## Decision
- Flagged pairs, and some just below the threshold, are looked at side by side, without looking at the Dice scores.
- **Near-duplicate** = the same ultrasound frame (same speckle pattern), possibly cropped, rescaled, mirrored or with markers. Two different views of one lesion are noted separately as "possibly the same patient".

## Analysis (no retraining)
- Test images with a confirmed near-duplicate in the training or validation set are removed, and the primary BUSI comparison (Wilcoxon, Holm over 6, bootstrap CI) and the normal-image false-alarm rate are computed again.
- The second version, also removing "possibly the same patient" images, is reported too.
- This is a post hoc sensitivity analysis. The original result stays the primary result, and both are reported whatever they show.

## Limits
A copy that was both cropped and rescaled, or rotated, can be missed. BUSI has no patient identifiers, so different images of one patient cannot be found reliably.
