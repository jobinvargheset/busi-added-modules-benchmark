# Paper 4 (MATPUSeg) rerun: design fixed before any result (10 Dec 2026)

Note on this public copy: remarks about an earlier unpublished draft were removed. The design itself is unchanged.

Everything below was decided before any training was run. Any later change is logged at the end of this file with its date and reason.

## Data
- **Main dataset:** BUSI (Al-Dhabyani et al., 2020). Kaggle copy `aryashah2k/breast-ultrasound-images-dataset` (`Dataset_BUSI_with_GT`); the notebook finds the folder by itself.
  - Images with several mask files (`_mask`, `_mask_1`, ...) get the union of their masks.
  - Exact duplicate images (same pixels after resizing) are removed, keeping the first. Their number is logged.
  - Split: stratified by class (benign / malignant / normal), 70 / 10 / 20, split seed 2026. The split is fixed for all models and seeds and saved to `split.csv`.
  - BUSI has no patient IDs, so a patient-level split is not possible. This is stated as a limitation.
- **External test set (zero-shot, never used for training or model choice):** BUS-BRA (Gómez-Flores et al., Medical Physics 2024; Zenodo 10.5281/zenodo.8231412, CC BY 4.0), 1,875 images from 1,064 patients, Brazil.
- Images: grayscale, resized to 256 × 256 (bilinear; masks nearest), copied to 3 channels, ImageNet mean/std normalisation.

## Models (all trained from scratch except ResNet34-UNet)
| Model | Notes |
|---|---|
| U-Net | Ronneberger 2015; base width 32, BatchNorm |
| Attention U-Net | Oktay 2018; additive attention gates; width 32 |
| U-Net++ | Zhou 2018; nested skips; width 32; no deep supervision |
| ResUNet | Exactly the ResUNet in the original Kaggle notebook |
| PU-UNet | Exactly the PU-UNet in the original Kaggle notebook (the predecessor) |
| ResNet34-UNet | ImageNet-pretrained ResNet34 encoder (torchvision) + U-Net decoder. Strong practical baseline. Replaces TransUNet, which needs the R50-ViT-B/16 checkpoint and several times the compute. |
| **MATPUSeg** | SPU-ResBlocks (log-space product-unit convolution, Eq. 1) at every encoder and decoder level, channels 32/64/128/256, bottleneck 16×16×512; Dual Attention Gates on the skips (SE channel attention r = 8, then spatial attention conditioned on the decoder signal); 2-layer Transformer bottleneck (8 heads, d = 512, MLP ratio 2, dropout 0.1, learned positional embedding); MC-dropout (p = 0.3) before the output head; deep supervision on 3 decoder levels (weight 0.4). |

**Ablations (Part B):** MATPUSeg without product units (ordinary conv in place of StableConvPU), without DAG (plain concatenation), without Transformer, without MC dropout (deterministic), and with BCE + Dice loss instead of AFTL.

## Training (identical for every model)
- AdamW, lr 1e-3, weight decay 1e-4, batch 8, 100 epochs max; 10-epoch linear warm-up then cosine to 1e-6; early stopping on validation Dice, patience 20; the best-validation weights are kept.
- Mixed precision (fp16) except the product-unit convolution, which runs in fp32.
- Loss for every model: Adaptive Focal Tversky Loss = BCE with positive-pixel weight (negative/positive pixel ratio of the training set, clipped to [1, 20]) + Focal Tversky (α = 0.7, γ = 4/3, i.e. (1 − TI)^0.75). MATPUSeg adds deep supervision.
- Augmentation (training only): horizontal and vertical flips (p = 0.5), rotation ±30°, shear ±10°, elastic deformation (α = 1, σ = 10), brightness and contrast ±0.2, Gaussian noise σ = 0.02.
- **3 seeds per model** (0, 1, 2), changing initialisation and data order; the split stays fixed.

## Inference
- 0.5 threshold on the probability.
- Deterministic models: mean of the original and the horizontally flipped prediction.
- MC-dropout models: K = 30 stochastic passes (half of them on the flipped image); the mean is the prediction, the predictive entropy is the uncertainty.
- Temperature scaling fitted on the validation set (pixel NLL), for every model. It does not change the masks, only the calibration.

## Metrics
- Per image: Dice, IoU, precision, recall, HD95 (pixels at 256 × 256). Empty prediction on a lesion image: Dice 0 and HD95 = image diagonal (362 px). Normal image (empty truth): counted as a false positive if any pixel is predicted.
- Pooled pixel AUC and AP; ECE (10 bins) before and after temperature scaling.
- Uncertainty: Spearman correlation between per-image mean entropy and 1 − Dice; pixel-level AUROC of entropy for finding wrong pixels.
- Parameters, latency (ms per image, batch 1, GPU).

## Pre-specified analysis
- **Primary endpoint:** Dice on the BUSI test images that have a lesion (benign + malignant), each image's Dice averaged over the 3 seeds.
- MATPUSeg vs each of the 6 baselines: two-sided Wilcoxon signed-rank test, Holm correction over the 6 tests; mean difference with a 10,000-resample bootstrap 95 % CI over images.
- Same test on the external BUS-BRA set (secondary, separate Holm family).
- Ablation: each of the 5 variants vs full MATPUSeg, Wilcoxon + Holm over 5.
- Seed spread: mean ± SD over seeds of each run's mean Dice.
- A model is called better only if Holm p < 0.05 **and** the CI excludes 0. Results are reported whatever they show, including if MATPUSeg does not win.

## Compute plan (Kaggle, one GPU)
- **Part A** (main comparison): 7 models × 3 seeds = 21 runs.
- **Part B** (ablations): 5 variants × 3 seeds = 15 runs.
- Each part is one Kaggle run (`PART = "A"` or `"B"` in the first cell). The notebook stops starting new runs after 11 h and saves after every run.

## Change log
- **10 Dec 2026, before any result (platform only, design unchanged):** added a Google Colab version (`matpuseg_rerun_colab.ipynb`) because the Kaggle GPU quota was used up. The shared code gained (a) `PART = "AB"` to run both parts in one go, (b) optional checkpoints every 5 epochs (Colab only; off on Kaggle) so a training continues after a disconnect, and (c) a time-budget setting. An uninterrupted training is unchanged (same data order as the Kaggle notebook). A training resumed from a checkpoint continues with a new fixed data-order seed (seed × 1000 + epoch), so it is not bit-identical to an uninterrupted run; each resume is written to the log.
- **11 Dec 2026 (implementation speed, design unchanged):** the first Colab session ran at about 145 s per epoch because torchvision's `ElasticTransform` takes about 555 ms per image on the CPU (Colab has 2 CPU cores), which would have made the full run take over 100 h. It was replaced by `fast_elastic`, the same transform (uniform noise, Gaussian blur σ = 10 with an 81-pixel kernel and reflect padding, scaled by α/size = 1/256, bilinear for images and nearest for masks) with the blur done in scipy: about 20 ms per image. Checked: displacement SD 6.82e-5 vs torchvision 6.91e-5 (ratio 0.987), and for an identical displacement field the warped images agree to 3e-5. Note for the paper: with the draft's α = 1 the elastic displacement is about 0.01 pixel, so this augmentation has almost no effect. **MATPUSeg_s0 (finished) and PUUNet_s0 (resumed from its checkpoint) were trained with the torchvision version;** all other trainings use `fast_elastic`, except the first epochs of ResNet34UNet_s0, which ran on 11 Dec (about 05:35 UTC) from the old notebook copy opened by mistake. Because the two give the same transform, these runs are kept; this is stated in the paper.
- **11 Dec 2026, AMENDMENT to the stopping rule (decided by the author before any statistical analysis):** early stopping is now allowed only after at least **50 epochs** (`min_epochs = 50`); patience 20 and best-validation weights are unchanged. **Reason:** during the 10-epoch warm-up the validation Dice of the plain baselines fluctuates strongly, and under the original rule some baselines stopped at epoch ~25–45 with weights from a very early epoch (Attention U-Net s1 and U-Net++ s1 after about 25 epochs, BUSI Dice 0.49 and 0.44; U-Net++, U-Net and Attention U-Net s0 after 43–46 epochs), while runs that trained 80–100 epochs reached 0.71–0.74. Keeping them would undertrain the baselines and favour MATPUSeg. **Effect:** a run that stopped at or after epoch 50 stops at exactly the same epoch under the new rule, so those results are kept unchanged; every run that stopped before 50 epochs is redone automatically (the code compares `epochs_run` in its summary), and the old run is kept in `output/runs_superseded/` and reported in the supplement. The amendment can only help the baselines. Seen before the amendment: BUSI test results of 13 runs (Part A, seeds 0–1) printed in the training log; no statistics had been run.
- **12 Dec 2026 (found at analysis):** the code computed the uncertainty correlation with the entropy averaged over the predicted-or-true lesion area, not the whole-image mean entropy planned above. Both are saved per image; the planned one is reported first. Exploratory additions, labelled as such: BUS-BRA ablation, patient-level bootstrap, BCE + Dice without its failed seed, false alarms by area threshold.
