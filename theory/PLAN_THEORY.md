# Paper 4: plan for the theory part (written 13 Dec 2026, before any of these analyses was run)

Status: post hoc. The main results were already known. Must be labelled exploratory in the paper.
Data: saved outputs only. No new training. Threshold tests use seed 0, the only seed with saved probabilities and weights.

## T1. What the training loss does to the 0.5 threshold
Setting: eta = true lesion probability of a pixel, q = network output, w = positive-pixel weight (11.65), alpha = 0.7.
TI = TP/(alpha G + (1-alpha) P). Loss = weighted BCE (mean over N pixels) + phi(1-TI), phi(u) = u^0.75.
- Weighted BCE alone: q = w eta/(w eta + 1 - eta), so q >= 0.5 means eta >= 1/(1+w) = 0.079.
- Combined loss: q >= 0.5 means eta >= eta_c, eta_c = [2 + lam (1-alpha) TI] / [2(1+w) + lam], lam = N phi'(1-TI)/D.
  This is a weighted mean of 1/(1+w) and (1-alpha) TI, so eta_c <= max(0.079, 0.3 TI) < 0.5 for every architecture.
- The output that corresponds to eta = 0.5 is at least tau_w = w/(1+w) = 0.921.
Predictions, tested with the fixed threshold tau_w = 0.921 (not tuned):
- P1: the share of normal images with a false lesion and the false area fall in every model trained with the weighted loss.
- P2: precision on lesion images rises and recall falls. Change in mean lesion Dice: reported, no direction predicted.
- P3: the variant trained with unweighted BCE + Dice is not covered by tau_w (its w is 1).
The theory assumes a pixelwise optimal network. The observed pixel frequency by output bin is compared with the curve.

## T2. When a better lesion-only Dice is worth a higher false-alarm rate
Score over all images, with Dice = 1 for a correctly empty mask and 0 for a false lesion in a normal image:
S(pi) = (1-pi) D + pi (1-F), pi = share of normal images, D = lesion Dice, F = false-alarm rate.
If model A has the higher D and the higher F, then B is better for pi > pi* = dD/(dD + dF).
Reported: pi* for all pairs, D from BUSI and from BUS-BRA, F from the 18 normal images; image bootstrap (10,000) for pi*.
D is also invariant to F: lesion-only Dice carries no information about F.

## T3. Product units and speckle
x_i = s_i n_i with independent ln n_i of variance sigma^2; weights a_i, A = sum a_i.
- Product unit: ln y = sum a_i ln x_i, noise SD = sigma ||a||, response to a contrast c = A ln c. CNR = |A| ln c/(sigma ||a||).
- Convolution, same weights: CNR = |A|(c-1)/(sd(n)/mean(n) ||a||).
- For small noise the two noise terms agree, and ln c <= c - 1, so the product unit has no CNR advantage for c > 1. They agree to first order.
- Its real property is gain invariance: y(gx) = g^A y(x).
- Log-compressed B-mode images already have additive speckle, so the multiplicative model does not apply to the input.
Check: simulation with Rayleigh speckle; numerical check of every formula. The trained weights are inspected if the PU-UNet weights can be read.

## Rules
All results are reported whatever they show. If P1 fails, the paper says so. Formulas are checked numerically and symbolically before use.

## Status note (13 Dec 2026)
T1 was then run on the two seed-0 files available locally (composite network, ResUNet): P1 held in both. T2 was run on the saved per-image results of all three seeds. These are post hoc.

## Amendment 1: confirmatory runs with new seeds (written after the note above and before any of these runs)
The other seed-0 files could not be fetched. New trainings give a stronger test, because the predictions are fixed first.
- Same split, code, loss and settings as stage 2. New seeds: 3, 4, 5. No Google Drive is used.
- Configurations: ResUNet, composite network, PU-UNet, ResNet34-UNet with the planned loss; ResUNet trained with unweighted BCE + Dice (ResUNet_BCEDice).
- Fixed thresholds: 0.5 and tau_w = 0.9209. No threshold is tuned.

Confirmatory hypotheses (each on the mean over the new seeds):
- C1 (main): for the four configurations with the weighted loss, the false-lesion area in the 18 normal images is smaller at tau_w than at 0.5. This direction is guaranteed for any network, so the size is what is tested: the mean false-alarm rate over the four configurations falls by at least 20 percentage points.
- C2: lesion Dice at tau_w is not worse than at 0.5 by more than 0.02 on BUSI (n = 97) and on BUS-BRA (n = 1,875): lower limit of the 95% image-bootstrap CI above -0.02, per configuration.
- C3: the observed lesion frequency in the output bin 0.45 to 0.55 is below 0.30 for the weighted loss (theory: at most max(0.079, 0.3 TI)), in every configuration on BUSI.
- C4: ResUNet trained with the unweighted loss has a lower false-alarm rate at 0.5 than ResUNet with the planned loss.
- C5 (replication): ResUNet has a higher lesion Dice than the composite network and than PU-UNet on both datasets, 95% CI excluding zero, at threshold 0.5.
- C6: the composite network still has a higher false-alarm rate than ResUNet at tau_w.
Also recorded, without hypotheses: gradient-scaler value and skipped steps per epoch (to see a stalled run), and the product-unit weight sums and norms.
A stalled or failed run is reported and kept. Everything is reported whatever it shows.

## Correction to T3 (13 Dec 2026, before any confirmatory result was seen; C1 to C6 are unchanged)
The contrast-to-noise comparison in T3 depends on the region whose noise is used. For a lesion darker than its surroundings (c < 1), |ln c| > 1 - c, so the statement "no advantage for c > 1" does not settle the usual case. It is replaced by a symmetric measure, the ROC area for telling two regions apart:
- Equal positive weights on n independent pixels: the convolution is the arithmetic mean and the product unit the geometric mean. To first order the detection index is sqrt(n)|ln c|/(sqrt(2) v) for the convolution and sqrt(n)|ln c|/(sqrt(2) sigma) for the product unit, with v the coefficient of variation and sigma the SD of the log amplitude. Rayleigh speckle: v = 0.523, sigma = 0.641, so the product unit is the weaker detector for lesions darker or brighter than the background. Gamma speckle: sigma > v always (trigamma(L) > 1/L).
- On a log-compressed image z = ln x, an ordinary convolution gives the sum of w ln x, the logarithm of a product unit on the amplitudes. Ordinary convolutions therefore already compute the multiplicative combination for B-mode images.
Limits: a single unit, not a network; independent pixels; ideal log compression.
