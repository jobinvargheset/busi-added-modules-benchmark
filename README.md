# Added modules for breast ultrasound segmentation: a controlled benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25163921.svg)](https://doi.org/10.5281/zenodo.25163921)

Code, plans, split and results for the article "Do added network modules improve breast ultrasound segmentation? A multi-seed comparison with external testing and a decision threshold derived from the loss" (Jobin Varghese, Villa College, Maldives).

| Folder | Content |
|---|---|
| `stage1_random_split` | Design, code, notebook and results of the first stage (random BUSI split) |
| `duplicate_check` | Search for repeated frames in BUSI and the sensitivity analysis. The image pairs were viewed and classed with Claude, an AI model |
| `stage2_grouped_split` | Plan, grouped split, notebook and main results (36 trainings) |
| `theory` | Plan and code for the loss, prevalence and product-unit analysis, and the plan and notebook for the confirmatory runs with new seeds |
| `figures_code` | Figure scripts and the check of the equations against the code |

## Order of events
The main results were known when `theory/PLAN_THEORY.md` was written. The first analyses there are post hoc. Amendment 1 of that file fixes the hypotheses for the confirmatory runs (seeds 3, 4, 5) and was committed to this repository before those runs started.

## Results of the new training runs (seeds 3 to 5)
Files are in `theory/confirm`. `analyze_confirm.py` was committed before any result was seen and was run unchanged. `post_confirm.py` rechecks its numbers with separate code and adds exploratory analyses.

| Hypothesis | Outcome |
|---|---|
| C1 false-alarm rate falls by at least 20 points at the derived threshold 0.921 | Held (81% to 50%) |
| C2 Dice falls by no more than 0.02 | **Not held** (met in 2 of 8 comparisons) |
| C3 fewer than 30% of pixels with an output near 0.5 are lesion | Held (15% to 20%) |
| C4 fewer false alarms with the unweighted loss | Held (35% vs 80%) |
| C5 ResUNet more accurate than the composite network and PU-UNet | Held (both datasets) |
| C6 composite network still has more false alarms than ResUNet at 0.921 | Held (59% vs 50%) |

## Data
No images are included. BUSI: Al-Dhabyani et al. 2020, https://doi.org/10.1016/j.dib.2019.104863. BUS-BRA: https://doi.org/10.5281/zenodo.8231412.

## Running
Open a notebook in Google Colab with a T4 GPU and run all cells. `theory/confirm_colab.ipynb` needs no Google Drive access.

## Acknowledgement
The author thanks Nirmal Gaud for assistance with the Python coding.

Licence: MIT (code). Private notes about an earlier unpublished draft were removed from `stage1_random_split/DESIGN.md`.
