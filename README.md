# Early prediction of severe toxicity after day 28 (CALGB 40603)

Code for *Early Prediction of Severe Hematologic Versus Any-Type Toxicity After Day 28 of Neoadjuvant Chemotherapy: A Landmark Analysis of CALGB 40603 Trial Data*.

| File | Content |
|---|---|
| `RAQEEB_Toxicity_Landmark.ipynb` | Every result in the paper, in the order of the paper, from one run with fixed seeds. Saved with outputs. |
| `make_figures.py` | Draws Fig. 1 and Fig. 2 of the paper from the notebook's saved results. |
| `results/` | Outputs of the notebook. `paper_numbers.csv` lists every number quoted in the paper next to its section. |
| `supplementary/` | TRIPOD+AI checklist (Table S1) and predictor definitions with missingness and means by outcome (Table S2). |

## Notebook sections

| Section | Paper |
|---|---|
| 1–4 | Methods: data, features, day-28 cohort, nested cross-validation |
| 5–6 | RQ1: primary model and comparison of learners (Table I, Fig. 1) |
| 7 | RQ2: comparison with what the clinician already knows (Table II) |
| 8 | Calibration, risk groups and decision curves (Fig. 2) |
| 9 | Final model |
| 10 | Sensitivity analyses and sample size |
| 11 | RQ3: specific outcomes versus any grade ≥3 AE (Table III) |
| 12 | Subgroups and permutation importance |
| 13 | Every number used in the paper |

## Data

Not included. Available to registered researchers from [Project Data Sphere](https://www.projectdatasphere.org):

```
data/treated2.csv, data/aeclean.csv      CALGB 40603 (Alliance)
```

## Run

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute RAQEEB_Toxicity_Landmark.ipynb
python make_figures.py
```

The notebook takes about one hour on 2 CPU cores. Seeds are fixed for data splitting, randomised learners and solvers, so a re-run gives the same numbers. Setting `RAQEEB_FAST=1` runs a quick check with fewer folds and seeds.
