# Property Address Classifier

Classifies noisy Indian property addresses into five categories: `commercial unit`,
`flat`, `houseorplot`, `landparcel`, `others`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Python 3.13 (developed on 3.13.16). Versions are pinned in `requirements.txt`.

## Commands

```powershell
# 1. unit tests for preprocessing (fast)
.\.venv\Scripts\python.exe -m pytest -q

# 2. all baseline + Phase-2 experiments with group-aware repeated CV (~25 min, CPU only)
.\.venv\Scripts\python.exe run_experiments.py

# 3. fit the selected final model on all data -> model.joblib
.\.venv\Scripts\python.exe train.py

# 4. predict on a CSV with a property_address column
.\.venv\Scripts\python.exe predict.py input.csv output.csv

# 5. Phase-4 evaluation on the final model (grouped OOF, CIs, errors, slices)
.\.venv\Scripts\python.exe error_analysis.py
```

`predict.py` prints warnings to stderr for empty addresses (left unlabelled) and unknown non-ASCII characters (dropped).
`run_experiments.py` is restart-from-scratch safe: it rewrites `cv_folds.csv`,
`cv_results.csv` and `oof_seed0.csv`.

## Files

| File | Purpose |
| --- | --- |
| `preprocess.py` | Unicode cleaning (`clean_address`, `squash`) and unhandled-character audit |
| `features.py` | Feature builders (word/char/squashed TF-IDF, E1 keywords, E2 head, E3 first segment) and model builders |
| `eval_utils.py` | Data loading, near-duplicate grouping, grouped folds, metrics |
| `run_experiments.py` | Runs baselines and E1-E6 with `StratifiedGroupKFold`, 3 seeds x 5 folds; writes CV results |
| `train.py` | Fits the selected final model on all rows, saves `model.joblib` |
| `predict.py` | CLI prediction |
| `error_analysis.py` | Final-model grouped OOF report: bootstrap CIs, confusion matrix, error samples, label-noise candidates, slices, random-vs-group comparison |
| `tests/test_preprocess.py`, `tests/test_predict.py` | Preprocessing tests incl. real-data unhandled non-ASCII check; predict CLI round-trip test |
| `solution.ipynb` | Pre-rendered narrative walkthrough calling the modules and reading generated outputs (reading it does not need Jupyter) |
| `REPORT.md` | Short written report: methodology, experiment table, final choice, error analysis, limitations |
| `data/train.csv` | Training data (10,032 rows) |
| `docs/implementation_plan.md` | Historical planning notes; superseded by README and REPORT |
| `cv_results.csv`, `cv_folds.csv` | Experiment summary (mean/std) and fold-level rows |
| `errors.csv`, `error_samples.csv`, `high_confidence_errors.csv`, `slices.csv`, `bootstrap_ci.csv`, `confusion_matrix.csv`, `final_classification_report.txt`, `split_comparison.json` | Error-analysis outputs (grouped OOF, final model) |

The old v1 scripts (`final.py`, `experiments.py`) and their hard-coded `/mnt/user-data/...` path
were replaced by the files above.

## Submission contents

- **Inference:** `predict.py`, `preprocess.py`, `model.joblib`.
- **Reproduce:** `data/train.csv`, `requirements.txt`, the Python modules above, and `tests/`.
- **Evidence:** `REPORT.md`, `solution.ipynb`, and the generated CV/error-analysis files above.

## Data

`data/train.csv`: 10,032 rows, no missing or raw-duplicate
addresses. Class counts: flat 3,464; houseorplot 3,047; others 1,297;
commercial unit 1,156; landparcel 1,068. Address lengths: median 132, p95 316,
max 1,035 chars.

## Evaluation protocol

- **Near-duplicate groups**: addresses are grouped by union-find over (a) digit-masked
  squashed cleaned text and (b) char TF-IDF cosine similarity >= 0.9. This gives 7,304
  groups; 202 masked-template groups (480 rows) contain conflicting labels.
- **Splits**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` for
  seeds 0, 1, 2 (15 folds). Reported metrics are mean and standard deviation across folds.
- **Model selection rule**: pick the simplest model whose group-aware CV macro-F1 is
  within one standard deviation of the best; added complexity must clear that bar by a
  clear margin.

## Results

Selected model: **E2 — union TF-IDF (word + char_wb + squashed char) plus char TF-IDF of
the first 40 cleaned characters, `LinearSVC(C=0.5)`**.

| Metric | v1 random 20% hold-out | v1, grouped CV | Final E2, grouped CV |
| --- | --- | --- | --- |
| Accuracy | 0.8814 | 0.8205 ± 0.0137 | **0.8375 ± 0.0116** |
| Macro-F1 | 0.8636 | 0.7787 ± 0.0178 | **0.8015 ± 0.0147** |
| Landparcel recall | — | 0.6926 ± 0.0247 | **0.7200 ± 0.0223** |

The 0.864 → 0.779 gap is near-duplicate leakage in the original random split. E6 (stack
SVC + NB + LightGBM → LR) scored 0.8087 ± 0.0179, only +0.0072 over E2, so the simpler
E2 was chosen. Full table, error analysis and limitations: `REPORT.md`.
