# Property Address Classifier: Implementation Plan v2

> Historical planning document. Current setup and results are in `README.md` and `REPORT.md`.

Status: v1 complete (88.0% accuracy, 0.862 macro-F1 on a 20% stratified hold-out). This plan covers what to fix before submission and what to try to improve the score.

## 1. Is v1 enough?

v1 is a sound, submittable baseline: it inspects and cleans the Unicode noise, compares several models, justifies the choice and includes an error analysis. The gaps below are about evidence and packaging, not modelling.

| Gap | Why it matters | Fix |
| --- | --- | --- |
| No single readable deliverable (scripts only) | Graders look for clear methodology and reproducibility | Phase 0: notebook plus README |
| `experiments.py` crashes on the LR-on-union row and never writes `cv_results.csv` | The experiment table is not fully reproducible | Phase 0: single experiment runner that saves results |
| Near-duplicate addresses were not checked | Templated rows (e.g. “Flat-702,Floor-7 ...”) in both train and validation folds can inflate CV and hold-out scores | Phase 1: group-aware split |
| Homoglyph map is hand-written | Unseen characters in new data would pass through silently | Phase 0: unknown-character report and tests |
| One random hold-out split | A single split gives no confidence interval | Phase 1: repeated CV with std |
| landparcel recall is 0.69 | Weakest class and the main score lever | Phase 2 and 3 |

## 2. Goals and non-goals

**Goals**

- Make the submission reproducible and clearly argued.
- Get an honest, leakage-free estimate of performance.
- Improve macro-F1, especially landparcel recall, if the experiments support it.

**Non-goals**

- Prompt-only classification (discouraged by the brief).
- Large models that cannot be reproduced on a laptop within a reasonable time.

## 3. Phases

### Phase 0: Packaging and robustness (about half a day)

1. Single notebook `solution.ipynb` with sections: data inspection, Unicode audit, preprocessing, experiments, final model, error analysis.
2. `README.md` with setup, `python run_experiments.py`, `python predict.py`, and expected outputs.
3. `run_experiments.py`: runs every candidate, uses less parallelism for memory-heavy models, writes `cv_results.csv`.
4. Preprocessing hardening:
   - Build the homoglyph map from `unicodedata` names (CYRILLIC/GREEK letters whose name matches a Latin letter) plus a manual override table, instead of a hand list.
   - Log any remaining non-ASCII character after cleaning (`assert` in tests).
   - Unit tests in `tests/test_preprocess.py`: zero-width removal, fullwidth digits, each homoglyph, idempotence (`clean(clean(x)) == clean(x)`).
5. Pin versions in `requirements.txt`; set all random seeds.

**Done when:** a fresh clone reproduces every number in the report with one command.

### Phase 1: Trustworthy evaluation (about half a day)

1. Find near-duplicates: squash and mask digits in each cleaned address, then group by the masked string (and by high TF-IDF cosine similarity, e.g. above 0.9).
2. Re-run the v1 model with `StratifiedGroupKFold` using those groups. Compare against the random-split score.
3. Report mean and standard deviation over repeated folds, and a per-class confidence interval (bootstrap) for the final model.

**Done when:** the report states the group-aware score as the headline number. If it drops materially, say so and explain; that is a stronger submission than an inflated score.

### Phase 2: Feature and model experiments (about 1 day)

Each experiment is judged on group-aware CV macro-F1 and landparcel recall. Gains below are hypotheses, not promises.

| ID | Experiment | Rationale |
| --- | --- | --- |
| E1 | Handcrafted keyword flags (flat/floor/tower, shop/office/showroom, survey/khasra/gat/mouza, plot, house/bungalow/row house, unit), counts, address length, digit ratio | Gives the model explicit structure cues; helps with ambiguous words like “unit” |
| E2 | First-N-characters features (the head of an address usually carries the property type) | Long concatenated addresses dilute the signal |
| E3 | Segment addresses on commas and “floor-N” patterns; classify the first segment separately and feed as extra features | Addresses with repeated sub-addresses |
| E4 | Calibrated LinearSVC / LR with class-specific decision thresholds tuned on CV | Targets the landparcel recall gap directly |
| E5 | Gradient boosting (LightGBM) on SVD-reduced TF-IDF plus E1 features | Captures interactions linear models miss |
| E6 | Stacking: LinearSVC and ComplementNB and LightGBM into an LR meta-learner | Usually a small, steady gain |

### Phase 3: Transformer fine-tune (optional, about 1 to 2 days)

- Candidates: `google/muril-base-cased` or `ai4bharat/IndicBERT`; fall back to `xlm-roberta-base`.
- Input: the cleaned text, max length 128 tokens (first 128 covers the type cues in most rows; check this against the length distribution).
- Train 3 to 4 epochs with class-weighted loss, same group-aware folds (or one fixed split to save time).
- Compare with the best classical model, then try averaging the probabilities of the two.
- Needs a GPU; if unavailable, report it as future work rather than shipping an unreproducible result.

### Phase 4: Error analysis v2 (about half a day)

1. Re-run the confusion matrix and sample 20 errors per top-3 confusion pair with the final model.
2. Label-noise audit: for errors where the model is highly confident, manually check whether the label looks wrong; report an estimated noise rate.
3. Segment results by address length, by presence of a type keyword, and by state.
4. Summarise which failures were fixed by Phase 2/3 and which remain.

## 4. Model selection rule

Pick the simplest model whose group-aware CV macro-F1 is within one standard deviation of the best. Choose a transformer or stack only if it clears that bar by a clear margin; otherwise keep LinearSVC and explain why added complexity was not worth it.

## 5. Deliverables

- `solution.ipynb` and `README.md`
- `preprocess.py`, `features.py`, `train.py`, `predict.py`, `run_experiments.py`
- `tests/test_preprocess.py`
- `cv_results.csv`, `errors.csv`, `model.joblib`
- Short written report: methodology, experiment table, final choice, error analysis, limitations

## 6. Risks

| Risk | Mitigation |
| --- | --- |
| Group-aware score is noticeably lower than v1 | Report it honestly; the comparison itself is a finding |
| Memory blow-ups on the large TF-IDF union | Cap `max_features`, lower `n_jobs`, use sparse-friendly models |
| Transformer overfits or is too slow | Keep it optional; time-box to one run |
| Label noise caps achievable accuracy | Quantify it in Phase 4 and state the ceiling |

## 7. Suggested order if time is short

Phase 0, then Phase 1, then E1 and E4 from Phase 2, then Phase 4. Skip Phase 3 unless a GPU is available. That path closes every reproducibility and validity gap and targets the weakest class.
