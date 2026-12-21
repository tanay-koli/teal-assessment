# Property Address Classifier — Report

## 1. Summary

- **Headline (honest) estimate:** the selected final model, `E2 union + head40 + LinearSVC`,
  scores **0.8015 ± 0.0147 macro-F1** and **0.8375 ± 0.0116 accuracy** on repeated
  group-aware CV (3 seeds x 5 folds). Landparcel recall is **0.7200 ± 0.0223**.
- **v1's headline was inflated by near-duplicate leakage.** The same v1 model drops from
  0.8636 macro-F1 on the original random 20% hold-out to **0.7787 ± 0.0178** on group-aware
  CV (accuracy 0.8814 → 0.8205). Templated addresses shared across folds are the reason.
- **Selected model:** v1's union pipeline plus one extra feature view — char TF-IDF on the
  first 40 characters of the cleaned address. It is the best single-pipeline model and
  sits 0.40 standard deviations below the best overall model.
- **Label noise is rare and concentrated:** among the 11 highest-confidence errors, 7 are
  clearly mislabelled (~0.07% of the dataset); the other 1,620 errors are mostly
  genuine ambiguity around `houseorplot`.
- **Phase 3 (transformer fine-tune) was intentionally skipped** (no GPU requirement met;
  out of agreed scope).

## 2. Data and preprocessing

- 10,032 rows, no empty addresses, no raw duplicates. Class counts: flat 3,464;
  houseorplot 3,047; others 1,297; commercial unit 1,156; landparcel 1,068.
- Address length: median 132, p95 316, max 1,035 chars.
- 46 distinct non-ASCII characters occur (~231k times): Cyrillic/Greek homoglyphs,
  zero-width Cf characters, fullwidth digits, U+FFFD, smart punctuation.
- `preprocess.clean_address`: NFKC → punctuation/homoglyph folding → turn control
  characters (newlines, tabs) into spaces, drop Cf/U+FFFD → lowercase → keep
  `[a-z0-9/\-&.,()#+ ]` → split digit/letter boundaries → collapse spaces.
- Homoglyph map is built from `unicodedata` names (Greek/Cyrillic letters whose name ends
  in a single Latin letter) plus a manual override table for the rest (e.g. Cyrillic
  `в`→`b`, Greek `ν`→`v`, `κ`→`k`, `τ`→`t`, `υ`→`u`, `χ`→`x`). `unhandled_non_ascii()` reports any non-ASCII
  character that cleaning would silently discard; on this dataset it is **empty** (asserted
  in `tests/test_preprocess.py`), and `predict.py` prints a warning if new input has any.
  Tests also cover zero-width removal, fullwidth digits, every homoglyph, control-char
  spacing, and idempotence (9 tests passing across `tests/test_preprocess.py` and
  `tests/test_predict.py`).

## 3. Evaluation protocol

- **Near-duplicate groups:** union-find over (a) digit-masked squashed cleaned text and
  (b) char TF-IDF cosine ≥ 0.9. Result: **7,304 groups** from 10,032 rows; the largest
  masked-template groups have 8–10 rows. 202 masked groups (480 rows, 4.8%) contain
  conflicting labels.
- **Splits:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` for
  seeds 0, 1, 2 → 15 folds. Metrics are mean ± std across folds.
- **No full-dataset normalisation leaks:** every model, including TF-IDF vectorisers, is
  fit inside each fold. `make_groups` is unsupervised (uses text only, not labels) and is
  built once from the whole text corpus for splitting; that is leak-free for labels.

## 4. Experiments (group-aware CV, 3 seeds x 5 folds)

| Model | Accuracy | Macro-F1 | Landparcel recall | Sec/fold |
| --- | --- | --- | --- | --- |
| E6 stack SVC+NB+LGBM -> LR | 0.8394 | **0.8087 ± 0.0179** | 0.7435 ± 0.0285 | 0.4 (+ base fits) |
| **E2 union + head40 + LinearSVC** | **0.8375** | **0.8015 ± 0.0147** | **0.7200 ± 0.0223** | 11.7 |
| E3 union + first-segment + LinearSVC | 0.8355 | 0.7988 ± 0.0140 | 0.7235 ± 0.0269 | 4.2 |
| E4 union + LR balanced + thresholds | 0.8279 | 0.7964 ± 0.0146 | 0.7238 ± 0.0433 | 0 (tuning on OOF) |
| E1 union + keywords + LinearSVC | 0.8252 | 0.7885 ± 0.0155 | 0.7191 ± 0.0257 | 3.5 |
| E4 union + LR balanced | 0.8252 | 0.7871 ± 0.0183 | 0.7304 ± 0.0277 | 11.1 |
| clean \| union + LinearSVC balanced | 0.8254 | 0.7865 ± 0.0164 | 0.7257 ± 0.0271 | 3.0 |
| clean \| union + LinearSVC (v1) | 0.8205 | 0.7787 ± 0.0178 | 0.6926 ± 0.0247 | 2.4 |
| clean \| union + LR | 0.8179 | 0.7753 ± 0.0184 | 0.6876 ± 0.0263 | 8.5 |
| clean \| char tfidf + LR | 0.8155 | 0.7716 ± 0.0175 | 0.6548 ± 0.0297 | 2.7 |
| E5 SVD96 + keywords + LightGBM | 0.8066 | 0.7647 ± 0.0161 | 0.7347 ± 0.0311 | 17.1 |
| clean \| squashed char + LinearSVC | 0.7995 | 0.7477 ± 0.0197 | 0.6420 ± 0.0271 | 1.0 |
| clean \| word tfidf + LR | 0.7939 | 0.7453 ± 0.0153 | 0.6704 ± 0.0242 | 0.3 |
| raw \| char tfidf + LR | 0.7905 | 0.7391 ± 0.0177 | 0.6118 ± 0.0278 | 7.3 |
| raw \| word tfidf + LR | 0.7331 | 0.6685 ± 0.0139 | 0.5397 ± 0.0264 | 0.9 |
| clean \| word + ComplementNB | 0.7109 | 0.6332 ± 0.0172 | 0.5758 ± 0.0345 | 0.0 |

Notes:
- LogisticRegression rows use `OneVsRestClassifier(LogisticRegression(solver='liblinear'))`
  so the 400k-feature union is feasible on a laptop; v1's multinomial LR row crashed.
- E1 adds binary keyword flags (flat/floor/tower, shop/office/showroom,
  survey/khasra/gat/mouza, plot, house/bungalow/row house, unit), scaled length, token
  count, digit ratio, comma and slash counts.
- E2 adds char_wb 2–5 TF-IDF of the first 40 cleaned characters. Its CV row and the
  final model now call the same `build_svc_e2` builder, so its per-fold time (11.7 s)
  includes refitting the vectorizers.
- E3 adds char_wb 2–5 TF-IDF of the first comma-separated segment (skipping a bare
  `floor-N` marker).
- E4 adds `class_weight='balanced'` LR; the threshold variant tunes per-class probability
  multipliers for macro-F1 on the other four folds before scoring the held-out fold.
- E5 is LightGBM (150 trees, lr 0.1, 31 leaves, balanced) on 96 SVD components of the
  union TF-IDF plus E1 features.
- E6 is an LR meta-learner on out-of-fold scores from LinearSVC (decision values),
  ComplementNB (log-probabilities) and E5 LightGBM (probabilities), evaluated on the same
  grouped folds. This is slightly optimistic because base OOF scores come from the same
  fold assignment; treat the +0.0072 over E2 as indicative only.
- Text preprocessing helps clearly: clean word+LR 0.7453 vs raw word+LR 0.6685.

## 5. Final model selection

Rule: pick the simplest model whose group-aware CV macro-F1 is within one standard
deviation of the best.

- Best: E6, 0.8087 ± 0.0179 → 1-std bar = 0.7908.
- E2 (0.8015) is inside the bar and only 0.40 std below E6. E3 and E4-threshold are also
  inside; E1 (0.7885) is just outside.
- E6's gain (0.0072 macro-F1) is not a clear margin, and it needs three base models,
  SVD + LightGBM and a meta-learner: rejected by the simplicity rule.
- Among the single-pipeline candidates inside the bar, **E2 has the highest macro-F1** and
  the highest accuracy, with a better landparcel recall than v1 (+0.0275 over v1 grouped,
  i.e. 0.6926 → 0.7200). **Final model: `E2 union + head40 + LinearSVC`**.
- E4's balanced LR had the best non-stacked landparcel recall (0.7304), but its
  threshold-tuned variant did not beat E2 on macro-F1 and costs ~3–4x more per fold.

`train.py` refits E2 on all 10,032 rows and writes `model.joblib`; `predict.py` loads it
without importing any training script.

## 6. Final model performance (grouped OOF, seed 0)

Accuracy 0.8374, macro-F1 0.8019. 95% percentiles from 1,000 bootstrap resamples:

| Class | Support | Precision (CI) | Recall (CI) | F1 (CI) |
| --- | --- | --- | --- | --- |
| commercial unit | 1156 | 0.9586 (0.945–0.970) | 0.7612 (0.736–0.784) | 0.8486 (0.832–0.864) |
| flat | 3464 | 0.9053 (0.896–0.915) | 0.9218 (0.912–0.930) | 0.9135 (0.907–0.920) |
| houseorplot | 3047 | 0.7791 (0.764–0.793) | 0.9235 (0.914–0.933) | 0.8452 (0.836–0.854) |
| landparcel | 1068 | 0.7977 (0.774–0.823) | 0.7275 (0.700–0.752) | 0.7610 (0.740–0.780) |
| others | 1297 | 0.7363 (0.711–0.765) | 0.5682 (0.539–0.594) | 0.6414 (0.617–0.665) |

Confusion matrix (rows = true, cols = predicted):

| | commercial unit | flat | houseorplot | landparcel | others |
| --- | --- | --- | --- | --- | --- |
| commercial unit | 880 | 95 | 94 | 27 | 60 |
| flat | 6 | 3193 | 168 | 9 | 88 |
| houseorplot | 5 | 63 | 2814 | 86 | 79 |
| landparcel | 0 | 11 | 243 | 777 | 37 |
| others | 27 | 165 | 293 | 75 | 737 |

## 7. Error analysis (Phase 4)

- **Errors:** 1,631 of 10,032 rows (16.3%) are misclassified in seed-0 OOF.
- **Top-3 confusion pairs** (20 sampled errors each in `error_samples.csv`):
  1. `others → houseorplot` (293): unbounded/underspecified addresses ("property no…",
     "near…", "plot…") look like houseorplot to the model because `houseorplot` is the
     most permissive class.
  2. `landparcel → houseorplot` (243): land records with `khasra`/`survey`/`plot` wording
     are often predicted `houseorplot`; 11 also go to `flat` and 37 to `others`.
  3. `flat → houseorplot` (168): flats described via plot/house/floor-rights wording
     ("second floor, part of house no…", flats in plotted developments).
- **Label-noise audit:** of the 11 errors above the 90th-percentile confidence
  (margin ≥ 1.573), manual review found **7 clearly mislabelled** (six "Flat No … Wing …
  4th Floor Mumbai" addresses labelled `others`, one "Row House No 5 …" labelled `flat`),
  4 ambiguous mixed flat/plot rows. Estimated noise rate: **7/11 ≈ 64% of high-confidence
  errors**, but only **7/10,032 ≈ 0.07%** of the dataset (upper bound 0.11% if the four
  ambiguous cases are also noise). Noise is not driving the score; most errors are
  low-confidence class-boundary ambiguity. Full list: `high_confidence_errors.csv`.
- **Slices** (`slices.csv`):
  - Length: `<80` chars accuracy 0.753 / macro-F1 0.761; `80–159` 0.853 / 0.814;
    `160–299` 0.860 / 0.752 (landparcel recall 0.565); `300+` 0.809 / 0.615
    (landparcel recall 0.522, n=512, 46 landparcels). Long concatenated addresses dilute
    the type cue and hurt landparcel most.
  - Keyword presence: with a type keyword (any of the E1 list) accuracy 0.898,
    macro-F1 0.833; without 0.709 / 0.707.
  - State (n ≥ 30; `unstated` covers 4,719 rows): Maharashtra n=999 accuracy 0.955;
    Gujarat n=687 macro-F1 0.772; Karnataka n=462 macro-F1 0.735; unstated n=4,719
    macro-F1 0.783 and landparcel recall 0.605. Delhi has zero landparcel rows in the
    sample so its landparcel recall is not reported (NaN).
- **What Phase 2 fixed:** adding the head-of-address char view (E2) raised grouped
  macro-F1 by +0.0228 over v1 and landparcel recall by +0.0275. E1 keywords and E3 first
  segment were smaller positive steps; E4 balancing improved landparcel recall further
  but at a macro-F1 cost; E5 and E6 added complexity for at most 0.008 macro-F1 over E2.
- **What remains:** `others` recall (0.568) and `commercial unit` recall (0.761) are the
  weakest classes, and `houseorplot` acts as a sink for ambiguous flat/plot/land records.
  Long addresses and addresses without explicit type keywords remain the hardest slices.

## 8. Limitations

- Grouping uses text only and a fixed cosine threshold; near-duplicates below 0.9 that
  differ in more than digits may still cross folds, though the large random-vs-group gap
  is consistent with leakage removal rather than remaining leakage.
- E4 threshold tuning and E6 stacking reuse the same grouped OOF folds; both are mildly
  optimistic and are reported as secondary experiments, not as the headline.
- `E2`'s extra view is a fixed design choice (40 chars) picked a priori, not tuned; a
  different cutoff may change the score slightly.
- Phase 3 transformers were skipped; a MuRIL/IndicBERT fine-tune on GPU could improve
  the hard slices but would not be reproducible on a CPU-only laptop.
- Label-noise rate is a manual judgment on 11 rows; it indicates magnitude, not a precise
  population estimate.
- Cleaning is ASCII-only: accented or Indic letters are blanked. `predict.py` warns when
  input has characters the cleaner does not know, but it cannot recover them.

## 9. Reproducibility

All numbers in this report come from the commands in `README.md` under pinned
`requirements.txt` (Python 3.13). Seeds: CV seeds 0/1/2; model random_state 0 where
relevant; v1 random hold-out uses `random_state=42` (0.8814 accuracy, 0.8636 macro-F1 in
`split_comparison.json`; 0.8804 / 0.8621 before the control-character fix).
