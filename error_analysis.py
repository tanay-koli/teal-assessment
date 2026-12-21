"""Phase 4: final-model grouped OOF evaluation, CIs, errors and slices."""
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from eval_utils import CLASSES, align_columns, grouped_folds, load_data, make_groups
from features import KEYWORDS, build_svc
from train import FINAL_MODEL_NAME, build_final

OUT_DIR = Path(__file__).resolve().parent

STATE_NAMES = [
    'andhra pradesh', 'arunachal pradesh', 'assam', 'bihar', 'chhattisgarh', 'goa',
    'gujarat', 'haryana', 'himachal pradesh', 'jharkhand', 'karnataka', 'kerala',
    'madhya pradesh', 'maharashtra', 'manipur', 'meghalaya', 'mizoram', 'nagaland',
    'odisha', 'punjab', 'rajasthan', 'sikkim', 'tamil nadu', 'telangana', 'tripura',
    'uttar pradesh', 'uttarakhand', 'west bengal', 'delhi', 'jammu', 'kashmir',
    'ladakh', 'puducherry', 'chandigarh',
]
_STATE_RE = {s: re.compile(r'\b' + re.escape(s) + r'\b') for s in STATE_NAMES}


def state_of(text):
    last, pos = 'unstated', -1
    for name, rx in _STATE_RE.items():
        m = list(rx.finditer(text))
        if m and m[-1].start() > pos:
            last, pos = name, m[-1].start()
    return last


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=0):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    rng = np.random.default_rng(seed)
    stats = {}
    per_class = []
    for c in CLASSES:
        tp = (yt == c) & (yp == c)
        fp = (yt != c) & (yp == c)
        fn = (yt == c) & (yp != c)
        per_class.append((tp.astype(np.int32), fp.astype(np.int32), fn.astype(np.int32)))
    samples = {c: {'recall': [], 'precision': [], 'f1': []} for c in CLASSES}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for c, (tp, fp, fn) in zip(CLASSES, per_class):
            tp_ = tp[idx].sum()
            fp_ = fp[idx].sum()
            fn_ = fn[idx].sum()
            rec = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
            pre = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
            f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
            samples[c]['recall'].append(rec)
            samples[c]['precision'].append(pre)
            samples[c]['f1'].append(f1)
    for c in CLASSES:
        stats[c] = {
            metric: [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
            for metric, vals in samples[c].items()
        }
    return stats


def main():
    df = load_data()
    y = df.categories
    groups = make_groups(df)
    folds = grouped_folds(y, groups, 0, 5)
    n = len(df)
    pred = np.empty(n, dtype=object)
    conf = np.zeros(n)
    for fold, (tr, va) in enumerate(folds):
        m = build_final()
        m.fit(df.clean.iloc[tr], y.iloc[tr])
        pred[va] = m.predict(df.clean.iloc[va])
        if hasattr(m, 'decision_function'):
            scores = align_columns(m.classes_, m.decision_function(df.clean.iloc[va]))
        else:
            scores = align_columns(m.classes_, m.predict_proba(df.clean.iloc[va]))
        conf[va] = scores.max(1)
        print(f'fold {fold} done', flush=True)

    acc = float((pred == y.values).mean())
    macro = float(f1_score(y, pred, average='macro'))
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    report = classification_report(y, pred, digits=3)
    print(f'\nFinal model ({FINAL_MODEL_NAME}) grouped OOF seed 0: acc={acc:.4f} macroF1={macro:.4f}\n')
    print(report)
    with open(OUT_DIR / 'final_classification_report.txt', 'w', encoding='utf-8') as f:
        f.write(f'Final model: {FINAL_MODEL_NAME}\n')
        f.write(f'Grouped 5-fold OOF (seed 0): accuracy={acc:.4f} macro_f1={macro:.4f}\n\n')
        f.write(report)

    cm = pd.DataFrame(confusion_matrix(y, pred, labels=CLASSES), index=CLASSES, columns=CLASSES)
    cm.to_csv(OUT_DIR / 'confusion_matrix.csv')
    print('\nConfusion matrix (rows=true, cols=pred):')
    print(cm.to_string())

    ci = bootstrap_ci(y, pred)
    ci_rows = []
    for i, c in enumerate(CLASSES):
        ci_rows.append(dict(
            class_=c, support=int((y == c).sum()),
            precision=round(float(prec[i]), 4), precision_ci=f"{ci[c]['precision'][0]:.3f}-{ci[c]['precision'][1]:.3f}",
            recall=round(float(rec[i]), 4), recall_ci=f"{ci[c]['recall'][0]:.3f}-{ci[c]['recall'][1]:.3f}",
            f1=round(float(f1[i]), 4), f1_ci=f"{ci[c]['f1'][0]:.3f}-{ci[c]['f1'][1]:.3f}",
        ))
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(OUT_DIR / 'bootstrap_ci.csv', index=False)
    print('\nPer-class metrics with 95% bootstrap CI:')
    print(ci_df.to_string(index=False))

    # top-3 confusion pairs, up to 20 sampled errors each
    result = pd.DataFrame({'clean': df.clean, 'true': y.values, 'pred': pred,
                           'confidence': conf, 'property_address': df.property_address})
    errors = result[result.true != result.pred].copy()
    errors.assign(categories=errors.true)[
        ['clean', 'categories', 'pred', 'confidence', 'property_address']
    ].to_csv(OUT_DIR / 'errors.csv', index=False)
    pairs = []
    for t in CLASSES:
        for p in CLASSES:
            if t != p and cm.loc[t, p] > 0:
                pairs.append((int(cm.loc[t, p]), t, p))
    pairs.sort(reverse=True)
    top3 = pairs[:3]
    print('\nTop-3 confusion pairs:', top3)
    sample_frames = []
    for count, t, p in top3:
        sub = result[(result.true == t) & (result.pred == p)]
        take = sub.sample(min(20, len(sub)), random_state=0).copy()
        take['pair'] = f'{t} -> {p}'
        sample_frames.append(take)
    error_samples = pd.concat(sample_frames)
    error_samples[['pair', 'property_address', 'clean', 'true', 'pred', 'confidence']].to_csv(
        OUT_DIR / 'error_samples.csv', index=False)

    # label-noise audit candidates: errors the model is most confident about
    threshold = float(np.quantile(conf, 0.90))
    high_conf = errors[errors.confidence >= threshold].sort_values('confidence', ascending=False)
    high_conf[['property_address', 'clean', 'true', 'pred', 'confidence']].to_csv(
        OUT_DIR / 'high_confidence_errors.csv', index=False)
    noise_summary = {
        'confidence_threshold_top10pct': threshold,
        'total_errors': int(len(errors)),
        'high_confidence_errors': int(len(high_conf)),
        'high_confidence_share_of_errors': round(len(high_conf) / max(len(errors), 1), 4),
        'high_confidence_share_of_all': round(len(high_conf) / n, 4),
    }
    print('\nLabel-noise audit candidates:', noise_summary)

    # slices: length, keyword presence, state
    sliced = result.copy()
    sliced['length_bin'] = pd.cut(sliced.clean.str.len(), bins=[0, 80, 160, 300, 10000],
                                  labels=['<80', '80-159', '160-299', '300+'])
    kw_pat = re.compile(r'\b(?:' + '|'.join(re.escape(k) for k in KEYWORDS) + r')\b')
    sliced['has_type_keyword'] = sliced.clean.str.contains(kw_pat)
    sliced['state'] = sliced.clean.map(state_of)
    rows = []

    def add_slice(dim, label, sub):
        if len(sub) == 0:
            return
        lp = sub.true == 'landparcel'
        lp_n = int(lp.sum())
        lp_recall = float((sub.pred[lp] == 'landparcel').mean()) if lp_n else np.nan
        rows.append(dict(slice_dim=dim, slice=label, n=len(sub), landparcel_n=lp_n,
                         accuracy=round(float((sub.true == sub.pred).mean()), 4),
                         macro_f1=round(float(f1_score(sub.true, sub.pred, average='macro')), 4),
                         landparcel_recall=round(lp_recall, 4) if lp_n else np.nan))

    for label, sub in sliced.groupby('length_bin', observed=False):
        add_slice('length', str(label), sub)
    for label, sub in sliced.groupby('has_type_keyword'):
        add_slice('has_type_keyword', str(label), sub)
    state_stats = sliced.groupby('state').filter(lambda g: len(g) >= 30)
    for label, sub in state_stats.groupby('state'):
        add_slice('state', label, sub)
    slices_df = pd.DataFrame(rows)
    slices_df.to_csv(OUT_DIR / 'slices.csv', index=False)
    print('\nSlices:')
    print(slices_df.to_string(index=False))

    # random hold-out (v1 protocol) vs grouped CV for the v1 model
    tr, te = train_test_split(df, test_size=0.2, stratify=df.categories, random_state=42)
    v1 = build_svc()
    v1.fit(tr.clean, tr.categories)
    v1_pred = v1.predict(te.clean)
    comparison = {
        'v1_random_holdout': {
            'accuracy': round(float((v1_pred == te.categories.values).mean()), 4),
            'macro_f1': round(float(f1_score(te.categories, v1_pred, average='macro')), 4),
        },
        'final_model': FINAL_MODEL_NAME,
        'final_grouped_oof_seed0': {'accuracy': round(acc, 4), 'macro_f1': round(macro, 4)},
        'label_noise_audit': noise_summary,
    }
    cv_path = OUT_DIR / 'cv_results.csv'
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
        for name in ['clean | union + LinearSVC (v1)', FINAL_MODEL_NAME]:
            row = cv[cv.model == name]
            if len(row):
                comparison.setdefault('grouped_cv', {})[name] = {
                    'accuracy_mean': float(row.accuracy_mean.iloc[0]),
                    'accuracy_std': float(row.accuracy_std.iloc[0]),
                    'macro_f1_mean': float(row.macro_f1_mean.iloc[0]),
                    'macro_f1_std': float(row.macro_f1_std.iloc[0]),
                    'landparcel_recall_mean': float(row.landparcel_recall_mean.iloc[0]),
                }
    with open(OUT_DIR / 'split_comparison.json', 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2)
    print('\nSplit comparison:')
    print(json.dumps(comparison, indent=2))
    print('\nwrote errors.csv, final_classification_report.txt, confusion_matrix.csv, bootstrap_ci.csv, '
          'error_samples.csv, high_confidence_errors.csv, slices.csv, split_comparison.json')


if __name__ == '__main__':
    main()
