"""Run all baseline and Phase-2 experiments with group-aware repeated CV.

Writes cv_folds.csv incrementally (one row per model/seed/fold) and finishes
with cv_results.csv (mean/std per model) and oof_seed0.csv (out-of-fold
predictions for seed 0, reused by error_analysis.py).
"""
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier

from eval_utils import (CLASSES, align_columns, grouped_folds, load_data,
                        make_groups, metrics, summarize)
from features import (KeywordFeatures, build_svc_e2, char_tfidf, first_segment,
                      squash_tfidf, word_tfidf)

SEEDS = (0, 1, 2)
N_SPLITS = 5
LGBM_JOBS = 8
ALPHAS = [0.5, 0.7, 1.0, 1.4, 2.0, 3.0]
OUT_DIR = Path(__file__).resolve().parent

E4_NAME = 'E4 union + LR balanced'
E4_THR_NAME = 'E4 union + LR balanced + thresholds'
E6_NAME = 'E6 stack SVC+NB+LGBM -> LR'


def lr(C=10, class_weight=None):
    return OneVsRestClassifier(
        LogisticRegression(C=C, solver='liblinear', max_iter=2000, class_weight=class_weight)
    )


def tune_thresholds(y_true, proba):
    """Coordinate ascent on per-class probability multipliers for macro-F1."""
    w = np.ones(proba.shape[1])
    labels = np.asarray(CLASSES)

    def score(weights):
        return f1_score(y_true, labels[(proba * weights).argmax(1)], average='macro')

    best = score(w)
    for _ in range(2):
        for c in range(len(w)):
            for a in ALPHAS:
                w2 = w.copy()
                w2[c] = a
                s = score(w2)
                if s > best + 1e-9:
                    best, w = s, w2
    return w


def get_oof(pieces, n):
    arr = np.empty(n, dtype=object)
    for idx, pred in pieces:
        arr[idx] = pred
    return arr


def main():
    df = load_data()
    y = df.categories
    n = len(df)
    print(f'rows={n}', flush=True)
    t0 = time.time()
    groups = make_groups(df)
    print(f'groups built in {time.time() - t0:.1f}s: {groups.nunique()} groups', flush=True)

    records = []
    oof_pieces = {}
    proba4_by_seed, folds_by_seed = {}, {}

    def record(name, seed, fold, y_true, y_pred, sec):
        m = metrics(y_true, y_pred)
        records.append(dict(model=name, seed=seed, fold=fold,
                            accuracy=round(m['accuracy'], 5),
                            macro_f1=round(m['macro_f1'], 5),
                            landparcel_recall=round(m['landparcel_recall'], 5),
                            seconds=round(sec, 2)))
        pd.DataFrame(records).to_csv(OUT_DIR / 'cv_folds.csv', index=False)
        print(f'seed{seed} fold{fold} {name:46s} f1={m["macro_f1"]:.4f} '
              f'lpR={m["landparcel_recall"]:.4f} ({sec:.0f}s)', flush=True)

    for seed in SEEDS:
        folds = grouped_folds(y, groups, seed, N_SPLITS)
        meta = {k: np.empty((n, len(CLASSES))) for k in ('svc', 'nb', 'lgbm')}
        proba4 = np.empty((n, len(CLASSES)))
        fold_of = np.empty(n, dtype=int)

        for fold, (tr, va) in enumerate(folds):
            clean_tr, clean_va = df.clean.iloc[tr], df.clean.iloc[va]
            raw_tr, raw_va = df.property_address.iloc[tr], df.property_address.iloc[va]
            ytr, yva = y.iloc[tr].values, y.iloc[va].values
            fold_of[va] = fold

            def save(name, pred, sec, pieces_name=None):
                record(name, seed, fold, yva, pred, sec)
                key = (pieces_name or name, seed)
                oof_pieces.setdefault(key, []).append((va, np.asarray(pred)))

            # --- baseline rows from v1 experiments.py ---
            t = time.time()
            v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            A = v.fit_transform(raw_tr)
            B = v.transform(raw_va)
            save('raw | word tfidf + LR', lr(10).fit(A, ytr).predict(B), time.time() - t)

            t = time.time()
            v = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2)
            A = v.fit_transform(raw_tr)
            B = v.transform(raw_va)
            save('raw | char tfidf + LR', lr(10).fit(A, ytr).predict(B), time.time() - t)

            t = time.time()
            vw = word_tfidf()
            W, Wv = vw.fit_transform(clean_tr), vw.transform(clean_va)
            vc = char_tfidf()
            C, Cv = vc.fit_transform(clean_tr), vc.transform(clean_va)
            vs = squash_tfidf()
            S, Sv = vs.fit_transform(clean_tr), vs.transform(clean_va)
            U = sparse.hstack([W, C, S]).tocsr()
            Uv = sparse.hstack([Wv, Cv, Sv]).tocsr()
            print(f'  seed{seed} fold{fold} vectorised in {time.time() - t:.0f}s '
                  f'({U.shape[1]} features)', flush=True)

            t = time.time()
            save('clean | word tfidf + LR', lr(10).fit(W, ytr).predict(Wv), time.time() - t)

            t = time.time()
            save('clean | char tfidf + LR', lr(10).fit(C, ytr).predict(Cv), time.time() - t)

            t = time.time()
            p = LinearSVC(C=0.5, max_iter=5000).fit(S, ytr).predict(Sv)
            save('clean | squashed char + LinearSVC', p, time.time() - t)

            t = time.time()
            svc = LinearSVC(C=0.5, max_iter=5000).fit(U, ytr)
            save('clean | union + LinearSVC (v1)', svc.predict(Uv), time.time() - t)
            meta['svc'][va] = align_columns(svc.classes_, svc.decision_function(Uv))

            t = time.time()
            save('clean | union + LR', lr(10).fit(U, ytr).predict(Uv), time.time() - t)

            t = time.time()
            save('clean | union + LinearSVC balanced',
                 LinearSVC(C=0.5, class_weight='balanced', max_iter=5000).fit(U, ytr).predict(Uv),
                 time.time() - t)

            t = time.time()
            nb = ComplementNB(alpha=0.3).fit(W, ytr)
            save('clean | word + ComplementNB', nb.predict(Wv), time.time() - t)
            meta['nb'][va] = align_columns(nb.classes_, nb.predict_log_proba(Wv))

            # --- Phase 2 features ---
            kw = KeywordFeatures()
            K = kw.fit_transform(clean_tr)
            Kv = kw.transform(clean_va)

            t = time.time()
            p = LinearSVC(C=0.5, max_iter=5000).fit(
                sparse.hstack([U, K]).tocsr(), ytr).predict(sparse.hstack([Uv, Kv]).tocsr())
            save('E1 union + keywords + LinearSVC', p, time.time() - t)

            t = time.time()
            p = build_svc_e2().fit(clean_tr, ytr).predict(clean_va)
            save('E2 union + head40 + LinearSVC', p, time.time() - t)

            t = time.time()
            fv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2)
            F = fv.fit_transform(first_segment(clean_tr))
            Fv = fv.transform(first_segment(clean_va))
            p = LinearSVC(C=0.5, max_iter=5000).fit(
                sparse.hstack([U, F]).tocsr(), ytr).predict(sparse.hstack([Uv, Fv]).tocsr())
            save('E3 union + first-segment + LinearSVC', p, time.time() - t)

            t = time.time()
            clf4 = lr(10, class_weight='balanced').fit(U, ytr)
            save(E4_NAME, clf4.predict(Uv), time.time() - t)
            proba4[va] = align_columns(clf4.classes_, clf4.predict_proba(Uv))

            t = time.time()
            svd = TruncatedSVD(n_components=96, algorithm='randomized', n_iter=2, random_state=0)
            Z = svd.fit_transform(U)
            Zv = svd.transform(Uv)
            X1 = np.hstack([Z, K.toarray()])
            X2 = np.hstack([Zv, Kv.toarray()])
            gbm = LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=31,
                                 n_jobs=LGBM_JOBS, verbose=-1, class_weight='balanced',
                                 random_state=0).fit(X1, ytr)
            proba_g = align_columns(gbm.classes_, gbm.predict_proba(X2))
            pred_g = np.asarray(CLASSES)[proba_g.argmax(1)]
            save('E5 SVD96 + keywords + LightGBM', pred_g, time.time() - t)
            meta['lgbm'][va] = proba_g

        proba4_by_seed[seed] = proba4
        folds_by_seed[seed] = fold_of

        # E4 threshold tuning: pick multipliers on the other 4 folds, apply to held-out fold
        for fold in range(N_SPLITS):
            te_mask = fold_of == fold
            idx_te = np.where(te_mask)[0]
            w = tune_thresholds(y.values[~te_mask], proba4[~te_mask])
            pred = np.asarray(CLASSES)[(proba4[te_mask] * w).argmax(1)]
            record(E4_THR_NAME, seed, fold, y.values[idx_te], pred, 0.0)
            oof_pieces.setdefault((E4_THR_NAME, seed), []).append((idx_te, np.asarray(pred)))

        # E6: LR meta-learner on seed's OOF base scores (same grouped folds)
        Fmeta = np.hstack([meta['svc'], meta['nb'], meta['lgbm']])
        for fold, (tr, va) in enumerate(folds):
            t = time.time()
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(Fmeta[tr], y.iloc[tr].values)
            pred = clf.predict(Fmeta[va])
            sec = time.time() - t
            record(E6_NAME, seed, fold, y.values[va], pred, sec)
            oof_pieces.setdefault((E6_NAME, seed), []).append((va, np.asarray(pred)))

    folds_df = pd.DataFrame(records)
    summary = summarize(folds_df)
    summary.to_csv(OUT_DIR / 'cv_results.csv', index=False)
    print('\n=== cv_results.csv ===')
    print(summary.to_string(index=False), flush=True)

    oof = {}
    for name in sorted({k[0] for k in oof_pieces}):
        oof[name] = get_oof(oof_pieces[(name, 0)], n)
    pd.DataFrame(oof).to_csv(OUT_DIR / 'oof_seed0.csv', index=False)
    print('\nwrote cv_folds.csv, cv_results.csv, oof_seed0.csv')


if __name__ == '__main__':
    main()
