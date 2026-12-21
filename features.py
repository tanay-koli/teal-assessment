"""Feature builders shared by training, experiments and prediction."""
import re
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from preprocess import head40, sq

KEYWORDS = [
    'flat', 'floor', 'tower', 'shop', 'office', 'showroom', 'survey', 'khasra',
    'gat', 'mouza', 'plot', 'house', 'bungalow', 'row house', 'unit',
]
_KW_RE = [re.compile(r'\b' + re.escape(k) + r'\b') for k in KEYWORDS]


def first_segment(X):
    """First comma-separated part, skipping a bare floor marker."""
    out = []
    for s in X:
        parts = [p.strip() for p in re.split(r',', str(s)) if p.strip()]
        if not parts:
            out.append(str(s))
        elif len(parts) > 1 and re.fullmatch(r'(?:floor|flr)[\s\-]*\d+[a-z]?', parts[0]):
            out.append(parts[1])
        else:
            out.append(parts[0])
    return out


class KeywordFeatures(BaseEstimator, TransformerMixin):
    """E1: binary keyword flags, scaled length/counts and digit ratio."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for x in X:
            x = str(x)
            flags = [float(bool(rx.search(x))) for rx in _KW_RE]
            n = max(len(x), 1)
            toks = x.split()
            rows.append(flags + [
                min(len(x), 500) / 500.0,
                min(len(toks), 100) / 100.0,
                sum(c.isdigit() for c in x) / n,
                min(x.count(','), 20) / 20.0,
                min(x.count('/'), 20) / 20.0,
            ])
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float64))


def word_tfidf(max_features=None):
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                           max_features=max_features)


def char_tfidf(max_features=None):
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True,
                           min_df=2, max_features=max_features)


def squash_tfidf(max_features=300000):
    return make_pipeline(
        FunctionTransformer(sq),
        TfidfVectorizer(analyzer='char', ngram_range=(3, 6), sublinear_tf=True,
                        min_df=2, max_features=max_features),
    )


def base_features():
    return make_union(word_tfidf(), char_tfidf(), squash_tfidf())


def head_features():
    return make_pipeline(
        FunctionTransformer(head40),
        TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2),
    )


def build_svc(C=0.5, class_weight=None):
    return make_pipeline(base_features(),
                         LinearSVC(C=C, class_weight=class_weight, max_iter=5000))


def build_svc_e2(C=0.5):
    return make_pipeline(
        make_union(base_features(), head_features()),
        LinearSVC(C=C, max_iter=5000),
    )
