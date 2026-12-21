"""Shared data loading, near-duplicate grouping and metric helpers."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors

from preprocess import clean_address, squash

DATA_FILE = Path(__file__).parent / 'data' / 'train.csv'
CLASSES = ['commercial unit', 'flat', 'houseorplot', 'landparcel', 'others']


def load_data():
    df = pd.read_csv(DATA_FILE)
    df['clean'] = df.property_address.map(clean_address)
    return df


def make_groups(df, cosine_threshold=0.9):
    """Union-find over (a) digit-masked squashed text and (b) TF-IDF cosine >= threshold."""
    n = len(df)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    masked = df.clean.map(lambda s: re.sub(r'\d+', '#', squash(s)))
    for idx in masked.groupby(masked).groups.values():
        idx = list(idx)
        for j in idx[1:]:
            union(idx[0], j)

    X = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                        sublinear_tf=True).fit_transform(df.clean)
    nn = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=6).fit(X)
    dist, idx = nn.kneighbors(X)
    for i in range(n):
        for d, j in zip(dist[i], idx[i]):
            if j != i and 1 - d >= cosine_threshold:
                union(i, int(j))
    return pd.Series([find(i) for i in range(n)], index=df.index, name='group')


def grouped_folds(y, groups, seed, n_splits=5):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def metrics(y_true, y_pred):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, average='macro'),
        'landparcel_recall': recall_score(y_true, y_pred, labels=['landparcel'], average=None)[0],
    }


def align_columns(model_classes, values):
    """Reorder model output columns (classes_ / decision_function) to CLASSES order."""
    positions = [list(model_classes).index(c) for c in CLASSES]
    return values[:, positions]


def summarize(folds_df):
    agg = folds_df.groupby('model').agg(
        accuracy_mean=('accuracy', 'mean'),
        accuracy_std=('accuracy', 'std'),
        macro_f1_mean=('macro_f1', 'mean'),
        macro_f1_std=('macro_f1', 'std'),
        landparcel_recall_mean=('landparcel_recall', 'mean'),
        landparcel_recall_std=('landparcel_recall', 'std'),
        seconds_mean=('seconds', 'mean'),
    ).reset_index()
    return agg.sort_values('macro_f1_mean', ascending=False)
