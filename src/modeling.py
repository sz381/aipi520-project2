"""Modelling utilities: feature groups, temporal split, drug clusters, model factory, tuning,
bootstrap CI."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import RANDOM_STATE

GROUPS = ["design", "sponsor", "geo", "disease", "drug", "elig", "time"]
TRAIN_END, VAL_END = 2012, 2014     # train <= 2012, validate 2013-14, test 2015-17

GRIDS = {
    "logreg": {"C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
    "rf": {"min_samples_leaf": [5, 10, 20, 40], "max_features": ["sqrt", 0.3]},
    "hgb": {"learning_rate": [0.03, 0.1], "max_iter": [150, 400], "max_leaf_nodes": [7, 15, 31],
            "min_samples_leaf": [20, 40, 100], "l2_regularization": [0.0, 1.0]},
}
TEXT_C = [0.03, 0.1, 0.3, 1.0]


def feature_cols(df, groups=GROUPS):
    cols = [c for c in df.columns if "__" in c and c.split("__")[0] in groups]
    return [c for c in cols if df[c].nunique(dropna=True) > 1]


def split(df):
    y = df["start_date"].dt.year
    return df[y <= TRAIN_END], df[(y > TRAIN_END) & (y <= VAL_END)], df[y > VAL_END]


def make_model(kind, params):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(max_iter=3000, **params))
    if kind == "rf":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestClassifier(n_estimators=500, n_jobs=-1,
                                                    random_state=RANDOM_STATE, **params))
    if kind == "hgb":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    raise ValueError(kind)


def tune(kind, tr, va, cols):
    """Best params by validation ROC-AUC (models fit on train only)."""
    best = (-1.0, None)
    for p in ParameterGrid(GRIDS[kind]):
        m = make_model(kind, p).fit(tr[cols], tr.y)
        auc = roc_auc_score(va.y, m.predict_proba(va[cols])[:, 1])
        if auc > best[0]:
            best = (auc, p)
    return best


class TextModel:
    """TF-IDF (1-2 grams) + logistic regression on title, summary and primary outcomes."""

    def __init__(self, C):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50000,
                                   sublinear_tf=True, stop_words="english")
        self.lr = LogisticRegression(C=C, max_iter=3000)

    def fit(self, df):
        self.lr.fit(self.vec.fit_transform(df.text), df.y)
        return self

    def predict(self, df):
        return self.lr.predict_proba(self.vec.transform(df.text))[:, 1]


def drug_clusters(focus_keys):
    """Cluster id per trial: trials that share any focus-drug key (directly or through a
    chain of shared keys) are the same drug programme."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ks in focus_keys:
        ks = list(ks)
        for k in ks[1:]:
            parent[find(k)] = find(ks[0])
    return np.array([find(list(ks)[0]) for ks in focus_keys])


def shares_drug(df, other):
    """True for rows of df whose focus drug also appears in `other`."""
    keys = {k for ks in other.focus_keys for k in ks}
    return df.focus_keys.map(lambda ks: any(k in keys for k in ks)).values


def bootstrap_ci(y, p, groups=None, n=1000, seed=RANDOM_STATE):
    """95% CI. With `groups`, whole drug clusters are resampled (trials of one drug share
    an outcome, so resampling single trials would understate the uncertainty)."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    if groups is None:
        groups = np.arange(len(y))
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    aucs, aps = [], []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"roc_auc_ci": q(aucs), "pr_auc_ci": q(aps)}
