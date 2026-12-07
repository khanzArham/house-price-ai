"""
Naive Bayes from scratch (Assignment 2): Categorical NB and Gaussian NB.

    P(class | house)  is proportional to  P(class) x P(feature_1 | class) x ... x P(feature_k | class)

Naive Bayes assumes the features are INDEPENDENT given the class, so strongly
correlated features are removed first (Spearman |r| > 0.80, keep the one with the
higher information gain). The number of features k (and, for Categorical NB, the
number of bins) is chosen on the VALIDATION set.
"""
import math
from collections import Counter

import numpy as np
import pandas as pd

from .config import CLASSES, FEATURES, BINARY_FEATURES, DISCRETE_FEATURES

CORRELATION_LIMIT = 0.80
SKEW_LIMIT = 0.75
ALPHA = 1.0                       # Laplace smoothing
BINS_TO_TRY = [3, 4, 5]
LEVEL_NAMES = {3: ["Low", "Medium", "High"],
               4: ["Low", "MidLow", "MidHigh", "High"],
               5: ["VeryLow", "Low", "Medium", "High", "VeryHigh"]}


# ---------------------------------------------------------------------------
# Binning (edges from TRAIN only)
# ---------------------------------------------------------------------------
def fit_bin_edges(col, n_bins):
    return [float(col.quantile(i / n_bins)) for i in range(1, n_bins)]


def apply_bins(col, edges, n_bins):
    names = LEVEL_NAMES[n_bins]
    return col.apply(lambda v: names[sum(v > e for e in edges)])


def bin_all(train, others, features, n_bins, keep_discrete=False):
    edges = {}
    out_train = pd.DataFrame(index=train.index)
    out_others = [pd.DataFrame(index=o.index) for o in others]
    for f in features:
        if keep_discrete and f in DISCRETE_FEATURES:
            lo, hi = int(train[f].min()), int(train[f].max())
            edges[f] = {"min": lo, "max": hi}
            out_train[f] = train[f].clip(lo, hi).astype(int).astype(str)
            for src, dst in zip(others, out_others):
                dst[f] = src[f].clip(lo, hi).astype(int).astype(str)
            continue
        if f in BINARY_FEATURES:
            out_train[f] = train[f].map({1: "Yes", 0: "No"})
            for src, dst in zip(others, out_others):
                dst[f] = src[f].map({1: "Yes", 0: "No"})
            continue
        edges[f] = fit_bin_edges(train[f], n_bins)
        out_train[f] = apply_bins(train[f], edges[f], n_bins)
        for src, dst in zip(others, out_others):
            dst[f] = apply_bins(src[f], edges[f], n_bins)
    return out_train, out_others, edges


def levels_for(features, n_bins, edges):
    levels = {}
    for f in features:
        if f in BINARY_FEATURES:
            levels[f] = ["No", "Yes"]
        elif f in DISCRETE_FEATURES:
            levels[f] = [str(v) for v in range(edges[f]["min"], edges[f]["max"] + 1)]
        else:
            levels[f] = LEVEL_NAMES[n_bins]
    return levels


# ---------------------------------------------------------------------------
# Feature selection: information gain + correlation filter
# ---------------------------------------------------------------------------
def _entropy(labels):
    total = len(labels)
    return -sum((c / total) * math.log2(c / total) for c in Counter(labels).values())


def _info_gain(values, labels):
    before, after = _entropy(labels), 0.0
    for v in pd.unique(values):
        mask = values == v
        after += mask.mean() * _entropy(labels[mask])
    return before - after


def select_features(train):
    y = train["PriceClass"].values
    binned, _, _ = bin_all(train, [], FEATURES, 3)
    gains = {f: _info_gain(binned[f].values, y) for f in FEATURES}
    corr = train[FEATURES].corr(method="spearman")
    removed, pairs = [], []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1:]:
            r = corr.loc[a, b]
            if abs(r) > CORRELATION_LIMIT:
                loser = a if gains[a] < gains[b] else b
                pairs.append((a, b, round(float(r), 3), loser))
                if loser not in removed:
                    removed.append(loser)
    candidates = [f for f in sorted(gains, key=gains.get, reverse=True) if f not in removed]
    return {"gains": gains, "corr_pairs": pairs, "removed": removed, "candidates": candidates}


# ---------------------------------------------------------------------------
# The two classifiers
# ---------------------------------------------------------------------------
class CategoricalNaiveBayes:
    """likelihood P(value | class) = (count + alpha) / (class count + alpha x K), K = number of levels."""

    def __init__(self, alpha=ALPHA):
        self.alpha = alpha

    def fit(self, X, y, levels):
        self.features, self.levels = list(X.columns), levels
        self.class_counts = Counter(y)
        n = len(y)
        self.priors = {c: self.class_counts[c] / n for c in CLASSES}
        self.likelihood = {}
        for f in self.features:
            self.likelihood[f] = {}
            K = len(levels[f])
            for c in CLASSES:
                cnt = Counter(X.loc[y == c, f])
                self.likelihood[f][c] = {lv: (cnt.get(lv, 0) + self.alpha) / (self.class_counts[c] + self.alpha * K)
                                         for lv in levels[f]}
        return self

    def log_scores(self, house):
        return {c: math.log(self.priors[c]) + sum(math.log(self.likelihood[f][c][house[f]]) for f in self.features)
                for c in CLASSES}

    def predict(self, X):
        out = []
        for _, house in X.iterrows():
            s = self.log_scores(house)
            out.append(max(CLASSES, key=lambda c: s[c]))
        return np.array(out)


class GaussianNaiveBayes:
    """P(x | class) = normal(bell-curve) density with the class mean and variance (from TRAIN)."""

    def fit(self, X, y):
        self.features = list(X.columns)
        self.priors = {c: float(np.mean(y == c)) for c in CLASSES}
        eps = 1e-9 * float(X.var(ddof=0).max())
        self.mean = {c: X[y == c].mean().to_dict() for c in CLASSES}
        self.var = {c: (X[y == c].var(ddof=0) + eps).to_dict() for c in CLASSES}
        return self

    def log_scores(self, house):
        scores = {}
        for c in CLASSES:
            s = math.log(self.priors[c])
            for f in self.features:
                m, v = self.mean[c][f], self.var[c][f]
                s += -0.5 * math.log(2 * math.pi * v) - (house[f] - m) ** 2 / (2 * v)
            scores[c] = s
        return scores

    def predict(self, X):
        out = []
        for _, house in X.iterrows():
            s = self.log_scores(house)
            out.append(max(CLASSES, key=lambda c: s[c]))
        return np.array(out)


def scores_to_proba(log_scores):
    top = max(log_scores.values())
    e = {c: math.exp(s - top) for c, s in log_scores.items()}
    total = sum(e.values())
    return {c: v / total for c, v in e.items()}


# ---------------------------------------------------------------------------
# Wrapper used by the notebook and the app: raw features in, class out
# ---------------------------------------------------------------------------
class NaiveBayesModel:
    def __init__(self, kind, features, n_bins=None, edges=None, levels=None, log_features=None, model=None):
        self.kind, self.features, self.n_bins = kind, features, n_bins
        self.edges, self.levels, self.log_features, self.model = edges, levels, log_features or [], model

    def transform(self, data):
        if self.kind == "categorical":
            out = pd.DataFrame(index=data.index)
            for f in self.features:
                if f in DISCRETE_FEATURES:
                    e = self.edges[f]
                    out[f] = data[f].clip(e["min"], e["max"]).astype(int).astype(str)
                elif f in BINARY_FEATURES:
                    out[f] = data[f].map({1: "Yes", 0: "No"})
                else:
                    out[f] = apply_bins(data[f], self.edges[f], self.n_bins)
            return out
        out = data[self.features].astype(float).copy()
        for f in self.log_features:
            if f in out:
                out[f] = np.log1p(out[f])
        return out

    def predict(self, data):
        return self.model.predict(self.transform(data))

    def predict_proba_one(self, one_house):
        return scores_to_proba(self.model.log_scores(self.transform(one_house).iloc[0]))


def log_transform(train, others, features):
    skew = train[features].skew()
    to_log = [f for f in features if f not in BINARY_FEATURES and abs(skew[f]) > SKEW_LIMIT]
    out = [d[features].astype(float).copy() for d in [train] + others]
    for d in out:
        for f in to_log:
            d[f] = np.log1p(d[f])
    return out[0], out[1:], to_log, {f: float(skew[f]) for f in features}


def tune(train, val, candidates):
    """Choose bins and top-k features on VALIDATION. Strictly better wins (ties keep simpler)."""
    y_tr, y_va = train["PriceClass"].values, val["PriceClass"].values
    acc = lambda y, p: float(np.mean(np.asarray(y) == np.asarray(p)))

    cat_grid, best_cat = [], None
    for n_bins in BINS_TO_TRY:
        Xtr, (Xva,), e = bin_all(train, [val], candidates, n_bins, keep_discrete=True)
        levels = levels_for(candidates, n_bins, e)
        for k in range(1, len(candidates) + 1):
            feats = candidates[:k]
            m = CategoricalNaiveBayes().fit(Xtr[feats], y_tr, levels)
            tr, va = acc(y_tr, m.predict(Xtr[feats])), acc(y_va, m.predict(Xva[feats]))
            cat_grid.append({"bins": n_bins, "k": k, "train_acc": tr, "val_acc": va})
            if best_cat is None or va > best_cat["val_acc"]:
                best_cat = {"bins": n_bins, "k": k, "val_acc": va, "features": feats}

    Gtr, (Gva,), logged, skews = log_transform(train, [val], candidates)
    gau_grid, best_gau = [], None
    for k in range(1, len(candidates) + 1):
        feats = candidates[:k]
        m = GaussianNaiveBayes().fit(Gtr[feats], y_tr)
        tr, va = acc(y_tr, m.predict(Gtr[feats])), acc(y_va, m.predict(Gva[feats]))
        gau_grid.append({"k": k, "train_acc": tr, "val_acc": va})
        if best_gau is None or va > best_gau["val_acc"]:
            best_gau = {"k": k, "val_acc": va, "features": feats}

    # final models fitted on TRAIN with the chosen settings
    feats, n_bins = best_cat["features"], best_cat["bins"]
    Xtr, _, edges = bin_all(train, [], feats, n_bins, keep_discrete=True)
    levels = levels_for(feats, n_bins, edges)
    cat = NaiveBayesModel("categorical", feats, n_bins, edges, levels,
                          model=CategoricalNaiveBayes().fit(Xtr, y_tr, levels))
    gfeats = best_gau["features"]
    gau = NaiveBayesModel("gaussian", gfeats, log_features=[f for f in logged if f in gfeats],
                          model=GaussianNaiveBayes().fit(Gtr[gfeats], y_tr))
    return {"cat_grid": cat_grid, "best_cat": best_cat, "gau_grid": gau_grid, "best_gau": best_gau,
            "skew": skews, "logged": logged, "categorical": cat, "gaussian": gau}
