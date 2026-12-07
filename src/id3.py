"""
ID3 decision tree from scratch (Assignment 1, version 2).

ID3 makes one branch for every VALUE of a feature, so every number column is
first cut into Low / Medium / High at its 33rd and 67th percentiles (from TRAIN).
The best question at each node is the feature with the highest INFORMATION GAIN.
Pre-pruning: max_depth and min_size (a group smaller than min_size becomes a leaf).
"""
import math
from collections import Counter

from .config import CLASSES, FEATURES, BINARY_FEATURES

LEVELS = ["Low", "Medium", "High"]
DEPTHS_TO_TRY = [1, 2, 3, 4, 5, 6, None]     # None = no depth limit
MIN_SIZES_TO_TRY = [30, 20, 10, 1]           # 1 = no limit (plain ID3)


def to_level(value, low_cut, high_cut):
    if value <= low_cut:
        return "Low"
    if value <= high_cut:
        return "Medium"
    return "High"


# ---------------------------------------------------------------------------
# Entropy and information gain
# ---------------------------------------------------------------------------
def entropy(labels):
    """How MIXED a group is: 0 = all one class, 1.585 = equal mix of 3 classes."""
    total = len(labels)
    return -sum((n / total) * math.log2(n / total) for n in Counter(labels).values())


def information_gain(data, feature, target="PriceClass"):
    """Entropy before the split - weighted entropy of the groups after it."""
    before = entropy(data[target])
    after = 0.0
    for value in data[feature].unique():
        group = data[data[feature] == value]
        after += len(group) / len(data) * entropy(group[target])
    return before - after


def majority(data, target="PriceClass"):
    return Counter(data[target]).most_common(1)[0][0]


def build_tree(data, features, max_depth=None, min_size=1, depth=0):
    """Recursive ID3. A node is either a leaf or a question with one branch per value."""
    counts = dict(Counter(data["PriceClass"]))
    if len(counts) == 1:
        return {"leaf": True, "label": majority(data), "counts": counts}
    too_deep = max_depth is not None and depth >= max_depth
    if not features or too_deep or len(data) < min_size:
        return {"leaf": True, "label": majority(data), "counts": counts}

    gains = {f: information_gain(data, f) for f in features}
    best = max(gains, key=gains.get)
    rest = [f for f in features if f != best]
    node = {"leaf": False, "feature": best, "gain": gains[best], "default": majority(data),
            "counts": counts, "branches": {}}
    for value in data[best].unique():
        node["branches"][value] = build_tree(data[data[best] == value], rest, max_depth, min_size, depth + 1)
    return node


def tree_depth(node):
    return 0 if node["leaf"] else 1 + max(tree_depth(c) for c in node["branches"].values())


def count_leaves(node):
    return 1 if node["leaf"] else sum(count_leaves(c) for c in node["branches"].values())


# ---------------------------------------------------------------------------
# The model (binning + tree in one object, so the app can use it directly)
# ---------------------------------------------------------------------------
class ID3Model:
    def __init__(self, max_depth=None, min_size=1):
        self.max_depth, self.min_size = max_depth, min_size

    # -- binning: cut points from TRAIN only --
    def fit_bins(self, train):
        self.cuts = {f: (float(train[f].quantile(1 / 3)), float(train[f].quantile(2 / 3)))
                     for f in FEATURES if f not in BINARY_FEATURES}
        return self

    def transform(self, data):
        out = data[FEATURES].copy()
        for f in FEATURES:
            if f in BINARY_FEATURES:
                out[f] = data[f].map({1: "Yes", 0: "No"})
            else:
                lo, hi = self.cuts[f]
                out[f] = data[f].apply(to_level, args=(lo, hi))
        if "PriceClass" in data:
            out["PriceClass"] = data["PriceClass"].values
        return out

    def fit(self, train, binned_train=None):
        if not hasattr(self, "cuts"):
            self.fit_bins(train)
        b = binned_train if binned_train is not None else self.transform(train)
        self.tree = build_tree(b, list(FEATURES), self.max_depth, self.min_size)
        return self

    # -- prediction --
    def _predict_binned_row(self, row):
        node = self.tree
        while not node["leaf"]:
            value = row[node["feature"]]
            if value not in node["branches"]:
                return node["default"]
            node = node["branches"][value]
        return node["label"]

    def predict_binned(self, binned):
        return [self._predict_binned_row(r) for _, r in binned.iterrows()]

    def predict(self, data):
        return self.predict_binned(self.transform(data))

    def explain(self, one_house):
        """Decision path for ONE house (a one-row DataFrame with the 9 features).
        Returns the list of questions asked and the final leaf (used by the app)."""
        b, raw = self.transform(one_house).iloc[0], one_house.iloc[0]
        node, path = self.tree, []
        while not node["leaf"]:
            f, value = node["feature"], b[node["feature"]]
            step = {"feature": f, "level": value, "raw": float(raw[f]),
                    "cuts": self.cuts.get(f)}
            if value not in node["branches"]:
                step["note"] = "value not seen in training at this node -> majority class"
                path.append(step)
                return path, {"label": node["default"], "counts": node["counts"]}
            path.append(step)
            node = node["branches"][value]
        return path, {"label": node["label"], "counts": node["counts"]}


def root_calculation(binned_train):
    """Numbers for the hand calculation of the root node (viva)."""
    total = len(binned_train)
    rows = []
    for c, n in Counter(binned_train["PriceClass"]).items():
        p = n / total
        rows.append({"class": c, "count": n, "p": p, "-p*log2(p)": -p * math.log2(p)})
    gains = {f: information_gain(binned_train, f) for f in FEATURES}
    return {"entropy": entropy(binned_train["PriceClass"]), "class_rows": rows,
            "gains": dict(sorted(gains.items(), key=lambda kv: -kv[1]))}


def tune(train, val):
    """Try every (min_size, max_depth); keep the best VALIDATION accuracy.
    Loops go from the simplest tree to the most complex and only a STRICTLY better
    score wins, so ties keep the simpler tree (same rule as Assignment 1)."""
    base = ID3Model().fit_bins(train)
    btr, bva = base.transform(train), base.transform(val)
    grid, best = [], None
    for m in MIN_SIZES_TO_TRY:
        for d in DEPTHS_TO_TRY:
            model = ID3Model(d, m)
            model.cuts = base.cuts
            model.fit(train, btr)
            tr = sum(p == a for p, a in zip(model.predict_binned(btr), btr["PriceClass"])) / len(btr)
            va = sum(p == a for p, a in zip(model.predict_binned(bva), bva["PriceClass"])) / len(bva)
            grid.append({"min_size": m, "max_depth": d, "train_acc": tr, "val_acc": va,
                         "leaves": count_leaves(model.tree)})
            if best is None or va > best["val_acc"]:
                best = {"min_size": m, "max_depth": d, "val_acc": va, "model": model}
    return grid, best
