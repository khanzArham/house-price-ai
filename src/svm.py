"""
Support Vector Machine (Assignment 4).

* SVMPreparer   : log(1 + x) for skewed features + standard scaling (fitted on TRAIN only)
* LinearSVMBinary / LinearSVMOneVsOne : linear soft-margin SVM written from scratch
  (dual coordinate descent, the method inside LIBLINEAR)
* tune_on_validation : linear / polynomial / RBF kernels (scikit-learn SVC), chosen on VALIDATION
* run_svr / PriceRegressor : Support Vector Regression for the actual price in dollars
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.svm import SVC, SVR

from .config import CLASSES, BINARY_FEATURES, RANDOM_STATE
from .data import to_class
from .metrics import accuracy

SKEW_LIMIT = 0.75
# Feature order used in Assignment 4 (kept so the weights / hand calculation match)
SVM_FEATURES = ["OverallQuality", "TotalSF", "GrLivArea", "HouseAge", "TotalBath",
                "GarageCars", "LotArea", "TotalBedroom", "HasBasement"]

C_LINEAR = [0.01, 0.1, 1, 10, 100]
C_POLY = [0.1, 1, 10, 100]
POLY_DEGREES = [2, 3]
C_RBF = [0.1, 1, 10, 100, 1000]
GAMMA_RBF = [0.001, 0.01, 0.1, 1]
KERNEL_ORDER = {"linear": 0, "poly": 1, "rbf": 2}      # ties -> simpler kernel wins
SVR_GRID = (
    [{"kernel": "linear", "C": c, "epsilon": e} for c in [0.01, 0.1, 1] for e in [0.05, 0.1]] +
    [{"kernel": "rbf", "C": c, "gamma": g, "epsilon": e}
     for c in [1, 10, 100] for g in [0.01, 0.1, 0.5] for e in [0.05, 0.1]]
)


def title(text):
    print("\n" + text)
    print("-" * len(text))


class SVMPreparer:
    """log(1 + x) for skewed features + standard scaling. Everything is learned from TRAIN.
    Means and standard deviations are stored as plain floats (not pandas objects), so the
    saved models load with any pandas version."""

    def fit(self, train):
        skew = train[SVM_FEATURES].skew()
        self.skewness = {f: float(skew[f]) for f in SVM_FEATURES}
        self.log_features = [f for f in SVM_FEATURES
                             if f not in BINARY_FEATURES and abs(skew[f]) > SKEW_LIMIT]
        logged = self._log(train)
        self.mean = {f: float(v) for f, v in logged.mean().items()}
        self.std = {f: float(v) for f, v in logged.std(ddof=0).items()}
        return self

    def _log(self, data):
        out = data[SVM_FEATURES].astype(float).copy()
        for f in self.log_features:
            out[f] = np.log1p(out[f])
        return out

    def transform(self, data):
        mu = np.array([self.mean[f] for f in SVM_FEATURES])
        sd = np.array([self.std[f] for f in SVM_FEATURES])
        return (self._log(data).values - mu) / sd

    def logged(self, data):
        return self._log(data)


def prepare(train, val, test):
    title("SVM preparation (log + standard scaling)")
    prep = SVMPreparer().fit(train)
    print("Train skewness:", {f: round(s, 2) for f, s in prep.skewness.items()})
    print(f"log(1 + x) applied to (train skew > {SKEW_LIMIT}): {prep.log_features}")
    X = {name: prep.transform(d) for name, d in (("train", train), ("val", val), ("test", test))}
    y = {name: d["PriceClass"].values for name, d in (("train", train), ("val", val), ("test", test))}
    print("Scaled train features: mean ~ 0, std = 1 ->",
          np.round(X["train"].mean(axis=0), 3).tolist())
    return prep, X, y


# ============================================================================
# LINEAR SVM FROM SCRATCH
# ============================================================================
# Soft-margin SVM for two classes (y = +1 / -1):
#     minimise  1/2 ||w||^2  +  C * sum( max(0, 1 - y_i (w . x_i + b)) )
# The first part makes the margin WIDE, the second part (hinge loss) punishes
# houses that are on the wrong side or inside the margin. C sets the balance.
#
# We solve the DUAL problem with coordinate descent (the method used inside
# LIBLINEAR): every house i gets a weight alpha_i between 0 and C, and
#     w = sum( alpha_i * y_i * x_i )
# Houses with alpha_i > 0 are the SUPPORT VECTORS - only they shape the line.
# The bias b is handled by adding a constant feature 1 to every house.
#
# Three classes: LinearSVMOneVsOne (one SVM per PAIR of classes, majority vote)
# is the final model. LinearSVMOneVsRest is kept only to show why one-vs-rest
# fails here (Medium lies between Low and High).
class LinearSVMBinary:
    def __init__(self, C=1.0, max_iter=5000, tol=1e-6, seed=RANDOM_STATE):
        self.C, self.max_iter, self.tol, self.seed = C, max_iter, tol, seed

    def fit(self, X, y):
        Xa = np.hstack([X, np.ones((len(X), 1))])        # constant 1 -> bias
        n = len(Xa)
        alpha = np.zeros(n)
        w = np.zeros(Xa.shape[1])
        Q = np.einsum("ij,ij->i", Xa, Xa)                # x_i . x_i
        rng = np.random.default_rng(self.seed)
        for it in range(self.max_iter):
            biggest_step = 0.0
            for i in rng.permutation(n):
                G = y[i] * w.dot(Xa[i]) - 1.0             # gradient for alpha_i
                if alpha[i] == 0:                         # projected gradient
                    PG = min(G, 0.0)
                elif alpha[i] == self.C:
                    PG = max(G, 0.0)
                else:
                    PG = G
                if abs(PG) > 1e-12:
                    old = alpha[i]
                    alpha[i] = min(max(old - G / Q[i], 0.0), self.C)
                    w += (alpha[i] - old) * y[i] * Xa[i]
                    biggest_step = max(biggest_step, abs(alpha[i] - old))
            if biggest_step < self.tol:
                break
        self.iterations = it + 1
        self.w, self.b = w[:-1], w[-1]
        self.alpha = alpha
        self.n_support = int(np.sum(alpha > 1e-8))
        return self

    def decision(self, X):
        return X @ self.w + self.b


class LinearSVMOneVsRest:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.models = {}
        for c in CLASSES:
            target = np.where(y == c, 1.0, -1.0)
            self.models[c] = LinearSVMBinary(C=self.C).fit(X, target)
        return self

    def decision(self, X):
        return np.column_stack([self.models[c].decision(X) for c in CLASSES])

    def predict(self, X):
        return np.array(CLASSES)[np.argmax(self.decision(X), axis=1)]


class LinearSVMOneVsOne:
    """One SVM for every PAIR of classes (Low-Medium, Low-High, Medium-High).
    Each pair votes; the class with most votes wins. Medium sits BETWEEN Low and
    High, so 'Medium vs rest' cannot be split by one straight line - but
    'Low vs Medium' and 'Medium vs High' can. That is why one-vs-one works better
    here (and it is what scikit-learn's SVC does)."""
    PAIRS = [("Low", "Medium"), ("Low", "High"), ("Medium", "High")]

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.models = {}
        for a, b in self.PAIRS:
            m = (y == a) | (y == b)
            target = np.where(y[m] == a, 1.0, -1.0)          # +1 = first class of the pair
            self.models[(a, b)] = LinearSVMBinary(C=self.C).fit(X[m], target)
        return self

    def pair_scores(self, X):
        return {p: self.models[p].decision(X) for p in self.PAIRS}

    def predict(self, X):
        scores = self.pair_scores(X)
        votes = np.zeros((len(X), len(CLASSES)))
        confidence = np.zeros((len(X), len(CLASSES)))
        for (a, b), s in scores.items():
            ia, ib = CLASSES.index(a), CLASSES.index(b)
            votes[:, ia] += s > 0
            votes[:, ib] += s <= 0
            confidence[:, ia] += s
            confidence[:, ib] -= s
        # most votes wins; a 1-1-1 tie goes to the class with the highest total score
        out = []
        for v, c in zip(votes, confidence):
            top = np.flatnonzero(v == v.max())
            out.append(CLASSES[top[np.argmax(c[top])]])
        return np.array(out)


def make_svc(setting):
    kw = {"kernel": setting["kernel"], "C": setting["C"]}
    if setting["kernel"] == "poly":
        kw.update(degree=setting["degree"], gamma="scale", coef0=1)
    if setting["kernel"] == "rbf":
        kw["gamma"] = setting["gamma"]
    return SVC(**kw)


def setting_name(s):
    if s["kernel"] == "linear":
        return f"linear, C={s['C']}"
    if s["kernel"] == "poly":
        return f"poly (degree {s['degree']}), C={s['C']}"
    return f"RBF, C={s['C']}, gamma={s['gamma']}"


# ============================================================================
# CHOOSE THE KERNEL AND SETTINGS ON THE VALIDATION SET
# ============================================================================
def tune_on_validation(X, y):
    title("Kernel SVM: settings chosen on the validation set")
    settings = ([{"kernel": "linear", "C": c} for c in C_LINEAR] +
                [{"kernel": "poly", "degree": d, "C": c} for d in POLY_DEGREES for c in C_POLY] +
                [{"kernel": "rbf", "C": c, "gamma": g} for c in C_RBF for g in GAMMA_RBF])
    rows = []
    for s in settings:
        model = make_svc(s).fit(X["train"], y["train"])
        rows.append({**s,
                     "name": setting_name(s),
                     "train_acc": accuracy(y["train"], model.predict(X["train"])),
                     "val_acc": accuracy(y["val"], model.predict(X["val"])),
                     "n_support": int(model.n_support_.sum())})
    # Best validation accuracy. Ties -> simpler kernel, then smaller C, then smaller gamma.
    def key(r):
        return (-round(r["val_acc"], 6), KERNEL_ORDER[r["kernel"]], r.get("degree", 0),
                r["C"], r.get("gamma", 0))
    rows_sorted = sorted(rows, key=key)
    best = rows_sorted[0]

    best_per_kernel = {}
    for r in rows_sorted:
        k = r["kernel"] if r["kernel"] != "poly" else f"poly{r['degree']}"
        best_per_kernel.setdefault(k, r)
    print(f"{len(settings)} settings tried. Best per kernel:")
    for k, r in best_per_kernel.items():
        print(f"   {r['name']:32s} train {r['train_acc']:.3f}  val {r['val_acc']:.3f}  SVs {r['n_support']}")
    print(f"\nChosen: {best['name']}  (validation accuracy {best['val_acc']:.3f})")
    return rows, best, best_per_kernel


def tune_scratch_C(X, y):
    title("Linear SVM from scratch: choose C on validation")
    rows = []
    for c in C_LINEAR:
        ovo = LinearSVMOneVsOne(C=c).fit(X["train"], y["train"])
        ovr = LinearSVMOneVsRest(C=c).fit(X["train"], y["train"])
        rows.append({"C": c,
                     "train_acc": accuracy(y["train"], ovo.predict(X["train"])),
                     "val_acc": accuracy(y["val"], ovo.predict(X["val"])),
                     "ovr_val_acc": accuracy(y["val"], ovr.predict(X["val"]))})
        print(f"   C = {c:<6} one-vs-one: train {rows[-1]['train_acc']:.3f}  val {rows[-1]['val_acc']:.3f}"
              f"   | one-vs-rest val {rows[-1]['ovr_val_acc']:.3f}")
    best = sorted(rows, key=lambda r: (-round(r["val_acc"], 6), r["C"]))[0]
    print(f"Chosen: one-vs-one, C = {best['C']}")
    return rows, best


# ============================================================================
# SUPPORT VECTOR REGRESSION (actual price in dollars)
# ============================================================================
# SVR fits a tube of width epsilon around the prices; errors inside the tube
# cost nothing. We predict log(SalePrice) because prices are right-skewed, and
# turn the prediction back into dollars with exp(...) - 1.
def run_svr(X, train, val, test, cuts):
    title("Support Vector Regression (actual price)")
    y_log = {n: np.log1p(d["SalePrice"].values) for n, d in (("train", train), ("val", val), ("test", test))}
    y_scaler_mean, y_scaler_std = y_log["train"].mean(), y_log["train"].std()   # train only

    def fit(s):
        kw = {k: v for k, v in s.items()}
        m = SVR(**kw)
        m.fit(X["train"], (y_log["train"] - y_scaler_mean) / y_scaler_std)
        return m

    def predict_dollars(m, Xs):
        return np.expm1(m.predict(Xs) * y_scaler_std + y_scaler_mean)

    rows = []
    for s in SVR_GRID:
        m = fit(s)
        pred_val = predict_dollars(m, X["val"])
        rmse_log = float(np.sqrt(mean_squared_error(y_log["val"], np.log1p(pred_val))))
        rows.append({**s, "val_rmse_log": rmse_log,
                     "val_rmse": float(np.sqrt(mean_squared_error(val["SalePrice"], pred_val)))})
    best = sorted(rows, key=lambda r: (round(r["val_rmse_log"], 6), r["kernel"] != "linear", r["C"]))[0]
    best_linear = sorted([r for r in rows if r["kernel"] == "linear"], key=lambda r: r["val_rmse_log"])[0]
    best_rbf = sorted([r for r in rows if r["kernel"] == "rbf"], key=lambda r: r["val_rmse_log"])[0]
    print(f"{len(rows)} SVR settings tried on validation.")

    def evaluate(r):
        s = {k: r[k] for k in ("kernel", "C", "epsilon", "gamma") if k in r}
        m = fit(s)
        p = predict_dollars(m, X["test"])
        actual = test["SalePrice"].values
        cls_pred = np.array([to_class(v, cuts["low_cut"], cuts["high_cut"]) for v in p])
        return m, p, {
            "setting": s,
            "val_rmse": r["val_rmse"],
            "test_rmse": float(np.sqrt(mean_squared_error(actual, p))),
            "test_mae": float(mean_absolute_error(actual, p)),
            "test_r2": float(r2_score(actual, p)),
            "test_rmse_log": float(np.sqrt(mean_squared_error(np.log1p(actual), np.log1p(p)))),
            "test_class_acc": accuracy(test["PriceClass"].values, cls_pred),
            "n_support": int(len(m.support_)),
        }

    results = {}
    for name, r in (("linear", best_linear), ("rbf", best_rbf)):
        _, _, results[name] = evaluate(r)
    final_model, final_pred, results["final"] = evaluate(best)
    baseline = np.full(len(test), np.expm1(y_log["train"]).mean())
    results["baseline_mean_rmse"] = float(np.sqrt(mean_squared_error(test["SalePrice"], baseline)))
    results["baseline_mean_mae"] = float(mean_absolute_error(test["SalePrice"], baseline))
    for name in ("linear", "rbf"):
        r = results[name]
        print(f"   {name:7s} {r['setting']}  test RMSE ${r['test_rmse']:,.0f}  MAE ${r['test_mae']:,.0f}  "
              f"R2 {r['test_r2']:.3f}  class acc {r['test_class_acc']:.3f}")
    print(f"Chosen (validation): {results['final']['setting']}")
    print(f"Baseline (always predict the train mean): RMSE ${results['baseline_mean_rmse']:,.0f}")
    return final_model, final_pred, results, (y_scaler_mean, y_scaler_std), rows


# ============================================================================
# FIGURES
# ============================================================================


class PriceRegressor:
    """SVR wrapper for the app: raw features in, price in dollars out."""

    def __init__(self, prep, model, y_mean, y_std):
        self.prep, self.model, self.y_mean, self.y_std = prep, model, y_mean, y_std

    def predict_price(self, data):
        X = self.prep.transform(data)
        return np.expm1(self.model.predict(X) * self.y_std + self.y_mean)

    def contributions(self, one_house):
        """Linear kernel only: how much each feature pushes log(price) up or down
        compared with an average training house (weight x scaled value)."""
        if self.model.kernel != "linear":
            return None
        x = self.prep.transform(one_house)[0]
        w = self.model.coef_.ravel() * self.y_std
        return {f: float(w[i] * x[i]) for i, f in enumerate(SVM_FEATURES)}
