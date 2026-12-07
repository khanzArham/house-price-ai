"""
Multi-layer perceptron (feed-forward neural network) written from scratch in NumPy.

    input (9 scaled features) -> Dense + ReLU -> ... -> output
        regression     : 1 linear output  = scaled log(SalePrice),  loss = mean squared error
        classification : 3 softmax outputs = P(Low), P(Medium), P(High), loss = cross-entropy

Training: mini-batch gradient descent with momentum, L2 weight penalty, early stopping
on the VALIDATION loss (the best weights are kept). The loss and the L2 term use the same
definitions as Keras (mse / categorical cross-entropy, l2 = lambda * sum(W^2)), so the
from-scratch network can be compared with the same network built in Keras.
"""
import numpy as np

from .config import CLASSES, RANDOM_STATE
from .svm import SVMPreparer as FeaturePreparer   # same log + standard scaling as the SVM (fitted on TRAIN)


def relu(z):
    return np.maximum(0.0, z)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)          # subtract the max for numerical safety
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(labels):
    idx = np.array([CLASSES.index(c) for c in labels])
    out = np.zeros((len(labels), len(CLASSES)))
    out[np.arange(len(labels)), idx] = 1.0
    return out


class MLP:
    def __init__(self, hidden=(16, 8), task="regression", lr=0.01, momentum=0.9, l2=0.0,
                 batch_size=32, max_epochs=400, patience=30, seed=RANDOM_STATE):
        self.hidden, self.task, self.lr, self.momentum, self.l2 = tuple(hidden), task, lr, momentum, l2
        self.batch_size, self.max_epochs, self.patience, self.seed = batch_size, max_epochs, patience, seed

    # ------------------------------------------------------------------
    # Parameters: He initialisation (good for ReLU), biases start at 0
    # ------------------------------------------------------------------
    def _init(self, n_in):
        rng = np.random.default_rng(self.seed)
        n_out = 1 if self.task == "regression" else len(CLASSES)
        sizes = [n_in, *self.hidden, n_out]
        self.W = [rng.normal(0, np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1])) for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]

    def n_parameters(self):
        return int(sum(W.size + b.size for W, b in zip(self.W, self.b)))

    # ------------------------------------------------------------------
    # Forward pass: keep every layer's input (A) and pre-activation (Z) for backprop
    # ------------------------------------------------------------------
    def _forward(self, X):
        A, cache = X, []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A @ W + b
            cache.append((A, Z))
            last = i == len(self.W) - 1
            if not last:
                A = relu(Z)
            else:
                A = Z if self.task == "regression" else softmax(Z)
        return A, cache

    def _target(self, y):
        return y.reshape(-1, 1).astype(float) if self.task == "regression" else one_hot(y)

    def loss(self, X, y, with_l2=True):
        out, _ = self._forward(X)
        Y = self._target(y)
        if self.task == "regression":
            data_loss = float(np.mean((out - Y) ** 2))
        else:
            data_loss = float(-np.mean(np.sum(Y * np.log(out + 1e-12), axis=1)))
        if with_l2:
            data_loss += self.l2 * sum(float(np.sum(W ** 2)) for W in self.W)
        return data_loss

    # ------------------------------------------------------------------
    # Backward pass (chain rule, from the output layer back to the input)
    # ------------------------------------------------------------------
    def _backward(self, X, Y):
        out, cache = self._forward(X)
        n = len(X)
        if self.task == "regression":
            dZ = 2.0 * (out - Y) / n                     # d(mean squared error) / d(output)
        else:
            dZ = (out - Y) / n                           # softmax + cross-entropy together
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            A_prev, _ = cache[i]
            gW[i] = A_prev.T @ dZ + 2.0 * self.l2 * self.W[i]   # + gradient of the L2 penalty
            gb[i] = dZ.sum(axis=0)
            if i > 0:
                dA = dZ @ self.W[i].T
                dZ = dA * (cache[i - 1][1] > 0)          # derivative of ReLU: 1 where Z > 0, else 0
        return gW, gb

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        self._init(X.shape[1])
        rng = np.random.default_rng(self.seed)
        Y = self._target(y)
        vW = [np.zeros_like(W) for W in self.W]
        vb = [np.zeros_like(b) for b in self.b]
        self.history = {"train_loss": [], "val_loss": []}
        best, best_epoch, wait, best_params = np.inf, 0, 0, None
        for epoch in range(1, self.max_epochs + 1):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                idx = order[start:start + self.batch_size]
                gW, gb = self._backward(X[idx], Y[idx])
                for i in range(len(self.W)):              # momentum: keep moving in the recent direction
                    vW[i] = self.momentum * vW[i] - self.lr * gW[i]
                    vb[i] = self.momentum * vb[i] - self.lr * gb[i]
                    self.W[i] += vW[i]
                    self.b[i] += vb[i]
            tr = self.loss(X, y, with_l2=False)
            self.history["train_loss"].append(tr)
            if X_val is not None:
                va = self.loss(X_val, y_val, with_l2=False)
                self.history["val_loss"].append(va)
                if va < best - 1e-6:                      # early stopping on VALIDATION loss
                    best, best_epoch, wait = va, epoch, 0
                    best_params = ([W.copy() for W in self.W], [b.copy() for b in self.b])
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            if verbose and epoch % 50 == 0:
                print(f"epoch {epoch:4d}  train loss {tr:.4f}" + (f"  val loss {va:.4f}" if X_val is not None else ""))
        if best_params is not None:
            self.W, self.b = best_params
        self.best_epoch = best_epoch if X_val is not None else epoch
        self.epochs_run = epoch
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict_raw(self, X):
        return self._forward(X)[0]

    def predict(self, X):
        out = self.predict_raw(X)
        if self.task == "regression":
            return out.ravel()
        return np.array(CLASSES)[np.argmax(out, axis=1)]

    def predict_proba(self, X):
        return self.predict_raw(X)


def gradient_check(model, X, y, eps=1e-5, n_checks=20, seed=0):
    """Compare backprop gradients with numerical ones: (L(w + eps) - L(w - eps)) / (2 eps).
    A relative difference around 1e-7 or smaller means the backward pass is correct."""
    rng = np.random.default_rng(seed)
    gW, _ = model._backward(X, model._target(y))
    worst = 0.0
    for _ in range(n_checks):
        layer = rng.integers(len(model.W))
        i, j = rng.integers(model.W[layer].shape[0]), rng.integers(model.W[layer].shape[1])
        old = model.W[layer][i, j]
        model.W[layer][i, j] = old + eps
        plus = model.loss(X, y)
        model.W[layer][i, j] = old - eps
        minus = model.loss(X, y)
        model.W[layer][i, j] = old
        numeric = (plus - minus) / (2 * eps)
        analytic = gW[layer][i, j]
        rel = abs(numeric - analytic) / max(1e-12, abs(numeric) + abs(analytic))
        worst = max(worst, rel)
    return worst


class PriceNetwork:
    """Wrapper for the app: raw features in, price in dollars out (from-scratch regression MLP)."""

    def __init__(self, prep, model, y_mean, y_std):
        self.prep, self.model, self.y_mean, self.y_std = prep, model, y_mean, y_std

    def predict_price(self, data):
        z = self.model.predict(self.prep.transform(data))
        return np.expm1(z * self.y_std + self.y_mean)


class ClassNetwork:
    """Wrapper for the app: raw features in, price class + probabilities out."""

    def __init__(self, prep, model):
        self.prep, self.model = prep, model

    def predict(self, data):
        return self.model.predict(self.prep.transform(data))

    def predict_proba_one(self, one_house):
        p = self.model.predict_proba(self.prep.transform(one_house))[0]
        return {c: float(p[i]) for i, c in enumerate(CLASSES)}
