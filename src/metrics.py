"""Evaluation helpers shared by all models."""
import numpy as np
import pandas as pd

from .config import CLASSES


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion(y_true, y_pred):
    """Rows = actual class, columns = predicted class."""
    m = pd.DataFrame(0, index=CLASSES, columns=CLASSES)
    for a, p in zip(y_true, y_pred):
        m.loc[a, p] += 1
    m.index.name, m.columns.name = "Actual", "Predicted"
    return m


def per_class_report(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rep = {}
    for c in CLASSES:
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rep[c] = {"precision": prec, "recall": rec, "f1": f1, "support": int(np.sum(y_true == c))}
    rep["macro_f1"] = float(np.mean([rep[c]["f1"] for c in CLASSES]))
    return rep


def classification_summary(y_train, p_train, y_val, p_val, y_test, p_test):
    rep = per_class_report(y_test, p_test)
    return {"train_acc": accuracy(y_train, p_train), "val_acc": accuracy(y_val, p_val),
            "test_acc": accuracy(y_test, p_test), "macro_f1": rep["macro_f1"],
            "report": rep, "confusion": confusion(y_test, p_test)}


def regression_summary(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    err = predicted - actual
    ss_res, ss_tot = np.sum(err ** 2), np.sum((actual - actual.mean()) ** 2)
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "r2": float(1 - ss_res / ss_tot),
            "rmse_log": float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2)))}
