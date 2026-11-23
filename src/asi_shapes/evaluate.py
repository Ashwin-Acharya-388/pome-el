"""Metrics: macro-F1, per-class recall, log-loss, multiclass Brier, ECE, confusion matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix, f1_score, log_loss,
                             normalized_mutual_info_score, recall_score)
from sklearn.preprocessing import StandardScaler

from .shapes import SHAPES


def brier(y_idx: np.ndarray, proba: np.ndarray) -> float:
    onehot = np.eye(proba.shape[1])[y_idx]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def ece(y_idx: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == y_idx).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(tot)


def metrics(y_true: pd.Series, proba: np.ndarray, classes: list[str], weights: np.ndarray | None = None) -> dict:
    """y_true: string labels; proba columns follow `classes`."""
    idx = {c: i for i, c in enumerate(classes)}
    y = y_true.map(idx).values.astype(int)
    pred = proba.argmax(axis=1)
    labels = list(range(len(classes)))
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-12, 1), labels=labels)),
        "brier": brier(y, proba),
        "ece": ece(y, proba),
        "per_class_recall": {c: float(r) for c, r in zip(classes, recall_score(
            y, pred, average=None, labels=labels, zero_division=0))},
        "confusion_matrix": {"labels": classes, "matrix": confusion_matrix(y, pred, labels=labels).tolist()},
    }
    if weights is not None:
        out["weighted_macro_f1"] = float(f1_score(y, pred, average="macro", labels=labels, zero_division=0,
                                                  sample_weight=weights))
    return out


def predict_frame(model, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    proba = model.predict_proba(X)
    classes = [str(c) for c in model.named_steps["clf"].classes_]
    return proba, classes


def align_proba(proba: np.ndarray, classes: list[str], target: list[str] = SHAPES) -> np.ndarray:
    """Re-order / pad probability columns to a fixed class order (a class absent in training gets 0)."""
    out = np.zeros((proba.shape[0], len(target)))
    for j, c in enumerate(classes):
        out[:, target.index(c)] = proba[:, j]
    return out


def cluster_check(df: pd.DataFrame, shapes: pd.Series, seed: int = 0, n: int = 30000) -> dict:
    """Do four natural clusters in the structure measures resemble the four rule-based shapes?"""
    cols = ["base_share", "contract_share", "span_log", "sup_share"]
    d = df[cols].copy()
    d["shape"] = shapes.values
    d = d.dropna()
    if len(d) > n:
        d = d.sample(n, random_state=seed)
    Z = StandardScaler().fit_transform(d[cols])
    km = KMeans(n_clusters=4, n_init=5, random_state=seed).fit(Z)
    return {"n": int(len(d)), "adjusted_rand": float(adjusted_rand_score(d["shape"], km.labels_)),
            "normalized_mutual_info": float(normalized_mutual_info_score(d["shape"], km.labels_)),
            "note": "Low values mean the four shapes are a policy classification, not natural clusters."}
