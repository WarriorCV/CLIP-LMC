"""Post-hoc evaluation only. Trainer and sampler never import this module."""

import json

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

from .data import MAT, sha256


def metrics(y, p):
    if y.shape != p.shape or y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Expected one finite label per prediction")
    counts = contingency_matrix(y, p)
    r, c = linear_sum_assignment(counts, maximize=True)
    return {
        "ACC": float(counts[r, c].sum() / len(y)),
        "NMI": float(normalized_mutual_info_score(y, p, average_method="arithmetic")),
        "ARI": float(adjusted_rand_score(y, p)),
    }


def score(run):
    mat = MAT
    meta = json.loads((run / "run.json").read_text())
    path = run / "predictions.npz"
    if sha256(mat) != meta["mat"] or sha256(path) != meta["prediction_sha256"]:
        raise ValueError("Predictions or source MAT changed")
    with np.load(path, allow_pickle=False) as f:
        predictions = f["p"]
    if predictions.shape != (len(meta["order"]), meta["n"]):
        raise ValueError("Expected one prediction per view and row")
    y = loadmat(mat, variable_names=["Y"])["Y"].reshape(-1)
    return [
        {"view": view, **metrics(y, p)} for view, p in zip(meta["order"], predictions)
    ]
