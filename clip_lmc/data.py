"""Verify Oxford assets and recover CLIP anchors independently of evaluation."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax

DATA = Path(__file__).resolve().parents[1] / "data"
MAT = DATA / "oxford_4n_x.mat"
GUIDE = DATA / "anchors.npz"
COSINES = DATA / "clip_scores.npz"
ROWS, K, M = 800, 4, 10


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def anchors():
    for entry in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, name = entry.split()
        if sha256(DATA / name) != expected:
            raise ValueError(f"Input checksum mismatch for {name}")
    with np.load(COSINES, allow_pickle=False) as raw, np.load(GUIDE, allow_pickle=False) as ref:
        cosine = raw["cosine"].astype(np.float64)
        if cosine.shape != (ROWS, K) or not np.isfinite(cosine).all():
            raise ValueError("Invalid Oxford CLIP scores")
        if str(ref["mat"]) != sha256(MAT) or str(ref["source_sha256"]) != sha256(COSINES):
            raise ValueError("CLIP and MAT row identities do not match")
        np.testing.assert_array_equal(ref["prompts"], raw["prompts"])
        # Softmax over prompts, then rank all images independently per prompt.
        scores = softmax(cosine, axis=1)
        ids = np.argsort(-scores, axis=0, kind="stable")[:M].T
        np.testing.assert_array_equal(ids, ref["ids"])
    return ids


def read_view(name):
    widths = {"X1": 1764, "X2": 10, "X3": 128}
    if name not in widths:
        raise ValueError("Only X1, X2 and X3 can enter the model")
    x = loadmat(MAT, variable_names=[name])[name]
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape != (ROWS, widths[name]) or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name}")
    return x
