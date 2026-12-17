# -*- coding: utf-8 -*-
"""
Deep k-NN (Numba multithreaded, 1-nearest-neighbour) anomaly detection
across several scalers. Fits strictly on `memory_bank`.

Requirements: numpy, numba, scikit-learn, pandas, matplotlib, tqdm (optional)
"""

import json
import os
from time import perf_counter

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numba as nb
import numpy as np
import pandas as pd
from numba import njit, prange
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# Configuration
N_THREADS = 8                # None = use all cores
CHUNK_SIZE = 2000            # points per parallel batch
LABELS_PATH = "AgriFood_labels.npy"
BANK_PATH = "our_AgriFood_memory_bank.npy"
FEATURES_PATH = "our_AgriFoodall_features.npy"
OUT_DIR = "benchmark_results_knn_only"
SAVE_MASKS = True            # binary mask PNGs when labels are 2D/3D
SCALERS = ["None", "StandardScaler", "MinMaxScaler", "RobustScaler", "LogTransform"]


@njit(parallel=True, fastmath=True, cache=True)
def _min_dist_numba(test, bank):
    """Euclidean distance from each test vector to its nearest bank vector."""
    n, d = test.shape
    m = bank.shape[0]
    out = np.empty(n, dtype=np.float32)
    BIG = np.float32(3.0e38)     # finite on purpose: fastmath assumes no inf
    BLOCK = 32

    for i in prange(n):
        best = BIG               # best squared distance so far
        for j in range(m):
            s = np.float32(0.0)
            k = 0
            while k < d:
                end = min(k + BLOCK, d)
                for kk in range(k, end):
                    diff = test[i, kk] - bank[j, kk]
                    s += diff * diff
                if s >= best:    # early abandon
                    break
                k = end
            if s < best:
                best = s
        out[i] = np.sqrt(best)
    return out


def inference_deep_knn(test, bank, topk = 3):
    """Returns (scores, elapsed_seconds)."""
    if N_THREADS is not None:
        nb.set_num_threads(N_THREADS)
    _min_dist_numba(test[:2], bank[:2])      # JIT warm-up, not timed

    n = test.shape[0]
    scores = np.empty(n, dtype=np.float32)
    start = perf_counter()
    pbar = tqdm(total=n, unit="pt", desc="  Deep k-NN") if tqdm else None
    for s in range(0, n, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, n)
        scores[s:e] = _min_dist_numba(test[s:e], bank)
        if pbar is not None:
            pbar.update(e - s)
    if pbar is not None:
        pbar.close()
    return scores, perf_counter() - start


def apply_scaler(name, bank, test):
    """Fit on `bank` only and transform both sets."""
    if name == "None":
        return bank, test
    if name == "LogTransform":   # signed log1p, equals log1p for x >= 0
        return (np.sign(bank) * np.log1p(np.abs(bank)),
                np.sign(test) * np.log1p(np.abs(test)))
    scaler = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler,
              "RobustScaler": RobustScaler}[name]()
    return scaler.fit_transform(bank), scaler.transform(test)


def evaluate(scores, labels):
    """Returns (roc_auc, pr_auc)."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    return float(roc_auc_score(labels, scores)), float(auc(recall, precision))


def f1_acc_at_tnr95(scores, labels):
    """Returns (f1, accuracy, predictions) at TNR >= 0.95."""
    fpr, _, thresholds = roc_curve(labels, scores)
    ok = fpr <= 0.05
    idx = int(np.where(ok)[0][-1]) if ok.any() else 0
    preds = (scores >= thresholds[idx]).astype(int)
    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return float(f1), float(np.mean(preds == labels)), preds


def save_mask(preds, shape, path):
    mask = preds.reshape(shape)
    if mask.ndim == 3:           # stack of images: show the first one
        mask = mask[0]
    if mask.ndim == 2:
        plt.imsave(path, mask, cmap="gray", vmin=0, vmax=1)


if __name__ == "__main__":
    mask_dir = os.path.join(OUT_DIR, "masks")
    os.makedirs(mask_dir if SAVE_MASKS else OUT_DIR, exist_ok=True)

    labels = np.load(LABELS_PATH)
    bank = np.load(BANK_PATH).astype(np.float32)
    test = np.load(FEATURES_PATH).astype(np.float32)
    print("labels:", labels.shape, "bank:", bank.shape, "test:", test.shape)

    if bank.shape[1] != test.shape[1]:
        if bank.shape[0] != test.shape[1]:
            raise ValueError(f"Feature dim mismatch: {bank.shape} vs {test.shape}")
        bank = bank.T
    if test.shape[0] != labels.size:
        raise ValueError("features and labels must match 1:1")
    y = labels.ravel()

    results = []
    for name in SCALERS:
        print(f"\n=== Scaler: {name} ===")
        bank_s, test_s = (np.ascontiguousarray(a, dtype=np.float32)
                          for a in apply_scaler(name, bank, test))
        scores, infer_time = inference_deep_knn(test_s, bank_s)
        roc, pr = evaluate(scores, y)
        f1, acc, preds = f1_acc_at_tnr95(scores, y)
        if SAVE_MASKS:
            save_mask(preds, labels.shape,
                      os.path.join(mask_dir, f"mask_{name}_Deep_kNN.png"))
        results.append({"scaler": name, "model": "Deep_kNN", "roc_auc": roc,
                        "pr_auc": pr, "f1_tnr95": f1, "accuracy_tnr95": acc,
                        "infer_time_s": round(infer_time, 4)})
        print(results[-1])

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "knn_results.csv"), index=False)
    with open(os.path.join(OUT_DIR, "knn_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + df.to_string(index=False))