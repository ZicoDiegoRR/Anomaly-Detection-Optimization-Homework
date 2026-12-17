# -*- coding: utf-8 -*-
"""
Deep k-NN (Numba multithreaded, 1-nearest-neighbour) anomaly detection
across several scalers, comparing exact search with column-wise
top-k candidate search (approximate). Fits strictly on `memory_bank`.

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
OUT_DIR = "benchmark_results_knn_only_100"
SAVE_MASKS = True            # binary mask PNGs when labels are 2D/3D
SCALERS = ["None"]
TOPKS = range(3, 100)       # candidates taken per column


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


def inference_deep_knn(test, bank):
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


@njit(parallel=True, cache=True)
def candidate_dist(test, bank, order, vals, k):
    """order[j] / vals[j]: bank row ids / values sorted by column j."""
    n, d = test.shape
    m = bank.shape[0]
    out = np.empty(n, dtype=np.float32)
    count = np.empty(n, dtype=np.int64)
    for i in prange(n):
        seen = np.zeros(m, dtype=np.bool_)
        best = np.inf
        c = 0
        for j in range(d):
            x = test[i, j]
            hi = np.searchsorted(vals[j], x)
            lo = hi - 1
            for _ in range(min(k, m)):   # walk outwards to the k closest values
                if hi >= m or (lo >= 0 and x - vals[j, lo] <= vals[j, hi] - x):
                    r = order[j, lo]
                    lo -= 1
                else:
                    r = order[j, hi]
                    hi += 1
                if not seen[r]:          # each record is checked only once
                    seen[r] = True
                    c += 1
                    s = 0.0
                    for t in range(d):
                        diff = test[i, t] - bank[r, t]
                        s += diff * diff
                    best = min(best, s)
        out[i] = np.sqrt(best)
        count[i] = c
    return out, count


def inference_columnwise(test, bank, ks):
    """Yields (k, scores, seconds incl. sorting, share of bank checked)."""
    start = perf_counter()
    order = np.ascontiguousarray(np.argsort(bank, axis=0).T)
    vals = np.ascontiguousarray(np.take_along_axis(bank, order.T, axis=0).T)
    sort_time = perf_counter() - start
    candidate_dist(test[:2], bank, order, vals, 1)      # JIT warm-up
    n = test.shape[0]
    pbar = (tqdm(total=len(ks) * n, unit="pt", desc="  Column-wise")
            if tqdm else None)
    for k in ks:
        if pbar is not None:
            pbar.set_postfix(k=k)
        scores = np.empty(n, dtype=np.float32)
        count = np.empty(n, dtype=np.int64)
        start = perf_counter()
        for i in range(0, n, CHUNK_SIZE):
            e = min(i + CHUNK_SIZE, n)
            scores[i:e], count[i:e] = candidate_dist(test[i:e], bank, order, vals, k)
            if pbar is not None:
                pbar.update(e - i)
        sec = sort_time + perf_counter() - start
        yield k, scores, sec, float(count.mean() / len(bank))
    if pbar is not None:
        pbar.close()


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
    score_dir = os.path.join(OUT_DIR, "scores")
    os.makedirs(score_dir, exist_ok=True)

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
        exact, exact_time = inference_deep_knn(test_s, bank_s)
        runs = [("exact", exact, exact_time, 1.0)]
        runs += [(f"column_top{k}", sc, sec, share) for k, sc, sec, share
                 in inference_columnwise(test_s, bank_s, TOPKS)]

        for method, scores, infer_time, share in runs:
            roc, pr = evaluate(scores, y)
            f1, acc, preds = f1_acc_at_tnr95(scores, y)
            np.save(os.path.join(score_dir, f"scores_{name}_{method}.npy"),
                    scores.reshape(labels.shape))
            if SAVE_MASKS:
                save_mask(preds, labels.shape,
                          os.path.join(mask_dir, f"mask_{name}_{method}.png"))
            results.append({
                "scaler": name, "method": method, "roc_auc": roc, "pr_auc": pr,
                "f1_tnr95": f1, "accuracy_tnr95": acc,
                "exact_match": float(np.mean(np.isclose(scores, exact, rtol=1e-4))),
                "flagged_fraction": float(preds.mean()),
                "bank_checked": share, "infer_time_s": round(infer_time, 4)})
            print(results[-1])

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "knn_results.csv"), index=False)
    with open(os.path.join(OUT_DIR, "knn_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + df.to_string(index=False))