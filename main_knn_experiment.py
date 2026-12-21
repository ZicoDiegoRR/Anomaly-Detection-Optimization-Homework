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
OUT_DIR = "benchmark_results_knn_only_100_mean"
SAVE_MASKS = True            # binary mask PNGs when labels are 2D/3D
SCALERS = ["None"]
TOPKS = range(3, 100)       # candidates taken per column


@njit(parallel=True, fastmath=True, cache=True)
def _min_dist_numba(test, bank):
    """Euclidean distance + index of the nearest bank vector per test vector."""
    n, d = test.shape
    m = bank.shape[0]
    out = np.empty(n, dtype=np.float32)
    idx = np.empty(n, dtype=np.int64)                # NEW
    BIG = np.float32(3.0e38)     # finite on purpose: fastmath assumes no inf
    BLOCK = 32

    for i in prange(n):
        best = BIG               # best squared distance so far
        best_j = 0               # NEW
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
                best_j = j       # NEW
        out[i] = np.sqrt(best)
        idx[i] = best_j          # NEW
    return out, idx


def inference_deep_knn(test, bank):
    """Returns (scores, nn_indices, elapsed_seconds)."""
    if N_THREADS is not None:
        nb.set_num_threads(N_THREADS)
    _min_dist_numba(test[:2], bank[:2])      # JIT warm-up, not timed

    n = test.shape[0]
    scores = np.empty(n, dtype=np.float32)
    nn_idx = np.empty(n, dtype=np.int64)     # NEW
    start = perf_counter()
    pbar = tqdm(total=n, unit="pt", desc="  Deep k-NN") if tqdm else None
    for s in range(0, n, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, n)
        scores[s:e], nn_idx[s:e] = _min_dist_numba(test[s:e], bank)
        if pbar is not None:
            pbar.update(e - s)
    if pbar is not None:
        pbar.close()
    return scores, nn_idx, perf_counter() - start


@njit(parallel=True, cache=True)
def candidate_dist(test, bank, order, vals, k, agreement=False):
    """order[j] / vals[j]: bank row ids / values sorted by column j.
    agreement=False: score = distance to the nearest candidate (1-NN).
    agreement=True : score = mean distance to the min(k, #candidates)
                     nearest candidates found by the column-wise search."""
    n, d = test.shape
    m = bank.shape[0]
    kk = min(k, m) if agreement else 1          # size of the kept top list
    out = np.empty(n, dtype=np.float32)
    idx = np.empty(n, dtype=np.int64)
    count = np.empty(n, dtype=np.int64)
    for i in prange(n):
        seen = np.zeros(m, dtype=np.bool_)
        topd = np.full(kk, np.inf)              # kk smallest squared distances, ascending
        topi = np.full(kk, -1, dtype=np.int64)  # their bank rows
        c = 0
        for j in range(d):
            x = test[i, j]
            hi = np.searchsorted(vals[j], x)
            lo = hi - 1
            for _ in range(min(k, m)):          # walk outwards to the k closest values
                if hi >= m or (lo >= 0 and x - vals[j, lo] <= vals[j, hi] - x):
                    r = order[j, lo]
                    lo -= 1
                else:
                    r = order[j, hi]
                    hi += 1
                if not seen[r]:                 # each record is checked only once
                    seen[r] = True
                    c += 1
                    s = 0.0
                    for t in range(d):
                        diff = test[i, t] - bank[r, t]
                        s += diff * diff
                    if s < topd[kk - 1]:        # insert into the sorted top list
                        p = kk - 1
                        while p > 0 and topd[p - 1] > s:
                            topd[p] = topd[p - 1]
                            topi[p] = topi[p - 1]
                            p -= 1
                        topd[p] = s
                        topi[p] = r
        if agreement:
            tot = 0.0
            v = 0
            for q in range(kk):
                if topd[q] < np.inf:            # fewer than kk candidates is possible
                    tot += np.sqrt(topd[q])
                    v += 1
            out[i] = tot / v
        else:
            out[i] = np.sqrt(topd[0])
        idx[i] = topi[0]
        count[i] = c
    return out, idx, count


def inference_columnwise(test, bank, ks, agreement = False):
    """Yields (k, scores, nn_indices, seconds incl. sorting, share of bank checked)."""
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
        nn_idx = np.empty(n, dtype=np.int64)             # NEW
        count = np.empty(n, dtype=np.int64)
        start = perf_counter()
        for i in range(0, n, CHUNK_SIZE):
            e = min(i + CHUNK_SIZE, n)
            scores[i:e], nn_idx[i:e], count[i:e] = candidate_dist(
                test[i:e], bank, order, vals, k, agreement)
            if pbar is not None:
                pbar.update(e - i)
        sec = sort_time + perf_counter() - start
        yield k, scores, nn_idx, sec, float(count.mean() / len(bank))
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


def diff_stats(d, miss, group, scale, suffix):
    """Miss rate and mean differences (all points / missed points only)
    for the test points selected by the boolean mask `group`."""
    dg, mg = d[group], miss[group]
    n_miss = int(mg.sum())
    nan = float("nan")
    return {
        f"miss_rate{suffix}": float(mg.mean()) if mg.size else nan,
        f"mean_distance_diff_all{suffix}": float(dg.mean()) if dg.size else nan,
        f"mean_distance_diff_missed{suffix}": float(dg[mg].mean()) if n_miss else nan,
        f"mean_score_diff_all{suffix}": float(dg.mean() / scale) if dg.size else nan,
        f"mean_score_diff_missed{suffix}": float(dg[mg].mean() / scale) if n_miss else nan,
    }


if __name__ == "__main__":
    mask_dir = os.path.join(OUT_DIR, "masks")
    os.makedirs(mask_dir if SAVE_MASKS else OUT_DIR, exist_ok=True)
    score_dir = os.path.join(OUT_DIR, "scores")
    os.makedirs(score_dir, exist_ok=True)
    dist_diff_dir = os.path.join(OUT_DIR, "differences", "distance")
    score_diff_dir = os.path.join(OUT_DIR, "differences", "score")
    os.makedirs(dist_diff_dir, exist_ok=True)
    os.makedirs(score_diff_dir, exist_ok=True)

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
    anomaly_fraction = float(np.mean(y == 1))

    # NEW: point groups for the breakdown (all / normal / anomaly)
    groups = {"": np.ones(len(y), dtype=bool),
              "_normal": (y == 0),
              "_anomaly": (y == 1)}

    results = []
    for name in SCALERS:
        print(f"\n=== Scaler: {name} ===")
        bank_s, test_s = (np.ascontiguousarray(a, dtype=np.float32)
                          for a in apply_scaler(name, bank, test))
        exact, exact_idx, exact_time = inference_deep_knn(test_s, bank_s)
        runs = [("exact", exact, exact_idx, exact_time, 1.0)]
        runs += [(f"column_top{k}", sc, ix, sec, share) for k, sc, ix, sec, share
                 in inference_columnwise(test_s, bank_s, TOPKS)]
        runs += [(f"column_top{k}_mean", sc, ix, sec, share) for k, sc, ix, sec, share
                 in inference_columnwise(test_s, bank_s, TOPKS, True)]

        exact64 = exact.astype(np.float64)
        score_range = max(exact64.max() - exact64.min(), 1e-12)

        for method, scores, nn_idx, infer_time, share in runs:
            roc, pr = evaluate(scores, y)
            f1, acc, preds = f1_acc_at_tnr95(scores, y)
            np.save(os.path.join(score_dir, f"scores_{name}_{method}.npy"),
                    scores.reshape(labels.shape))
            if SAVE_MASKS:
                save_mask(preds, labels.shape,
                          os.path.join(mask_dir, f"mask_{name}_{method}.png"))

            d = scores.astype(np.float64) - exact64          # approx - exact
            # NEW: a miss = distance differs from the exact one (ties and
            # duplicate bank vectors are not counted as misses)
            miss = ~np.isclose(scores, exact, rtol=1e-4)

            if method != "exact":
                pd.DataFrame({"test_index": np.arange(len(d)),
                              "distance_diff": d,
                              "missed": miss.astype(np.int8)}).to_csv(
                    os.path.join(dist_diff_dir,
                                 f"distance_diff_{name}_{method}.csv"),
                    index=False, float_format="%.6g")
                pd.DataFrame({"test_index": np.arange(len(d)),
                              "score_diff": d / score_range,
                              "missed": miss.astype(np.int8)}).to_csv(
                    os.path.join(score_diff_dir,
                                 f"score_diff_{name}_{method}.csv"),
                    index=False, float_format="%.6g")

            row = {
                "scaler": name, "method": method, "roc_auc": roc, "pr_auc": pr,
                "f1_tnr95": f1, "accuracy_tnr95": acc,
                "anomaly_fraction_true": anomaly_fraction,
                "nn_index_accuracy": float(np.mean(nn_idx == exact_idx)),
                "exact_match": float(1.0 - miss.mean()),
            }
            # NEW: miss rate + mean diffs (all / missed), overall and per label
            for suffix, g in groups.items():
                row.update(diff_stats(d, miss, g, score_range, suffix))
            row.update({"flagged_fraction": float(preds.mean()),
                        "bank_checked": share,
                        "infer_time_s": round(infer_time, 4)})
            results.append(row)
            print(row)

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "knn_results.csv"), index=False)
    with open(os.path.join(OUT_DIR, "knn_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + df.to_string(index=False))