# -*- coding: utf-8 -*-
"""
Multi-model, multi-scaler unsupervised anomaly detection benchmark
(Baseline: Numba multithreaded Deep k-NN + Isolation Forest, One-Class SVM, LOF).

Fits strictly on `memory_bank`, scores `features_test`, evaluates ROC-AUC, PR-AUC,
F1@TNR95, Acc@TNR95, fit/inference runtime, and theoretical time complexity, and
saves all results to CSV, JSON, and PNG masks.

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
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (auc, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM

try:
    from tqdm import tqdm
except ImportError:          # fallback if tqdm is not installed
    tqdm = None

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
N_THREADS = 8                # None = use all cores, or set e.g. 8
CHUNK_SIZE = 2000            # points per parallel batch (progress updates per chunk)
SHOW_IDS = False             # True = print index range of each finished chunk
RANDOM_STATE = 42

LABELS_PATH = "AgriFood_labels.npy"
BANK_PATH = "our_AgriFood_memory_bank.npy"
FEATURES_PATH = "our_AgriFoodall_features.npy"

OUT_DIR = "benchmark_results_multimodel"
SAVE_MASKS = True            # True = save binary anomaly mask PNGs when labels are 2D/3D
SHOW_PLOTS = False           # True = display mask windows interactively

# Theoretical time complexity reference (N = n_train/bank, M = n_test, D = n_features,
# T = n_estimators, S = max_samples)
TIME_COMPLEXITY = {
    "Deep_kNN (baseline)": "Train: O(1) | Infer: O(M * N * D)",
    "IsolationForest":     "Train: O(T * S * log(S)) | Infer: O(M * T * log(S))",
    "OneClassSVM":         "Train: O(N^2 * D) to O(N^3 * D) | Infer: O(M * n_sv * D)",
    "LOF":                 "Train: O(N * D * log(N)) | Infer: O(M * D * log(N))",
}


# ----------------------------------------------------------------------
# Numba kernel (Baseline Deep k-NN)
# ----------------------------------------------------------------------
@njit(parallel=True, fastmath=True, cache=True)
def _min_dist_numba(test, bank):
    """For each test vector, Euclidean distance to its nearest neighbour in bank.
    test: (N, D) float32, bank: (M, D) float32, both C-contiguous."""
    n, d = test.shape
    m = bank.shape[0]
    out = np.empty(n, dtype=np.float32)
    BIG = np.float32(3.0e38)         # finite on purpose: fastmath assumes no inf
    BLOCK = 32

    for i in prange(n):              # test samples are spread across threads
        best = BIG                   # best *squared* distance so far
        for j in range(m):
            s = np.float32(0.0)
            k = 0
            while k < d:
                end = min(k + BLOCK, d)
                for kk in range(k, end):
                    diff = test[i, kk] - bank[j, kk]
                    s += diff * diff
                if s >= best:        # early abandon: candidate can't win
                    break
                k = end
            if s < best:
                best = s
        out[i] = np.sqrt(best)
    return out


def inference_deep_knn(features_test, memory_bank, n_threads=None,
                       chunk_size=2000, show_ids=False):
    """Deep k-NN inference (baseline). Returns (flat_scores, elapsed_seconds)."""
    if n_threads is not None:
        nb.set_num_threads(n_threads)

    test = np.ascontiguousarray(features_test, dtype=np.float32)
    bank = np.ascontiguousarray(memory_bank, dtype=np.float32)
    n = test.shape[0]

    # Warm-up so JIT compile time isn't counted in the timing
    _min_dist_numba(test[:2], bank[:2])

    scores = np.empty(n, dtype=np.float32)
    start = perf_counter()

    pbar = tqdm(total=n, unit="pt", desc="  Deep k-NN") if tqdm else None
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        scores[s:e] = _min_dist_numba(test[s:e], bank)

        if pbar is not None:
            pbar.update(e - s)
        else:
            print(f"    {e}/{n} done ({100 * e / n:.1f}%)")

        if show_ids:
            msg = f"    evaluated points {s} to {e - 1}"
            tqdm.write(msg) if pbar is not None else print(msg)
    if pbar is not None:
        pbar.close()

    elapsed = perf_counter() - start
    return scores, elapsed


# ----------------------------------------------------------------------
# Scaling / Transformation helpers
# ----------------------------------------------------------------------
def signed_log1p_transform(bank, test):
    """Safe log1p transform that handles negative values (common in neural features).
    Uses sign(x) * log1p(|x|) when negative values exist; standard log1p otherwise."""
    if bank.min() < 0 or test.min() < 0:
        return (
            np.sign(bank) * np.log1p(np.abs(bank)),
            np.sign(test) * np.log1p(np.abs(test)),
        )
    return np.log1p(bank), np.log1p(test)


def apply_scaler(scaler_name, bank, test):
    """Fit scaler strictly on `bank` (training data) and transform both sets."""
    if scaler_name == "StandardScaler":
        scaler = StandardScaler()
        return scaler.fit_transform(bank), scaler.transform(test)
    if scaler_name == "MinMaxScaler":
        scaler = MinMaxScaler()
        return scaler.fit_transform(bank), scaler.transform(test)
    if scaler_name == "RobustScaler":
        scaler = RobustScaler()
        return scaler.fit_transform(bank), scaler.transform(test)
    if scaler_name == "LogTransform":
        return signed_log1p_transform(bank, test)
    if scaler_name == "None":
        return bank, test
    raise ValueError(f"Unknown scaler: {scaler_name}")


# ----------------------------------------------------------------------
# Model runner (all models fit on memory_bank; higher score = more anomalous)
# ----------------------------------------------------------------------
def run_model(model_name, bank_s, test_s, n_threads=None, chunk_size=2000, show_ids=False):
    """Fit on `bank_s` and score `test_s`. Returns (scores, fit_time_s, infer_time_s)."""
    if model_name == "Deep_kNN (baseline)":
        t_fit = 0.0  # memory-based, no explicit training phase
        scores, t_infer = inference_deep_knn(
            test_s, bank_s, n_threads=n_threads, chunk_size=chunk_size, show_ids=show_ids
        )
        return scores, t_fit, t_infer

    if model_name == "IsolationForest":
        model = IsolationForest(
            n_estimators=100,
            max_samples="auto",
            random_state=RANDOM_STATE,
            n_jobs=n_threads if n_threads is not None else -1,
        )
        t0 = perf_counter()
        model.fit(bank_s)
        t_fit = perf_counter() - t0

        t1 = perf_counter()
        # Negate score_samples so higher value = more anomalous
        scores = -model.score_samples(test_s)
        t_infer = perf_counter() - t1
        return scores, t_fit, t_infer

    if model_name == "OneClassSVM":
        model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
        t0 = perf_counter()
        model.fit(bank_s)
        t_fit = perf_counter() - t0

        t1 = perf_counter()
        scores = -model.decision_function(test_s)
        t_infer = perf_counter() - t1
        return scores, t_fit, t_infer

    if model_name == "LOF":
        # novelty=True is required to fit on memory_bank and score unseen test points
        model = LocalOutlierFactor(
            n_neighbors=20,
            metric="euclidean",
            novelty=True,
            n_jobs=n_threads if n_threads is not None else -1,
        )
        t0 = perf_counter()
        model.fit(bank_s)
        t_fit = perf_counter() - t0

        t1 = perf_counter()
        scores = -model.decision_function(test_s)
        t_infer = perf_counter() - t1
        return scores, t_fit, t_infer

    raise ValueError(f"Unknown model: {model_name}")


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
def evaluate(scores, labels):
    """Compute ROC-AUC and PR-AUC with full curve data."""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel()
    roc_auc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)
    return (
        float(roc_auc),
        float(pr_auc),
        fpr.tolist(),
        tpr.tolist(),
        precision.tolist(),
        recall.tolist(),
    )


def f1_acc_at_tnr95(scores, labels, tnr=0.95, mask_path=None, map_shape=None, show_plot=False):
    """F1-score and accuracy at the operating point where TNR = tnr.
    Optionally saves the predicted binary mask. Returns (f1, acc)."""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel()
    if map_shape is None:
        map_shape = labels.shape

    fpr, _, thresholds = roc_curve(labels, scores)
    ok = fpr <= (1.0 - tnr)
    idx = int(np.where(ok)[0][-1]) if ok.any() else 0
    thresh = thresholds[idx]

    preds = (scores >= thresh).astype(int)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    if mask_path is not None:
        mask = preds.reshape(map_shape)
        if mask.ndim == 3:        # stack of images: show the first one
            mask = mask[0]
        if mask.ndim == 2:        # only draw image if labels are 2D
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(mask, cmap="gray")
            ax.axis("off")
            fig.savefig(mask_path, dpi=300, bbox_inches="tight")
            if show_plot:
                plt.show()
            plt.close(fig)

    return float(f1), float(acc)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    mask_dir = os.path.join(OUT_DIR, "masks")
    if SAVE_MASKS:
        os.makedirs(mask_dir, exist_ok=True)

    labels = np.load(LABELS_PATH)
    memory_bank = np.load(BANK_PATH)
    features_test = np.load(FEATURES_PATH)

    print("label size:", labels.shape)
    print("memory bank size:", memory_bank.shape)
    print("feature_test size:", features_test.shape)

    # Align memory_bank to (M, D) matching features_test (N, D)
    if memory_bank.shape[1] != features_test.shape[1]:
        if memory_bank.shape[0] == features_test.shape[1]:
            memory_bank = memory_bank.T
        else:
            raise ValueError(
                f"Feature dim mismatch: {memory_bank.shape} vs {features_test.shape}"
            )

    if features_test.shape[0] != labels.size:
        raise ValueError(
            f"features_test ({features_test.shape[0]}) and labels ({labels.size}) "
            "have different sizes; they must match 1:1."
        )

    scalers = ["None", "StandardScaler", "MinMaxScaler", "RobustScaler", "LogTransform"]
    models = ["Deep_kNN (baseline)", "IsolationForest", "LOF"]

    results = []
    for scaler_name in scalers:
        print(f"\n==================== Scaler: {scaler_name} ====================")
        bank_s, test_s = apply_scaler(
            scaler_name,
            np.asarray(memory_bank, dtype=np.float32),
            np.asarray(features_test, dtype=np.float32),
        )
        bank_s = np.ascontiguousarray(bank_s, dtype=np.float32)
        test_s = np.ascontiguousarray(test_s, dtype=np.float32)

        for model_name in models:
            print(f"\n--- Running {model_name} with {scaler_name} ---")
            scores, fit_time, infer_time = run_model(
                model_name,
                bank_s,
                test_s,
                n_threads=N_THREADS,
                chunk_size=CHUNK_SIZE,
                show_ids=SHOW_IDS,
            )
            total_time = fit_time + infer_time

            score_map = np.asarray(scores).reshape(labels.shape)
            roc_auc, pr_auc, _, _, _, _ = evaluate(score_map, labels)

            safe_model = model_name.replace(" ", "_").replace("(", "").replace(")", "")
            mask_path = (
                os.path.join(mask_dir, f"mask_{scaler_name}_{safe_model}.png")
                if SAVE_MASKS
                else None
            )
            f1_tnr95, acc_tnr95 = f1_acc_at_tnr95(
                score_map,
                labels,
                mask_path=mask_path,
                map_shape=labels.shape,
                show_plot=SHOW_PLOTS,
            )

            row = {
                "scaler": scaler_name,
                "model": model_name,
                "roc_auc": round(roc_auc, 6),
                "pr_auc": round(pr_auc, 6),
                "f1_tnr95": round(f1_tnr95, 6),
                "accuracy_tnr95": round(acc_tnr95, 6),
                "fit_time_s": round(fit_time, 4),
                "infer_time_s": round(infer_time, 4),
                "total_time_s": round(total_time, 4),
                "time_complexity": TIME_COMPLEXITY[model_name],
            }
            results.append(row)

            print(
                f"  ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | "
                f"F1@TNR95: {f1_tnr95:.4f} | Acc@TNR95: {acc_tnr95:.4f} | "
                f"fit: {fit_time:.2f}s | infer: {infer_time:.2f}s | "
                f"complexity: {TIME_COMPLEXITY[model_name]}"
            )

    # Save summary table to CSV and JSON
    df_results = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, "results_summary.csv")
    json_path = os.path.join(OUT_DIR, "results_summary.json")

    df_results.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n==================== FINAL SUMMARY ====================")
    print(df_results.to_string(index=False))
    print(f"\nSaved results to:\n  - {csv_path}\n  - {json_path}")
    if SAVE_MASKS:
        print(f"  - {mask_dir}/")
