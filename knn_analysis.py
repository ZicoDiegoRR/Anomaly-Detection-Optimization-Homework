# -*- coding: utf-8 -*-
"""
Why does column-wise search match / beat exact 1-NN?
Run after the benchmark script (needs its saved scores/ and knn_results.csv).

Outputs (in <OUT_DIR>/analysis/):
  bootstrap_auc.csv        paired group-bootstrap of ROC-AUC difference vs exact
  exact_knn_reference.csv  exact k-NN (k=1,2,3,5) vs column-wise, on a subset
  random_bank_control.csv  exact 1-NN on random bank subsets of matching size
  pair_flips.csv           (normal, anomaly) pairs fixed / broken vs exact
  diff_vs_score.csv/.png   approx-exact difference as a function of exact score

Requirements: numpy, scikit-learn, pandas, matplotlib,
              tqdm (optional), threadpoolctl (optional)
"""
import importlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed   # NEW
from contextlib import nullcontext                                 # NEW
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:                                                               # NEW
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


class _NoBar:                                       # used if tqdm is missing
    def __init__(self, iterable=None, **kw):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def update(self, n=1):
        pass

    def set_postfix(self, **kw):
        pass

    def close(self):
        pass


def bar(iterable=None, **kw):
    return (tqdm if tqdm is not None else _NoBar)(iterable, **kw)


BENCH_MODULE = "main_knn_experiment"      # <- your main script's filename, no .py
bench = importlib.import_module(BENCH_MODULE)

OUT_DIR = bench.OUT_DIR
ANALYSIS_DIR = os.path.join(OUT_DIR, "analysis")
SCALER = "None"
KS = range(3, 100)  # column-wise top-k values to analyse
SEED = 0

# NEW: worker threads for the exact k-NN and bootstrap stages only
N_WORKERS = getattr(bench, "N_THREADS", None) or os.cpu_count() or 1
BOOT_WORKERS = N_WORKERS    # each bootstrap task holds a few hundred MB

GROUPING = "rows"                   # "rows": each row of labels = one image
BLOCK = (50, 50)                    # tile size if GROUPING == "blocks" (2D labels)
N_BOOT = 500
N_BINS = 10000                      # histogram bins for the fast AUC bootstrap

SUBSET_GROUPS = 100                 # groups used for the exact k-NN / control runs
KNN_KS = [1, 2, 3, 5]
RANDOM_BANK_REPEATS = 3
PAIR_A, PAIR_N = 4000, 20000        # sampled anomalies / normals for flip counts
PAIR_CHUNK = 250                    # anomalies per block in the flip counts
KNN_BUDGET = 1e8                    # total distance-matrix entries in flight (~800 MB)


# ------------------------------------------------------------ threading
def pmap(fn, items, desc, unit="task", workers=None):               # NEW
    """Ordered parallel map over `items` with a tqdm bar.
    numpy (BLAS, sort, partition) and sklearn release the GIL, so plain
    threads scale. BLAS is limited to 1 thread inside the pool to avoid
    oversubscription (workers x BLAS threads)."""
    items = list(items)
    workers = min(workers or N_WORKERS, max(len(items), 1))
    pbar = bar(total=len(items), desc=desc, unit=unit)
    out = [None] * len(items)
    limit = (threadpool_limits(limits=1, user_api="blas")
             if (threadpool_limits and workers > 1) else nullcontext())
    with limit, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for f in as_completed(futs):
            out[futs[f]] = f.result()                # re-raises worker errors
            pbar.update(1)
    pbar.close()
    return out


# ----------------------------------------------------------------- loading
def load_inputs():
    labels = np.load(bench.LABELS_PATH)
    bank = np.load(bench.BANK_PATH).astype(np.float32)
    test = np.load(bench.FEATURES_PATH).astype(np.float32)
    if bank.shape[1] != test.shape[1]:
        bank = bank.T
    return labels, bank, test


def load_scores(method):
    path = os.path.join(OUT_DIR, "scores", f"scores_{SCALER}_{method}.npy")
    return np.load(path).ravel().astype(np.float64)


def group_ids(shape):
    if GROUPING == "rows":
        ids = np.repeat(np.arange(shape[0]), int(np.prod(shape[1:])))
    else:
        rr, cc = np.indices(shape)
        ncol = -(-shape[1] // BLOCK[1])
        ids = ((rr // BLOCK[0]) * ncol + cc // BLOCK[1]).ravel()
    return np.unique(ids, return_inverse=True)[1]


# ------------------------------------------- 1. paired bootstrap of ROC-AUC
# Scores are binned into quantile bins and counted per group once, so every
# bootstrap resample is one small matrix product instead of a 900k-point sort.
def make_hists(s, y, g, G):
    edges = np.unique(np.quantile(s, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    nb_ = len(edges) + 1
    key = g * nb_ + np.searchsorted(edges, s)
    pos = np.bincount(key[y == 1], minlength=G * nb_).reshape(G, nb_)
    neg = np.bincount(key[y == 0], minlength=G * nb_).reshape(G, nb_)
    return pos.astype(np.float32), neg.astype(np.float32)


def auc_from(C, pos, neg):
    P = (C @ pos).astype(np.float64)
    N = (C @ neg).astype(np.float64)
    below = np.cumsum(N, axis=1) - N                   # negatives strictly lower
    return (P * (below + 0.5 * N)).sum(1) / (P.sum(1) * N.sum(1))


def run_bootstrap(y, g, G, exact, rng):
    idx = rng.integers(0, G, size=(N_BOOT, G))         # resample whole groups
    C = np.stack([np.bincount(r, minlength=G)
                  for r in bar(idx, desc="  Resample counts", unit="boot")
                  ]).astype(np.float32)
    ones = np.ones((1, G), np.float32)
    pe, ne = make_hists(exact, y, g, G)
    ex_obs, ex_boot = auc_from(ones, pe, ne)[0], auc_from(C, pe, ne)

    def one_k(k):                                      # NEW: one task per k
        ap = load_scores(f"column_top{k}")
        pa, na = make_hists(ap, y, g, G)
        ap_obs, ap_boot = auc_from(ones, pa, na)[0], auc_from(C, pa, na)
        delta = ap_boot - ex_boot
        return {"k": k, "auc_exact": ex_obs, "auc_column": ap_obs,
                "delta": ap_obs - ex_obs,
                "ci95_lo": np.percentile(delta, 2.5),
                "ci95_hi": np.percentile(delta, 97.5),
                "frac_boot_delta_le_0": float(np.mean(delta <= 0))}

    rows = pmap(one_k, KS, "  Bootstrap AUC", "k", workers=BOOT_WORKERS)   # NEW
    return pd.DataFrame(rows)


# ------------------------- 2./3. exact k-NN reference + random-bank control
def knn_dists(q, bank, kmax, desc=None, workers=1):
    """Exact k smallest distances. Centred float64 BLAS: the scores span only
    ~0.01, so float32 ||a||^2+||b||^2-2ab would drown in cancellation.
    With workers > 1 the queries are split into blocks processed by a thread
    pool (np.partition / np.sort are single-threaded, so this scales better
    than relying on BLAS threads alone). `desc` shows a per-block bar."""
    mu = bank.mean(0, dtype=np.float64)
    B = bank.astype(np.float64) - mu
    bn = (B ** 2).sum(1)
    out = np.empty((len(q), kmax))
    chunk = max(1, int(KNN_BUDGET // len(B) // workers))   # memory split per worker
    starts = list(range(0, len(q), chunk))

    def block(s):                                          # NEW
        Q = q[s:s + chunk].astype(np.float64) - mu
        d2 = (Q ** 2).sum(1)[:, None] + bn[None, :] - 2.0 * (Q @ B.T)
        np.maximum(d2, 0, out=d2)
        part = np.partition(d2, kmax - 1, axis=1)[:, :kmax]
        out[s:s + chunk] = np.sqrt(np.sort(part, axis=1))  # disjoint slices

    if workers <= 1:
        for s in (bar(starts, desc=desc, unit="blk") if desc else starts):
            block(s)
    else:
        pmap(block, starts, desc or "  k-NN", "blk", workers=workers)
    return out


def run_exact_knn_and_controls(y, g, G, bank, test_s, rng):
    chosen = rng.choice(G, size=min(SUBSET_GROUPS, G), replace=False)
    sub = np.flatnonzero(np.isin(g, chosen))
    ys, qs = y[sub], test_s[sub]
    print(f"subset: {len(sub)} points, {ys.mean():.3%} anomalous")

    t0 = perf_counter()
    D = knn_dists(qs, bank, max(KNN_KS), desc="  Exact k-NN (subset)",
                  workers=N_WORKERS)                                   # CHANGED
    blas_time = perf_counter() - t0
    print(f"exact BLAS float64 ({N_WORKERS} threads): {blas_time:.1f}s for "
          f"{len(sub)} points "
          f"(~{blas_time / len(sub) * len(y):.0f}s extrapolated to all points)")

    rows = []
    for k in KNN_KS:
        rows.append({"method": f"exact_{k}nn_kth", "auc": roc_auc_score(ys, D[:, k - 1])})
        if k > 1:
            rows.append({"method": f"exact_{k}nn_mean",
                         "auc": roc_auc_score(ys, D[:, :k].mean(1))})
    col_auc = {}                                       # single thread, cheap
    for k in bar(KS, desc="  AUC on subset", unit="k"):
        col_auc[k] = roc_auc_score(ys, load_scores(f"column_top{k}")[sub])
        rows.append({"method": f"column_top{k}", "auc": col_auc[k]})
    ref = pd.DataFrame(rows)
    ref.attrs["blas_time"] = blas_time

    res = pd.read_csv(os.path.join(OUT_DIR, "knn_results.csv"), keep_default_na=False)
    res = res[res["scaler"] == SCALER].set_index("method")

    # NEW: draw all random banks up front in the main thread (reproducible
    # regardless of thread scheduling), then run the (k, repeat) jobs in parallel
    jobs, sizes = [], {}
    for k in KS:
        share = float(res.loc[f"column_top{k}", "bank_checked"])
        sizes[k] = int(np.clip(round(share * len(bank)), 1, len(bank)))
        for _ in range(RANDOM_BANK_REPEATS):
            jobs.append((k, rng.choice(len(bank), sizes[k], replace=False)))

    def run_job(job):
        _, ids = job
        return roc_auc_score(ys, knn_dists(qs, bank[ids], 1)[:, 0])

    job_auc = pmap(run_job, jobs, "  Random-bank control", "run")
    ctrl = []
    for k in KS:
        aucs = [a for (kk, _), a in zip(jobs, job_auc) if kk == k]
        ctrl.append({"k": k, "bank_vectors": sizes[k],
                     "auc_random_bank_mean": np.mean(aucs),
                     "auc_random_bank_std": np.std(aucs),
                     "auc_column_wise": col_auc[k],
                     "auc_exact_1nn": roc_auc_score(ys, D[:, 0])})
    return ref, pd.DataFrame(ctrl)


# -------------------------------------------------- 4. pair order flips
# (single-threaded again)
def flip_counts(rng, y, exact):
    ia = rng.choice(np.flatnonzero(y == 1), PAIR_A, replace=False)
    inn = rng.choice(np.flatnonzero(y == 0), PAIR_N, replace=False)
    rows = []
    n_chunks = -(-PAIR_A // PAIR_CHUNK)
    pbar = bar(total=len(KS) * n_chunks, desc="  Pair flips", unit="blk")
    for k in KS:
        pbar.set_postfix(k=k)
        ap = load_scores(f"column_top{k}")
        ae, ne, aa, na = exact[ia], exact[inn], ap[ia], ap[inn]
        fixed = broken = 0
        for s in range(0, PAIR_A, PAIR_CHUNK):
            e, a = ae[s:s + PAIR_CHUNK, None], aa[s:s + PAIR_CHUNK, None]
            fixed += np.count_nonzero((e < ne[None]) & (a > na[None]))
            broken += np.count_nonzero((e > ne[None]) & (a < na[None]))
            pbar.update(1)
        total = PAIR_A * PAIR_N
        rows.append({"k": k, "pairs": total, "fixed": fixed, "broken": broken,
                     "fixed_per_broken": fixed / max(broken, 1),
                     "net_auc_change": (fixed - broken) / total})
    pbar.close()
    return pd.DataFrame(rows)


# ------------------------------------ 5. difference as a function of score
# (single-threaded again)
def diff_vs_score(y, exact, ks=(3, 12, 50), nbins=20):
    edges = np.quantile(exact, np.linspace(0, 1, nbins + 1))
    bins = np.clip(np.searchsorted(edges, exact, side="right") - 1, 0, nbins - 1)
    safe = np.maximum(exact, 1e-12)
    rows = []
    for k in bar(ks, desc="  Diff vs score", unit="k"):
        ap = load_scores(f"column_top{k}")
        d = ap - exact
        for cls, cname in ((0, "normal"), (1, "anomaly")):
            for b in range(nbins):
                m = (bins == b) & (y == cls)
                if m.sum() < 20:
                    continue
                rows.append({"k": k, "class": cname, "bin": b, "n": int(m.sum()),
                             "mean_exact_score": exact[m].mean(),
                             "mean_diff": d[m].mean(),
                             "mean_ratio": (ap[m] / safe[m]).mean()})
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for k, c in zip(ks, ("tab:blue", "tab:orange", "tab:green")):
        for cname, ls in (("normal", "-"), ("anomaly", "--")):
            s = df[(df["k"] == k) & (df["class"] == cname)]
            for ax, col in zip(axes, ("mean_diff", "mean_ratio")):
                ax.plot(s["mean_exact_score"], s[col], ls, color=c,
                        marker=".", label=f"k={k}, {cname}")
    axes[0].set_ylabel("mean (approx - exact)")
    axes[1].set_ylabel("mean (approx / exact)")
    for ax in axes:
        ax.set_xlabel("exact 1-NN score (quantile-bin mean)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Approximation error vs. exact score, per class")
    fig.tight_layout()
    fig.savefig(os.path.join(ANALYSIS_DIR, "diff_vs_score.png"), dpi=200)
    plt.close(fig)
    return df


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    print(f"Using {N_WORKERS} threads for exact k-NN, {BOOT_WORKERS} for the bootstrap"
          + ("" if threadpool_limits else
             " (install threadpoolctl to avoid BLAS oversubscription)"))
    labels, bank, test = load_inputs()
    y = labels.ravel().astype(int)
    g = group_ids(labels.shape)
    G = int(g.max()) + 1
    print(f"{len(y)} points in {G} groups ({GROUPING})")
    exact = load_scores("exact")

    def save(df, name):
        df.to_csv(os.path.join(ANALYSIS_DIR, name), index=False)
        print(f"\n--- {name} ---\n{df.to_string(index=False)}\n")

    print("[1/4] Group bootstrap of ROC-AUC")
    save(run_bootstrap(y, g, G, exact, rng), "bootstrap_auc.csv")
    print("[2/4] Pair order flips")
    save(flip_counts(rng, y, exact), "pair_flips.csv")
    print("[3/4] Difference vs. score")
    save(diff_vs_score(y, exact), "diff_vs_score.csv")

    print("[4/4] Exact k-NN reference and random-bank control")
    bank_s, test_s = bench.apply_scaler(SCALER, bank, test)
    ref, ctrl = run_exact_knn_and_controls(y, g, G, bank_s, test_s, rng)
    save(ref, "exact_knn_reference.csv")
    save(ctrl, "random_bank_control.csv")