"""Plot column-wise top-k results (nearest and mean-top-k scores) against the
exact-search baseline."""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = "benchmark_results_knn_only_100_mean"


def split(base):
    """Overall / normal / anomaly versions of a summary column."""
    return [(base, "All points"),
            (f"{base}_normal", "Normal"),
            (f"{base}_anomaly", "Anomaly")]


def panel(title, series, scale="linear", best=None, exact=False, ref=None,
          mean=True):
    # mean=False: the mean-top-k variant is not drawn in this panel
    return dict(title=title, series=series, scale=scale, best=best,
                exact=exact, ref=ref, mean=mean)


# Figure 1: original panels, plus the true anomaly fraction as a reference
# line and the retrieval-accuracy panel.
# Retrieval accuracy and bank share are identical for both variants (same
# candidates, same nearest row), so the mean variant is not drawn there.
MAIN_PANELS = [
    panel("Runtime (s)", [("infer_time_s", "Column-wise")], "log", "min", True),
    panel("Share of bank searched", [("bank_checked", "Column-wise")],
          "log", "min", True, mean=False),
    panel("ROC-AUC", [("roc_auc", "Column-wise")], best="max", exact=True),
    panel("PR-AUC", [("pr_auc", "Column-wise")], best="max", exact=True),
    panel("Accuracy @ TNR95", [("accuracy_tnr95", "Column-wise")],
          best="max", exact=True),
    panel("F1-score @ TNR95", [("f1_tnr95", "Column-wise")],
          best="max", exact=True),
    panel("Flagged Anomaly Fraction", [("flagged_fraction", "Column-wise")],
          exact=True, ref=("anomaly_fraction_true", "True anomaly fraction")),
    panel("Exact-NN retrieval accuracy",
          [("exact_match", "Same distance as exact"),
           ("nn_index_accuracy", "Same bank index as exact")],
          best="max", mean=False),
]

# Figure 2: how far the scores are from the exact 1-NN baseline.
# For the mean variant a "miss" is always true (the mean of k distances is
# not the nearest distance), so the miss-rate and missed-only panels show
# the nearest variant only. The "all points" difference panels include both;
# for the mean variant they measure the score shift, not retrieval error.
ERROR_PANELS = [
    panel("Miss rate (distance differs from exact)", split("miss_rate"),
          best="min", mean=False),
    panel("Mean score difference, all points", split("mean_score_diff_all"),
          best="min"),
    panel("Mean score difference, missed points only",
          split("mean_score_diff_missed"), best="min", mean=False),
    panel("Mean distance difference, all points",
          split("mean_distance_diff_all"), best="min"),
    panel("Mean distance difference, missed points only",
          split("mean_distance_diff_missed"), best="min", mean=False),
]


def draw(variants, exact, panels, suptitle, path, ncols=2):
    """variants: list of (name, dataframe sorted by k, linestyle)."""
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows),
                             sharex=True, squeeze=False)
    flat = axes.ravel()
    for ax in flat[len(panels):]:
        ax.set_visible(False)

    for ax, p in zip(flat, panels):
        ref_cols = variants[0][1].columns
        series = [(k, lab) for k, lab in p["series"] if k in ref_cols]
        if not series:
            ax.set_visible(False)
            continue
        multi = len(series) > 1
        used = [v for i, v in enumerate(variants) if i == 0 or p["mean"]]

        for vi, (vname, d, ls) in enumerate(used):
            if d.empty:
                continue
            for si, (key, lab) in enumerate(series):
                # one colour per series if several, else one per variant
                color = f"C{si if multi else vi}"
                label = f"{lab} ({vname})" if multi else vname
                ax.plot(d["k"], d[key], marker=".", ls=ls, color=color,
                        label=label)

            first = series[0][0]
            if p["best"] and d[first].notna().any():
                i = d[first].idxmin() if p["best"] == "min" else d[first].idxmax()
                x, y = d.loc[i, "k"], d.loc[i, first]
                ax.plot(x, y, "*", color="black", markersize=12, zorder=3)
                right = x > (d["k"].min() + d["k"].max()) / 2
                dy = 10 if vi == 0 else -16     # keep the two labels apart
                ax.annotate(f"best {vname}: {y:.4g} (k={x})", (x, y),
                            xytext=(-8 if right else 8, dy),
                            textcoords="offset points",
                            ha="right" if right else "left", fontsize=8,
                            bbox=dict(fc="white", ec="gray", alpha=0.8))

        first = series[0][0]
        if p["exact"] and not multi:
            ax.axhline(exact[first], color="red", linestyle="--",
                       label=f"Exact ({exact[first]:.4g})")
        base = variants[0][1]
        if p["ref"] and p["ref"][0] in base.columns:
            ref_key, ref_lab = p["ref"]
            ref_val = base[ref_key].iloc[0]
            ax.axhline(ref_val, color="green", linestyle=":",
                       label=f"{ref_lab} ({ref_val:.4g})")

        ax.margins(y=0.15)
        if p["scale"] == "log":
            ax.set_yscale("log")
        ax.set_title(p["title"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    for ax in flat:
        if ax.get_visible() and ax.get_subplotspec().is_last_row():
            ax.set_xlabel("top-k per column")
    # a hidden slot leaves the panel above it as the bottom visible one
    for ax in flat:
        if ax.get_visible():
            ax.tick_params(labelbottom=True)

    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


# keep_default_na=False so the scaler named "None" is not parsed as NaN
df = pd.read_csv(os.path.join(OUT_DIR, "knn_results.csv"), keep_default_na=False)
# ...which also leaves empty cells (e.g. no misses) as strings, so coerce
for c in df.columns.difference(["scaler", "method"]):
    df[c] = pd.to_numeric(df[c], errors="coerce")

for scaler, group in df.groupby("scaler"):
    exact = group[group["method"] == "exact"].iloc[0]
    col = group[group["method"] != "exact"].copy()
    col["is_mean"] = col["method"].str.endswith("_mean")
    col["k"] = col["method"].str.extract(r"column_top(\d+)")[0].astype(int)

    nearest = col[~col["is_mean"]].sort_values("k")
    mean_k = col[col["is_mean"]].sort_values("k")
    variants = [("nearest", nearest, "-"), ("mean top-k", mean_k, "--")]

    draw(variants, exact, MAIN_PANELS,
         f"Column-wise vs exact 1-NN (scaler: {scaler})",
         os.path.join(OUT_DIR, f"plot_{scaler}.png"))
    draw(variants, exact, ERROR_PANELS,
         f"Approximation error vs exact 1-NN (scaler: {scaler})",
         os.path.join(OUT_DIR, f"plot_{scaler}_approx_error.png"))