"""Plot column-wise top-k results against the exact-search baseline."""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = "benchmark_results_knn_only_100"


def split(base):
    """Overall / normal / anomaly versions of a summary column."""
    return [(base, "All points"),
            (f"{base}_normal", "Normal"),
            (f"{base}_anomaly", "Anomaly")]


def panel(title, series, scale="linear", best=None, exact=False, ref=None):
    return dict(title=title, series=series, scale=scale, best=best,
                exact=exact, ref=ref)


# Figure 1: original panels, plus the true anomaly fraction as a reference
# line and the new retrieval-accuracy panel in the previously empty slot.
MAIN_PANELS = [
    panel("Runtime (s)", [("infer_time_s", "Column-wise")], "log", "min", True),
    panel("Share of bank searched", [("bank_checked", "Column-wise")],
          "log", "min", True),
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
           ("nn_index_accuracy", "Same bank index as exact")], best="max"),
]

# Figure 2: how far the approximation is from the exact 1-NN baseline.
# "All points" is the marked-best series; the exact baseline is 0 by
# construction, so no baseline line is drawn.
ERROR_PANELS = [
    panel("Miss rate (distance differs from exact)", split("miss_rate"),
          best="min"),
    panel("Mean score difference, all points", split("mean_score_diff_all"),
          best="min"),
    panel("Mean score difference, missed points only",
          split("mean_score_diff_missed"), best="min"),
    panel("Mean distance difference, all points",
          split("mean_distance_diff_all"), best="min"),
    panel("Mean distance difference, missed points only",
          split("mean_distance_diff_missed"), best="min"),
]


def draw(col, exact, panels, suptitle, path, ncols=2):
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows),
                             sharex=True, squeeze=False)
    flat = axes.ravel()
    for ax in flat[len(panels):]:
        ax.set_visible(False)

    for ax, p in zip(flat, panels):
        series = [(k, lab) for k, lab in p["series"] if k in col.columns]
        if not series:
            ax.set_visible(False)
            continue
        multi = len(series) > 1
        for key, lab in series:
            ax.plot(col["k"], col[key], marker=".", label=lab)

        first = series[0][0]
        if p["exact"] and not multi:
            ax.axhline(exact[first], color="red", linestyle="--",
                       label=f"Exact ({exact[first]:.4g})")
        if p["ref"] and p["ref"][0] in col.columns:
            ref_key, ref_lab = p["ref"]
            ref_val = col[ref_key].iloc[0]
            ax.axhline(ref_val, color="green", linestyle=":",
                       label=f"{ref_lab} ({ref_val:.4g})")

        if p["best"] and col[first].notna().any():
            i = col[first].idxmin() if p["best"] == "min" else col[first].idxmax()
            x, y = col.loc[i, "k"], col.loc[i, first]
            ax.plot(x, y, "*", color="black", markersize=12, zorder=3)
            right = x > (col["k"].min() + col["k"].max()) / 2
            ax.annotate(f"best: {y:.4g} (k={x})", (x, y),
                        xytext=(-8 if right else 8,
                                10 if p["best"] == "min" else -14),
                        textcoords="offset points",
                        ha="right" if right else "left", fontsize=9,
                        bbox=dict(fc="white", ec="gray", alpha=0.8))

        ax.margins(y=0.15)
        if p["scale"] == "log":
            ax.set_yscale("log")
        ax.set_title(p["title"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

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
    col["k"] = col["method"].str.replace("column_top", "").astype(int)
    col = col.sort_values("k")

    draw(col, exact, MAIN_PANELS,
         f"Column-wise vs exact 1-NN (scaler: {scaler})",
         os.path.join(OUT_DIR, f"plot_{scaler}.png"))
    draw(col, exact, ERROR_PANELS,
         f"Approximation error vs exact 1-NN (scaler: {scaler})",
         os.path.join(OUT_DIR, f"plot_{scaler}_approx_error.png"))