"""Plot column-wise top-k results against the exact-search baseline."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = "benchmark_results_knn_only_100"
PANELS = [("infer_time_s", "Runtime (s)", True),
          ("bank_checked", "Share of bank searched", True),
          ("roc_auc", "ROC-AUC", False),
          ("pr_auc", "PR-AUC", False),
          ("accuracy_tnr95", "Accuracy @ TNR95", False),
          ("f1_tnr95", "F1-score @ TNR95", False),
          ("flagged_fraction", "Flagged Anomaly Fraction", None)]

df = pd.read_csv(os.path.join(OUT_DIR, "knn_results.csv"), keep_default_na=False)

for scaler, group in df.groupby("scaler"):
    exact = group[group["method"] == "exact"].iloc[0]
    col = group[group["method"] != "exact"].copy()
    col["k"] = col["method"].str.replace("column_top", "").astype(int)
    col = col.sort_values("k")

    fig, axes = plt.subplots(4, 2, figsize=(12, 16), sharex=True)
    axes[3][1].set_visible(False)
    
    for ax, (key, title, log) in zip(axes.ravel(), PANELS):
        ax.plot(col["k"], col[key], marker=".", label="Column-wise")
        ax.axhline(exact[key], color="red", linestyle="--",
                   label=f"Exact ({exact[key]:.4g})")

        if log is not None:
            # lowest is best for the two cost panels, highest for the metrics
            i = col[key].idxmin() if log else col[key].idxmax()
            x, y = col.loc[i, "k"], col.loc[i, key]
            ax.plot(x, y, "*", color="black", markersize=12, zorder=3)
            right = x > (col["k"].min() + col["k"].max()) / 2
            ax.annotate(f"best: {y:.4g} (k={x})", (x, y),
                        xytext=(-8 if right else 8, 10 if log else -14),
                        textcoords="offset points", ha="right" if right else "left",
                        fontsize=9, bbox=dict(fc="white", ec="gray", alpha=0.8))
        ax.margins(y=0.15)
        if log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    for ax in axes[-1]:
        ax.set_xlabel("top-k per column")

    fig.suptitle(f"Column-wise vs exact 1-NN (scaler: {scaler})")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"plot_{scaler}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)