"""Window-averaged RMSE and paired t-tests across datasets.

Run from the project folder, after run_dataset.py has written results_window_horizon/results_comparison.csv:
    python window_average_stats.py

What it does
1. For every dataset, horizon and method, averages the RMSE over the four input windows
   (N = 8, 16, 32, 64) and takes the standard deviation over those four values.
   CV and RAG do not use a window, so their four values are equal and their SD is 0.
2. Plots average RMSE against the horizon, one panel per dataset, with +/- 1 SD error bars.
3. For each horizon, compares pairs of methods with a paired t-test in which each pair is one
   dataset (scipy.stats.ttest_rel). Significant = p < 0.05. H = 50 is left out: only Univ1 and
   Univ3 reach it, so the test would rest on two pairs.
The person-level bootstrap in run_dataset.py is unchanged; this is a second, coarser check.

Outputs (in results_window_horizon/)
    avg_rmse_over_windows.csv   mean and SD of RMSE over the windows, per dataset x horizon x method
    paired_ttest_results.csv    one row per horizon x pair of methods
    figures/fig3_avg_rmse_all_datasets.png
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

OUT = "results_window_horizon"
MAX_H = 35  # largest horizon tested (H = 50 has only two datasets)

NETS = ["RNN (motion only)", "LSTM (motion only)", "RNN (motion + social)", "LSTM (motion + social)"]
PAIRS = ([("RNN (motion only)", "LSTM (motion only)"),
          ("RNN (motion + social)", "LSTM (motion + social)"),
          ("RNN (motion only)", "RNN (motion + social)"),
          ("LSTM (motion only)", "LSTM (motion + social)"),
          ("RNN (motion only)", "LSTM (motion + social)"),
          ("LSTM (motion only)", "RNN (motion + social)")]
         + [(n, "Constant velocity") for n in NETS]
         + [(n, "RAG") for n in NETS]
         + [("RAG", "Constant velocity")])

STYLE = [("LSTM (motion only)", "LSTM (motion only)", "#d55e00", "-", "o"),
         ("RNN (motion only)", "RNN (motion only)", "#0072b2", "-", "s"),
         ("LSTM (motion + social)", "LSTM (motion + social)", "#cc79a7", "--", "o"),
         ("RNN (motion + social)", "RNN (motion + social)", "#56b4e9", "--", "s"),
         ("RAG", "RAG-kNN", "#e69f00", "-", "^"),
         ("Constant velocity", "Constant velocity", "#555555", ":", "D")]
NAMES = {"eth": "ETH", "hotel": "Hotel", "univ1": "Univ1", "univ3": "Univ3", "zara1": "Zara1", "zara2": "Zara2"}


def main():
    res = pd.read_csv(os.path.join(OUT, "results_comparison.csv"))

    # 1. mean and SD of RMSE over the four windows
    avg = (res.groupby(["dataset", "horizon", "method"]).rmse_m
              .agg(mean_rmse="mean", sd_rmse="std", n_windows="count").reset_index())
    avg.round(4).to_csv(os.path.join(OUT, "avg_rmse_over_windows.csv"), index=False)

    # 2. plot
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axs = plt.subplots(2, 3, figsize=(17, 10), dpi=150)
    offsets = np.linspace(-1.0, 1.0, len(STYLE))  # small shift so error bars do not overlap
    for ax, ds in zip(axs.flat, NAMES):
        s = avg[avg.dataset == ds]
        for k, (m, label, color, ls, marker) in enumerate(STYLE):
            r = s[s.method == m].sort_values("horizon")
            ax.errorbar(r.horizon + offsets[k], r.mean_rmse, yerr=r.sd_rmse, color=color, ls=ls, lw=1.8,
                        marker=marker, ms=5, capsize=4, elinewidth=1.3, label=label)
        ax.set_title(NAMES[ds], fontweight="bold", color="#12263f")
        ax.set_xticks([5, 15, 25, 35, 50]); ax.set_xlim(0, 55)
        ax.set_xlabel("Prediction horizon H (steps; 1 step = 0.4 s)")
        ax.set_ylabel("Average RMSE over N = 8, 16, 32, 64 (m)")
        ax.grid(color="#e2e8f0"); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Average RMSE across the four input windows (N = 8, 16, 32, 64), with ±1 SD over windows",
                 fontweight="bold", color="#12263f", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(OUT, "figures", "fig3_avg_rmse_all_datasets.png"), bbox_inches="tight")
    plt.close(fig)

    # 3. paired t-test per horizon, datasets as pairs
    wide = avg.pivot_table(index=["dataset", "horizon"], columns="method", values="mean_rmse")
    rows = []
    for hzn, g in wide.groupby(level="horizon"):
        if hzn > MAX_H:
            continue
        for a, b in PAIRS:
            t, p = ttest_rel(g[a], g[b])
            rows.append(dict(horizon=hzn, n_datasets=len(g), method_A=a, method_B=b,
                             mean_A=g[a].mean(), mean_B=g[b].mean(), mean_diff_A_minus_B=(g[a] - g[b]).mean(),
                             A_lower_in=f"{(g[a] < g[b]).sum()}/{len(g)}", t=t, p=p,
                             significant="YES" if p < 0.05 else "NO"))
    tt = pd.DataFrame(rows)
    tt.round(4).to_csv(os.path.join(OUT, "paired_ttest_results.csv"), index=False)
    print(tt[["horizon", "n_datasets", "method_A", "method_B", "A_lower_in", "p", "significant"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
