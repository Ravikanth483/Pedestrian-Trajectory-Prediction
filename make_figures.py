"""make_figures.py - every figure and diagram in the report, from the files run_dataset.py saved.

Predicting Pedestrian Positions Five Steps Ahead
MS in Data Science graduate project, University of Massachusetts Dartmouth (2026)
Author: Ravikanth Gurugubelli

Run from the repository root, after run_dataset.py has finished for all six datasets:
    python3 make_figures.py

Input (nothing is retrained or recomputed):
    results_h5/all_datasets_methods.csv        mean error, RMSE, K
    results_h5/all_datasets_comparisons.csv    gains and 95% intervals
    results_h5/<dataset>/ksweep.csv            RAG validation error for every K
    results_h5/<dataset>/predictions.csv       per-row predictions and errors
    results_h5/eth/features.csv, results_h5/zara2/features.csv   full paths (examples)
    results_h1/all_datasets_methods.csv        optional: next-step run (figure I)

Output (folder figures/):
    Diagram_1_pipeline.png       the pipeline (report Figure 1)
    Diagram_2_split.png          the person-level split
    Diagram_3_architecture.png   the network architecture
    A_mean_error.png        mean error at step 5, all methods and datasets
    B_rmse.png              RMSE at step 5
    C_gain_vs_cv.png        gain over constant velocity, 95% intervals
    D_gain_vs_rag.png       gain of each network over RAG, 95% intervals
    E_paired.png            social vs motion only, RNN vs LSTM, 95% intervals
    F_ksweep.png            RAG validation error against K
    G_still_vs_moving.png   error for people standing still vs moving
    H1_target_example.png   what the models predict (pedestrian 33, ETH)
    H2_examples.png         three example predictions
    I_horizon.png           gain over CV at the next step vs at step 5 (needs results_h1)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

R5, R1, OUT = "results_h5", "results_h1", "figures"
os.makedirs(OUT, exist_ok=True)

DATASETS = ["eth", "hotel", "univ1", "univ3", "zara1", "zara2"]
NAME = {"eth": "ETH", "hotel": "Hotel", "univ1": "Univ1", "univ3": "Univ3", "zara1": "Zara1", "zara2": "Zara2"}
METHODS = ["Constant velocity", "RAG", "RNN (motion only)", "RNN (motion + social)",
           "LSTM (motion only)", "LSTM (motion + social)"]
NETS = METHODS[2:]
PREFIX = {"Constant velocity": "Constant_velocity", "RAG": "RAG", "RNN (motion only)": "RNN_motion_only",
          "RNN (motion + social)": "RNN_motion_plus_social", "LSTM (motion only)": "LSTM_motion_only",
          "LSTM (motion + social)": "LSTM_motion_plus_social"}
# fixed colors (color-blind safe): CV gray, RAG orange, RNN blue, LSTM purple; dark = motion only, light = + social
COLOUR = {"Constant velocity": "#6b6a65", "RAG": "#E69F00", "RNN (motion only)": "#0072B2",
          "RNN (motion + social)": "#56B4E9", "LSTM (motion only)": "#882255", "LSTM (motion + social)": "#CC79A7"}
INK, MUTE, GRID = "#2c2c2a", "#6b6a65", "#e4e2dc"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#b8b5ad",
                     "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE})

M = pd.read_csv(f"{R5}/all_datasets_methods.csv")
C = pd.read_csv(f"{R5}/all_datasets_comparisons.csv")


def clean(ax, grid="y"):
    """Remove the top and right frame lines and add a light grid."""
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    """Save a figure to figures/ at 200 dpi and close it."""
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def value(d, m, col):
    """One value from all_datasets_methods.csv for dataset d and method m."""
    return M[(M.dataset == d) & (M.method == m)][col].iloc[0]


# ---- A, B: mean error and RMSE ------------------------------------------------
def grouped_bars(col, ylabel, name):
    """Grouped bars: one group per dataset, one bar per method."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x, w = np.arange(len(DATASETS)), 0.13
    for i, m in enumerate(METHODS):
        ax.bar(x + (i - 2.5) * w, [value(d, m, col) for d in DATASETS], w * 0.92, color=COLOUR[m], label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([NAME[d] for d in DATASETS])
    ax.set_ylabel(ylabel)
    clean(ax)
    ax.legend(ncol=3, fontsize=8.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, name)


grouped_bars("mean_error_m", "Mean error at step 5 (m)", "A_mean_error.png")
grouped_bars("rmse_m", "RMSE at step 5 (m)", "B_rmse.png")


# ---- C, D, E: gains with 95% intervals -------------------------------------------
def forest(comparisons, labels, colours, xlabel, name, height):
    """Gain and 95% interval of each comparison, one panel per dataset."""
    fig, axs = plt.subplots(2, 3, figsize=(10, height), sharey=True)
    for ax, d in zip(axs.flat, DATASETS):
        c = C[C.dataset == d].set_index("comparison")
        for j, (comp, col) in enumerate(zip(comparisons, colours)):
            r, y = c.loc[comp], len(comparisons) - 1 - j
            ax.plot([r.ci_low_mm, r.ci_high_mm], [y, y], color=col, lw=2.2, solid_capstyle="round")
            ax.plot(r.gain_mm, y, "o", color=col, ms=6, mec="white", mew=1)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(NAME[d], fontsize=10, color=INK)
        ax.set_yticks(range(len(comparisons)))
        ax.set_yticklabels(labels[::-1], fontsize=8.3)
        clean(ax, grid="x")
    for ax in axs[1]:
        ax.set_xlabel(xlabel)
    fig.tight_layout()
    save(fig, name)


forest([f"{m} vs Constant velocity" for m in METHODS[1:]], METHODS[1:], [COLOUR[m] for m in METHODS[1:]],
       "Gain over constant velocity (mm), 95% interval", "C_gain_vs_cv.png", 6.2)
forest([f"{m} vs RAG" for m in NETS], NETS, [COLOUR[m] for m in NETS],
       "Gain over RAG (mm), 95% interval", "D_gain_vs_rag.png", 5.6)
forest(["RNN (motion only) vs RNN (motion + social)", "LSTM (motion only) vs LSTM (motion + social)",
        "RNN (motion only) vs LSTM (motion only)", "RNN (motion + social) vs LSTM (motion + social)"],
       ["RNN: motion vs + social", "LSTM: motion vs + social", "Motion: RNN vs LSTM", "+ Social: RNN vs LSTM"],
       ["#0072B2", "#882255", "#3b8c5a", "#a0a0a0"],
       "Gain of the first over the second (mm), 95% interval", "E_paired.png", 5.6)

# ---- F: K sweep ----------------------------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(10, 5.4))
for ax, d in zip(axs.flat, DATASETS):
    k = pd.read_csv(f"{R5}/{d}/ksweep.csv")
    kb = int(value(d, "RAG", "K"))
    ax.plot(k.K, k.mean_val_error_m, color=COLOUR["RAG"], lw=1.6)
    ax.axvline(kb, color=INK, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_title(f"{NAME[d]}: best K = {kb:,} of {len(k):,}", fontsize=9.5, color=INK)
    lo, hi = k.mean_val_error_m.min(), k.mean_val_error_m.quantile(0.98)
    ax.set_ylim(lo - 0.1 * (hi - lo), hi)
    clean(ax)
for ax in axs[1]:
    ax.set_xlabel("K (log scale)")
for ax in axs[:, 0]:
    ax.set_ylabel("Validation error (m)")
fig.tight_layout()
save(fig, "F_ksweep.png")

# ---- G: standing still vs moving -----------------------------------------------------
rows = []
for d in DATASETS:
    p = pd.read_csv(f"{R5}/{d}/predictions.csv")
    still = np.hypot(p.dx_next, p.dy_next) < 0.10          # true move over 5 steps under 10 cm
    r = {"dataset": d, "still_pct": 100 * still.mean()}
    for m in METHODS:
        e = p[PREFIX[m] + "_error_m"]
        r[(m, "still")] = e[still].mean() if still.any() else np.nan
        r[(m, "moving")] = e[~still].mean()
    rows.append(r)
SM = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, part, title in zip(axs, ["still", "moving"],
                           ["Standing still (true 5-step move < 0.1 m)", "Moving (true 5-step move ≥ 0.1 m)"]):
    x, w = np.arange(len(DATASETS)), 0.13
    for i, m in enumerate(METHODS):
        ax.bar(x + (i - 2.5) * w, SM[(m, part)], w * 0.92, color=COLOUR[m], label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{NAME[d]}\n{SM.still_pct[i]:.0f}% still" for i, d in enumerate(DATASETS)], fontsize=8.3)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_ylabel("Mean error at step 5 (m)")
    clean(ax)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, fontsize=8, frameon=False, loc="lower center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "G_still_vs_moving.png")


# ---- H: examples -----------------------------------------------------------------------
def load_pair(d):
    """features.csv and predictions.csv of one dataset."""
    return pd.read_csv(f"{R5}/{d}/features.csv"), pd.read_csv(f"{R5}/{d}/predictions.csv")


fe, pe = load_pair("eth")

# H1: what the models predict (pedestrian 33, now = frame 1620)
path = fe[fe.ped == 33].sort_values("frame").reset_index(drop=True)
i = path.index[path.frame == 1620][0]
row = pe[(pe.ped == 33) & (pe.frame == 1620)].iloc[0]
now, true5 = (row.x, row.y), (row.x_future_true, row.y_future_true)
cv5 = (row.Constant_velocity_x, row.Constant_velocity_y)
win, mid = path.iloc[i - 7: i + 1], path.iloc[i + 1: i + 5]
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(path.x, path.y, "-", color="#cfcdc6", lw=1, zorder=1)
ax.plot(win.x, win.y, "o-", color="#2f6f9f", lw=2, ms=6,
        label=f"Observed window: 8 frames ({win.frame.iloc[0]}–{win.frame.iloc[-1]})", zorder=3)
ax.plot(mid.x, mid.y, "o", mfc="white", mec=MUTE, ms=5, label="Steps 1–4 (not predicted)", zorder=3)
ax.plot(*true5, "*", color=INK, ms=16, label=f"True position at step 5 (frame {row.frame_future:.0f})", zorder=5)
ax.plot(*cv5, "s", color="#3b8c5a", ms=8, label="Constant-velocity guess at step 5", zorder=4)
ax.annotate("", xy=cv5, xytext=now, arrowprops=dict(arrowstyle="-|>", color="#3b8c5a", lw=1.4, ls="--"))
ax.annotate("", xy=true5, xytext=cv5, arrowprops=dict(arrowstyle="-|>", color="#c2185b", lw=2))
ax.text(cv5[0] - 0.15, (cv5[1] + true5[1]) / 2 - 0.1, "residual\n= the target", color="#c2185b", fontsize=9)
ax.text(now[0] + 0.2, now[1] - 0.4, "now (t = 1620)", fontsize=9)
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_aspect("equal")
ax.invert_xaxis()
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5, frameon=False)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
save(fig, "H1_target_example.png")


# H2: three example predictions
def example(ax, feat, pred, ped, frame, title):
    """One panel: observed 8 frames, true position at step 5 and four methods' predictions."""
    f = feat[feat.ped == ped].sort_values("frame").reset_index(drop=True)
    j = f.index[f.frame == frame][0]
    hist = f.iloc[max(0, j - 7): j + 1]
    r = pred[(pred.ped == ped) & (pred.frame == frame)].iloc[0]
    ax.plot(f.x, f.y, color="#d8d6cf", lw=1, zorder=1)
    ax.plot(hist.x, hist.y, "o-", color=INK, ms=3.5, lw=1.4, label="Observed 8 frames", zorder=3)
    ax.plot(r.x_future_true, r.y_future_true, "*", color=INK, ms=14, label="True position, step 5", zorder=5)
    shown = [("Constant velocity", "s"), ("RAG", "D"), ("RNN (motion only)", "o"), ("LSTM (motion + social)", "^")]
    for m, mk in shown:
        ax.plot(r[PREFIX[m] + "_x"], r[PREFIX[m] + "_y"], mk, color=COLOUR[m], ms=7, mec="white", mew=0.8,
                label=m, zorder=4)
    xs = list(hist.x) + [r.x_future_true] + [r[PREFIX[m] + "_x"] for m, _ in shown]
    ys = list(hist.y) + [r.y_future_true] + [r[PREFIX[m] + "_y"] for m, _ in shown]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.25 + 0.15
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9.5, color=INK)
    ax.set_xlabel("x (m)")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


fz, pz = load_pair("zara2")
pe["gain"] = pe.Constant_velocity_error_m - pe.RNN_motion_only_error_m
turn = pe.sort_values("gain").iloc[-15]                      # a row where CV misses a turn badly
stand = pz[pz.ped == 69].iloc[len(pz[pz.ped == 69]) // 2]   # a Zara2 pedestrian standing still
fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.3))
example(axs[0], fe, pe, turn.ped, turn.frame, f"ETH, pedestrian {int(turn.ped)}: turning")
example(axs[1], fe, pe, 33, 1620, "ETH, pedestrian 33 (as in Figure 2)")
example(axs[2], fz, pz, stand.ped, stand.frame, f"Zara2, pedestrian {int(stand.ped)}: standing")
axs[0].set_ylabel("y (m)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, fontsize=8, frameon=False, loc="lower center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "H2_examples.png")

# ---- I: next step vs step 5 (only if results_h1 exists) ---------------------------------
if os.path.exists(f"{R1}/all_datasets_methods.csv"):
    M1 = pd.read_csv(f"{R1}/all_datasets_methods.csv")
    m = "RNN (motion only)"
    g1 = [M1[(M1.dataset == d) & (M1.method == m)].pct_better_than_baseline.iloc[0] for d in DATASETS]
    g5 = [value(d, m, "pct_better_than_baseline") for d in DATASETS]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x, w = np.arange(len(DATASETS)), 0.36
    ax.bar(x - w / 2, g1, w * 0.92, color="#a9cce3", label="Next step (0.4 s ahead)")
    ax.bar(x + w / 2, g5, w * 0.92, color=COLOUR[m], label="Step 5 (2 s ahead)")
    for xi, v in zip(x - w / 2, g1):
        ax.text(xi, v + (0.4 if v >= 0 else -0.4), f"{v:.1f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
    for xi, v in zip(x + w / 2, g5):
        ax.text(xi, v + (0.4 if v >= 0 else -0.4), f"{v:.1f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([NAME[d] for d in DATASETS])
    ax.set_ylabel("RNN (motion only): gain over CV (%)")
    clean(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "I_horizon.png")
else:
    print(f"skipped I_horizon.png: {R1}/all_datasets_methods.csv not found (run run_dataset.py with --horizon 1)")


# ---- Diagrams (drawn, no data needed) -------------------------------------------------
BLUE, PINK, GREEN, ORANGE, PALE = "#2f6f9f", "#c2185b", "#3b8c5a", "#d9822b", "#eef3f8"


def box(ax, x, y, w, h, title, sub, fc=PALE, ec=BLUE):
    """Rounded box with a bold title and a smaller subtitle (diagrams)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.2, color=MUTE)


def arrow(ax, x1, y1, x2, y2, c=MUTE):
    """Arrow from (x1, y1) to (x2, y2) (diagrams)."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=c, lw=1.2))


# Diagram 1: the pipeline
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.6)
ax.axis("off")
w, h = 2.3, 0.95
top = [("1. Load & clean", "drop empty / repeated rows"), ("2. Groups", "DBSCAN per frame\neps 1.5 m, min 2"),
       ("3. Features", "velocity, speed, direction,\ngroup size, IN/EX forces"),
       ("4. Target & split", "position H steps ahead,\nresidual; split by person")]
xs = [0.05, 2.55, 5.05, 7.55]
for x, (t, s) in zip(xs, top):
    box(ax, x, 4.3, w, h, t, s)
for i in range(3):
    arrow(ax, xs[i] + w, 4.77, xs[i + 1], 4.77)
middle = [("5. RAG-kNN", "K chosen on validation;\nweighted mean residual", ORANGE),
          ("6. Constant velocity", "CV guess = v \u00d7 frames", GREEN),
          ("7. Recurrent networks", "RNN / LSTM \u00d7\nmotion / motion+social", PINK)]
xs2 = [0.6, 3.85, 7.1]
for x, (t, s, c) in zip(xs2, middle):
    box(ax, x, 2.55, w, h, t, s, fc="#fbfaf7", ec=c)
    arrow(ax, 8.7, 4.3, x + w / 2, 2.55 + h)
    arrow(ax, x + w / 2, 2.55, 5.0, 1.55)
box(ax, 2.4, 0.55, 5.2, 1.0, "8. Evaluation",
    "error at step H (mean error), RMSE; 95% CI by bootstrapping people;\n"
    "paired t-test across datasets on window-averaged RMSE")
ax.text(5, 0.15, "Predicted position at step H = current position + CV guess + predicted residual",
        ha="center", fontsize=9, color=INK, style="italic")
save(fig, "Diagram_1_pipeline.png")

# Diagram 2: the person-level split
fig, ax = plt.subplots(figsize=(9, 2.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 2.4)
ax.axis("off")
ax.add_patch(FancyBboxPatch((0.2, 1.35), 9.6, 0.7, boxstyle="round,pad=0.01", fc="#f4f3ee", ec=MUTE))
ax.text(5, 1.7, "All pedestrians in one dataset (each person appears in exactly one set)", ha="center", fontsize=9.5)
ax.add_patch(FancyBboxPatch((0.2, 0.3), 6.4, 0.7, boxstyle="round,pad=0.01", fc=PALE, ec=BLUE))
ax.text(3.4, 0.65, "Fit people (68%): network training and K-sweep search pool", ha="center", fontsize=8.6)
ax.add_patch(FancyBboxPatch((6.75, 0.3), 1.15, 0.7, boxstyle="round,pad=0.01", fc="#fff4e5", ec=ORANGE))
ax.text(7.33, 0.65, "Validation\n(12%)", ha="center", fontsize=8.2)
ax.add_patch(FancyBboxPatch((8.05, 0.3), 1.75, 0.7, boxstyle="round,pad=0.01", fc="#fde8ef", ec=PINK))
ax.text(8.93, 0.65, "Test (20%)", ha="center", fontsize=8.6, weight="bold")
ax.text(4.05, 0.08, "Training people (80%, seed 42) \u2192 fit / validation 85 : 15 (seed 0)",
        ha="center", fontsize=8, color=MUTE)
save(fig, "Diagram_2_split.png")

# Diagram 3: the network architecture
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.6)
ax.axis("off")
for j in range(8):
    ax.add_patch(FancyBboxPatch((0.15 + j * 0.32, 1.0), 0.26, 1.6, boxstyle="round,pad=0.01", fc=PALE, ec=BLUE, lw=1))
ax.text(1.4, 2.85, "Input window: 8 frames", ha="center", weight="bold", fontsize=9.5)
ax.text(1.4, 0.55, "3 values per frame (motion)\nor 11 (motion + social)", ha="center", fontsize=8.2, color=MUTE)
arrow(ax, 2.8, 1.8, 3.2, 1.8)
box(ax, 3.25, 1.15, 1.6, 1.3, "Recurrent\nlayer 1", "64 units", fc="#fbfaf7", ec=PINK)
arrow(ax, 4.85, 1.8, 5.2, 1.8)
box(ax, 5.25, 1.15, 1.6, 1.3, "Recurrent\nlayer 2", "64 units", fc="#fbfaf7", ec=PINK)
ax.text(5.05, 2.75, "dropout 0.1", fontsize=8, color=MUTE, ha="center")
for x in (3.25, 5.25):
    ax.annotate("", xy=(x + 1.2, 2.45), xytext=(x + 0.4, 2.45),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-1.4", color=PINK, lw=1))
ax.text(4.05, 3.25, "memory carried frame to frame (RNN: h;  LSTM: h and c)", fontsize=8.2, color=PINK, ha="left")
arrow(ax, 6.85, 1.8, 7.2, 1.8)
box(ax, 7.25, 1.15, 1.15, 1.3, "Linear", "64 \u2192 2")
arrow(ax, 8.4, 1.8, 8.7, 1.8)
ax.text(9.35, 2.05, "scaled\nresidual", ha="center", fontsize=9, weight="bold")
ax.text(9.35, 1.25, "(x, y) at\nstep 5", ha="center", fontsize=8.2, color=MUTE)
save(fig, "Diagram_3_architecture.png")
