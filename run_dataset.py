"""
run_dataset.py - the full prediction pipeline for one ETH/UCY dataset.

Predicting Pedestrian Positions Five Steps Ahead
MS in Data Science graduate project, University of Massachusetts Dartmouth (2026)
Author: Ravikanth Gurugubelli

Steps
  1  Load and clean the raw file
  2  Find groups (DBSCAN inside each frame)
  3  Motion (vx, vy, speed, direction) and social forces (IN, EX)
  4  Target H steps ahead (default H = 5) and person-level split
  5  RAG: weighted average of the residuals of the K most similar training rows;
     K chosen on validation people only (K sweep, ksweep.csv)
  6  Baseline (constant velocity): position after H steps = now + velocity x frames
  7  Recurrent networks, 8-frame sliding window, direct prediction of step H:
     RNN (motion only), RNN (motion + social), LSTM (motion only), LSTM (motion + social)
  8  Statistics: error at step H (FDE@H), RMSE, gains with 95% intervals that
     resample whole pedestrians
  --sweep: optional diagnostic (K curve on test rows and random-split leakage check)

Usage
  python run_dataset.py raw/eth/test/biwi_eth.txt eth                (H = 5)
  python run_dataset.py raw/eth/test/biwi_eth.txt eth --horizon 1    (next-step prediction)
  python run_dataset.py raw/eth/test/biwi_eth.txt eth --no-lstm      (skip the networks; no PyTorch needed)

Outputs, in results_h<H>/<name>/
  clean_data.csv, clustered_data.csv, features.csv, ksweep.csv,
  predictions.csv (true and predicted positions at step H, one row per test row),
  methods.csv, comparisons.csv, sweep.csv (with --sweep)
and the combined tables results_h<H>/all_datasets_methods.csv and
results_h<H>/all_datasets_comparisons.csv.
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ---- settings --------------------------------------------------------------
EPS, MIN_SAMPLES = 1.5, 2            # step 2: group distance (m) and minimum members
INTERACTION_RADIUS = 3.0             # step 3: range of the EX (avoidance) force (m)
K_NEIGHBOURS = 150                   # --sweep diagnostic only (RAG uses the K chosen on validation)
HORIZON = 5                          # step 4: predict the position this many steps ahead
K_CHUNK = 500                        # step 5: validation rows per K-sweep batch (saves memory)
OBS_LEN = 8                          # step 7: input window of the networks (frames)
SEEDS = 3                            # step 7: random starts, averaged
EPOCHS, PATIENCE, BATCH, LR = 200, 20, 64, 1e-3   # step 7: max epochs, early stopping, batch size, learning rate
BOOT = 10000                         # step 8: bootstrap resamples

SOCIAL = ["speed", "cos_dir", "sin_dir", "group_size",
          "in_force_x", "in_force_y", "ex_force_x", "ex_force_y"]
MOTION = ["vx", "vy"]
RES = ["residual_dx", "residual_dy"]

# ---- step 1: load and clean -----------------------------------------------
def load(path):
    """Read a raw ETH/UCY file (frame, ped, x, y), drop empty and repeated rows, sort by frame."""
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=["frame", "ped", "x", "y"])
    n_raw = len(raw)
    raw = raw.dropna()
    n_missing = n_raw - len(raw)
    clean = raw.drop_duplicates()
    print(f"[step 1] raw rows {n_raw}, empty removed {n_missing}, "
          f"repeated removed {len(raw) - len(clean)}, kept {len(clean)}")
    return clean.sort_values(["frame", "ped"]).reset_index(drop=True)


# ---- step 2: groups ---------------------------------------------------------
def add_clusters(df):
    """Group label per row: DBSCAN on the positions of each frame (-1 = walking alone)."""
    XY = df[["x", "y"]].values
    labels = np.full(len(df), -1)
    for _, pos in df.groupby("frame").indices.items():
        labels[pos] = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit(XY[pos]).labels_
    df["cluster"] = labels
    return df


# ---- step 3: motion and forces ---------------------------------------------
def add_velocity(df):
    """Velocity (per frame number), speed and direction from each person's previous position."""
    g =df.groupby("ped")
    prev_x, prev_y, prev_f = g["x"].shift(1), g["y"].shift(1), g["frame"].shift(1)
    dt = (df["frame"] - prev_f).replace(0, np.nan)
    df["vx"] = (df["x"] - prev_x) / dt
    df["vy"] = (df["y"] - prev_y) / dt
    df["speed"] = np.hypot(df["vx"], df["vy"])
    df["direction"] = np.arctan2(df["vy"], df["vx"])
    return df


def add_group_size(df):
    """Number of people in the person's group in that frame (0 = walking alone)."""
    grouped = df[df["cluster"] != -1]
    sizes = grouped.groupby(["frame", "cluster"])["ped"].transform("count")
    df["group_size"] = 0
    df.loc[grouped.index, "group_size"] = sizes
    return df


def add_forces(df):
    """Social forces per row, computed within each frame.
    IN (attraction): sum of u_ij / r_ij over members of the same group.
    EX (avoidance): -sum of u_ij / r_ij^2 over strangers within INTERACTION_RADIUS."""
    XY = df[["x", "y"]].values
    CL = df["cluster"].values
    out = np.zeros((len(df), 4))
    for _, pos in df.groupby("frame").indices.items():
        xy, cl = XY[pos], CL[pos]
        D = xy[None, :, :] - xy[:, None, :]            # D[i, j] = p_j - p_i
        r = np.hypot(D[..., 0], D[..., 1])
        ok = r > 1e-6
        r_safe = np.where(ok, r, 1.0)
        U = D / r_safe[..., None]                      # unit vector i -> j
        same = ok & (cl[:, None] == cl[None, :]) & (cl[:, None] != -1)
        strangers = ok & ~same & (r <= INTERACTION_RADIUS)
        IN = np.where(same[..., None], U / r_safe[..., None], 0.0).sum(axis=1)
        EX = -np.where(strangers[..., None], U / r_safe[..., None] ** 2, 0.0).sum(axis=1)
        out[pos] = np.hstack([IN, EX])
    df[["in_force_x", "in_force_y", "ex_force_x", "ex_force_y"]] = out
    return df


# ---- step 4: usable rows, person split ------------------------------------
def build_table(df, h=HORIZON):
    """One row per (person, frame) that has a position h steps later.
    dx_next, dy_next, dt_next = move and frames from now to step h (h = 1: next step)."""
    df = df.copy()
    # Direction as cosine and sine: angles of 359 and 1 degrees point almost the same way
    # but are far apart as raw numbers; (cos, sin) keeps them close.
    df["cos_dir"] = np.cos(df["direction"])
    df["sin_dir"] = np.sin(df["direction"])
    same_next = df["ped"].shift(-h) == df["ped"]       # same person h rows later (rows are sorted by ped, frame)
    df["dx_next"] = df["x"].shift(-h).where(same_next) - df["x"]
    df["dy_next"] = df["y"].shift(-h).where(same_next) - df["y"]
    df["dt_next"] = df["frame"].shift(-h).where(same_next) - df["frame"]
    u = df.dropna(subset=["speed", "direction", "vx", "vy", "dx_next", "dy_next"]).copy()
    u["baseline_dx"] = u["vx"] * u["dt_next"]
    u["baseline_dy"] = u["vy"] * u["dt_next"]
    u["residual_dx"] = u["dx_next"] - u["baseline_dx"]
    u["residual_dy"] = u["dy_next"] - u["baseline_dy"]
    return u


def export_features(df, outdir):
    """Save the engineered features of every row (features.csv)."""
    cols = ["frame", "ped", "x", "y", "cluster", "vx", "vy", "speed", "direction",
            "group_size", "in_force_x", "in_force_y", "ex_force_x", "ex_force_y"]
    df[cols].to_csv(os.path.join(outdir, "features.csv"), index=False)


# ---- step 5: RAG ------------------------------------------------------------
def rag_by_k(train, test, ks):
    """Predicted residual for each K in ks: the inverse-distance weighted mean residual of the
    K nearest training rows, in standardized SOCIAL feature space. One search, then prefixes of it."""
    scaler = StandardScaler().fit(train[SOCIAL].values)                 # fitted on training rows only
    index = NearestNeighbors(n_neighbors=max(ks)).fit(scaler.transform(train[SOCIAL].values))
    dist, idx = index.kneighbors(scaler.transform(test[SOCIAL].values))
    res = train[RES].values                                             # training residuals (step 4)
    out = {}
    for k in ks:
        w = 1.0 / (dist[:, :k] + 1e-6)                                  # closer neighbors weigh more
        w /= w.sum(axis=1, keepdims=True)                               # weights sum to 1 per test row
        out[k] = np.einsum("nk,nkd->nd", w, res[idx[:, :k]])            # weighted mean residual
    return out


def choose_k(train):
    """K sweep on validation people only.
    Fit people build the index; every K from 1 to the number of fit rows is scored on the
    validation people. Returns the K with the lowest mean validation error and the full curve."""
    f, v = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
                .split(train, groups=train["ped"]))
    fit, val = train.iloc[f], train.iloc[v]
    scaler = StandardScaler().fit(fit[SOCIAL].values)          # fit people only
    k_max = len(fit)                                           # K cannot exceed the index size
    index = NearestNeighbors(n_neighbors=k_max).fit(scaler.transform(fit[SOCIAL].values))
    res, true = fit[RES].values, val[RES].values
    Xv = scaler.transform(val[SOCIAL].values)
    total = np.zeros(k_max)
    for start in range(0, len(Xv), K_CHUNK):
        sl = slice(start, start + K_CHUNK)
        dist, idx = index.kneighbors(Xv[sl])
        inv = 1.0 / (dist + 1e-6)                              # same weights as RAG
        W = np.cumsum(inv, axis=1)                             # running sums give every K at once
        px = np.cumsum(inv * res[idx, 0], axis=1) / W
        py = np.cumsum(inv * res[idx, 1], axis=1) / W
        total += np.hypot(px - true[sl, 0][:, None], py - true[sl, 1][:, None]).sum(axis=0)
    mean_err = total / len(Xv)                                 # position i means K = i + 1
    best_k = int(np.argmin(mean_err)) + 1
    curve = pd.DataFrame({"K": np.arange(1, k_max + 1), "mean_val_error_m": np.round(mean_err, 5)})
    return best_k, curve


# ---- step 7: recurrent networks (RNN and LSTM) ------------------------------
# The functions below are named *_lstm, but each one trains or runs either cell
# (cell="RNN" or cell="LSTM"); the names match the code references in the report.
def make_sequences(rows, V, valid):
    """(n, OBS_LEN, k+1): the last OBS_LEN values of each person, plus a valid flag.
    Frames before the person's first frame, or without a valid velocity, are zeros with flag 0."""
    g, st = rows["gidx"].values, rows["start"].values
    k = V.shape[1]
    X = np.zeros((len(g), OBS_LEN, k + 1), dtype=np.float32)
    for j in range(OBS_LEN):
        pos = g - (OBS_LEN - 1 - j)
        inside = pos >= st                              # still the same person
        pos = np.where(inside, pos, 0)
        ok = inside & valid[pos]
        X[:, j, :k] = np.where(ok[:, None], V[pos], 0.0)
        X[:, j, k] = ok
    return X


def make_model(n_in, cell="LSTM"):
    """Two recurrent layers of 64 units (dropout 0.1 between them) and a linear layer 64 -> 2.
    The attribute self.lstm holds the recurrent layers for both cell types."""
    import torch.nn as nn
    layer = {"RNN": nn.RNN, "LSTM": nn.LSTM}[cell]   # the recurrent cell: plain RNN or LSTM

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = layer(n_in, 64, 2, batch_first=True, dropout=0.1)   # 2 layers, 64 hidden units
            self.head = nn.Linear(64, 2)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1])
    return Net()


def predict(model, X):
    """Model output for a NumPy batch, without gradients."""
    import torch
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def train_lstm(X_tr, y_tr, X_va, y_va, seed, cell="LSTM"):
    """Train one network (RNN or LSTM) on scaled residuals with Adam and MSE loss.
    Early stopping on the mean validation error; returns the best model and the scale ys."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    ys = y_tr.std(axis=0)
    model = make_model(X_tr.shape[2], cell)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy((y_tr / ys).astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad = np.inf, None, 0
    for _ in range(EPOCHS):
        model.train()
        for b in torch.randperm(len(Xt), generator=gen).split(BATCH):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_err = np.hypot(*(predict(model, X_va) * ys - y_va).T).mean()
        if val_err < best:
            best, bad = val_err, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, ys


def run_lstm(df, train, test, cols, cell="LSTM"):
    """Mean predicted residual over SEEDS runs, for one set of input columns.
    cell = "RNN" or "LSTM". Same split, seeds and training for both."""
    valid = df["vx"].notna().values
    in_train = df["ped"].isin(train["ped"].unique()).values & valid
    mu = df.loc[in_train, cols].mean().values
    sd = df.loc[in_train, cols].std().values + 1e-8
    V = np.nan_to_num((df[cols].values - mu) / sd).astype(np.float32)

    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
                .split(train, groups=train["ped"]))
    sub, val = train.iloc[a], train.iloc[b]
    X_sub = make_sequences(sub, V, valid)
    X_val = make_sequences(val, V, valid)
    X_te = make_sequences(test, V, valid)
    preds = []
    for seed in range(SEEDS):
        model, ys = train_lstm(X_sub, sub[RES].values, X_val, val[RES].values, seed, cell)
        preds.append(predict(model, X_te) * ys)
    return np.mean(preds, axis=0)


# ---- step 8: statistics -----------------------------------------------------
def ped_bootstrap(gain, peds, rng, n=BOOT):
    """Mean gain and 95% interval from resampling whole pedestrians (not single rows)."""
    ids, inv = np.unique(peds, return_inverse=True)
    sums = np.bincount(inv, weights=gain, minlength=len(ids))
    counts = np.bincount(inv, minlength=len(ids)).astype(float)
    idx = rng.integers(0, len(ids), size=(n, len(ids)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return gain.mean(), lo, hi


def compare(name_a, err_a, name_b, err_b, peds, rng):
    """Gain of A over B. Positive = A has the smaller error."""
    mean, lo, hi = ped_bootstrap(err_b - err_a, peds, rng)
    return {"comparison": f"{name_a} vs {name_b}",
            "gain_mm": round(mean * 1000, 3),
            "ci_low_mm": round(lo * 1000, 3),
            "ci_high_mm": round(hi * 1000, 3),
            "real": "YES" if not (lo < 0 < hi) else "NO"}


def err_of(pred_res, truth):
    """Distance (m) between predicted and true residual = position error at step H."""
    return np.hypot(*(pred_res - truth).T)


# ---- main -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Pedestrian position prediction for one ETH/UCY dataset.")
    ap.add_argument("path", help="raw data file, e.g. raw/eth/test/biwi_eth.txt")
    ap.add_argument("name", help="dataset name used for the output folder, e.g. eth")
    ap.add_argument("--no-lstm", action="store_true", help="skip the four recurrent networks")
    ap.add_argument("--sweep", action="store_true",
                    help="optional diagnostic: K curve on test rows and random-split leakage check")
    ap.add_argument("--horizon", type=int, default=HORIZON, help="steps ahead to predict (default 5)")
    args = ap.parse_args()
    root = f"results_h{args.horizon}"
    outdir = f"{root}/{args.name}"
    os.makedirs(outdir, exist_ok=True)

    # steps 1-3
    df = load(args.path)
    df.to_csv(os.path.join(outdir, "clean_data.csv"), index=False)
    df = add_clusters(df).sort_values(["ped", "frame"]).reset_index(drop=True)
    df.to_csv(os.path.join(outdir, "clustered_data.csv"), index=False)
    df = add_velocity(df)
    df = add_group_size(df)
    df = add_forces(df)
    df["cos_dir"] = np.cos(df["direction"])          # needed by the motion + social network inputs
    df["sin_dir"] = np.sin(df["direction"])
    df["gidx"] = np.arange(len(df))
    df["start"] = np.arange(len(df)) - df.groupby("ped").cumcount().values
    export_features(df, outdir)

    # step 4
    u = build_table(df, args.horizon)
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                .split(u, groups=u["ped"]))
    train, test = u.iloc[a].reset_index(drop=True), u.iloc[b].reset_index(drop=True)
    print(f"[step 4] horizon {args.horizon} steps   usable {len(u)}   "
          f"train {len(train)} rows / {train.ped.nunique()} people   "
          f"test {len(test)} rows / {test.ped.nunique()} people")

    truth = test[RES].values
    peds = test["ped"].values
    rng = np.random.default_rng(0)

    # step 5a: K sweep on validation people, then the retrieval index used by RAG
    k_best, curve = choose_k(train)
    curve.to_csv(os.path.join(outdir, "ksweep.csv"), index=False)
    print(f"[step 5] K sweep on validation people: best K = {k_best} "
          f"(validation error {curve.mean_val_error_m.iloc[k_best - 1]:.4f} m)")
    scaler_all = StandardScaler().fit(train[SOCIAL].values)
    index_all = NearestNeighbors(n_neighbors=k_best).fit(scaler_all.transform(train[SOCIAL].values))
    with open(os.path.join(outdir, "retrieval_index.pkl"), "wb") as f:
        pickle.dump({"scaler": scaler_all, "index": index_all, "features": SOCIAL,
                     "k": k_best}, f)

    # steps 5-7: predicted residuals for every method
    preds = {
        "Constant velocity": np.zeros_like(truth),
        "RAG": rag_by_k(train, test, [k_best])[k_best],
    }
    if not args.no_lstm:
        preds["RNN (motion only)"] = run_lstm(df, train, test, MOTION, cell="RNN")
        preds["RNN (motion + social)"] = run_lstm(df, train, test, MOTION + SOCIAL, cell="RNN")
        preds["LSTM (motion only)"] = run_lstm(df, train, test, MOTION)
        preds["LSTM (motion + social)"] = run_lstm(df, train, test, MOTION + SOCIAL)
    errors = {m: err_of(p, truth) for m, p in preds.items()}
    base_name = "Constant velocity"
    base = errors[base_name].mean()

    # step 8: tables
    methods = pd.DataFrame([{
        "method": m,
        "horizon_steps": args.horizon,
        "K": k_best if m == "RAG" else "",
        "mean_error_m": round(e.mean(), 4),
        "rmse_m": round(float(np.sqrt((e ** 2).mean())), 4),   # root mean squared error
        "median_error_m": round(np.median(e), 4),
        "max_error_m": round(e.max(), 4),
        "pct_better_than_baseline": round(100 * (1 - e.mean() / base), 2),
        "pct_rows_better_than_baseline": round(100 * (e < errors[base_name]).mean(), 2),
    } for m, e in errors.items()])

    names = list(errors)
    rag = "RAG"
    pairs = [(rag, base_name)]
    nets = ["RNN (motion only)", "RNN (motion + social)", "LSTM (motion only)", "LSTM (motion + social)"]
    if nets[0] in errors:
        pairs += [(n, base_name) for n in nets] + [(n, rag) for n in nets]
        pairs += [("RNN (motion only)", "RNN (motion + social)"),      # effect of social features, RNN
                  ("LSTM (motion only)", "LSTM (motion + social)"),    # effect of social features, LSTM
                  ("RNN (motion only)", "LSTM (motion only)"),         # effect of the cell, motion only
                  ("RNN (motion + social)", "LSTM (motion + social)")] # effect of the cell, motion + social
    comps = pd.DataFrame([compare(x, errors[x], y, errors[y], peds, rng) for x, y in pairs])

    pred_out = test[["ped", "frame", "x", "y", "dx_next", "dy_next", "dt_next",
                     "baseline_dx", "baseline_dy"]].copy()
    pred_out.insert(2, "horizon_steps", args.horizon)
    pred_out["frame_future"] = test["frame"] + test["dt_next"]
    pred_out["x_future_true"] = test["x"] + test["dx_next"]          # true position at step H
    pred_out["y_future_true"] = test["y"] + test["dy_next"]
    for m, p in preds.items():
        # column prefix, e.g. "RNN (motion + social)" -> "RNN_motion_plus_social"
        key = (m.replace(" ", "_").replace("(", "").replace(")", "")
               .replace("=", "").replace(".", "").replace("+", "plus"))
        pred_out[key + "_res_dx"] = p[:, 0]
        pred_out[key + "_res_dy"] = p[:, 1]
        pred_out[key + "_x"] = test["x"] + test["baseline_dx"] + p[:, 0]   # predicted position at step H
        pred_out[key + "_y"] = test["y"] + test["baseline_dy"] + p[:, 1]
        pred_out[key + "_error_m"] = errors[m]
    pred_out.to_csv(os.path.join(outdir, "predictions.csv"), index=False)
    methods.to_csv(os.path.join(outdir, "methods.csv"), index=False)
    comps.to_csv(os.path.join(outdir, "comparisons.csv"), index=False)

    # optional diagnostic (--sweep): K curve on test rows, grouped vs random split
    if args.sweep:
        ks = list(range(1, K_NEIGHBOURS + 1))
        a2, b2 = train_test_split(np.arange(len(u)), test_size=0.2, random_state=42)
        rnd_tr, rnd_te = u.iloc[a2].reset_index(drop=True), u.iloc[b2].reset_index(drop=True)
        g_by_k = rag_by_k(train, test, ks)
        r_by_k = rag_by_k(rnd_tr, rnd_te, ks)
        rnd_truth = rnd_te[RES].values
        sweep = pd.DataFrame([{"K": k,
                               "grouped_split_error_m": round(err_of(g_by_k[k], truth).mean(), 5),
                               "random_split_error_m": round(err_of(r_by_k[k], rnd_truth).mean(), 5)}
                              for k in ks])
        sweep.to_csv(os.path.join(outdir, "sweep.csv"), index=False)
        leak_rand = len(set(rnd_tr.ped) & set(rnd_te.ped))
        leak_group = len(set(train.ped) & set(test.ped))
        print(f"[step 4b] people on both sides: random split {leak_rand}, grouped split {leak_group}")

    # combined tables over every dataset run so far
    for kind in ("methods", "comparisons"):
        parts = [pd.read_csv(p).assign(dataset=p.split("/")[1])
                 for p in sorted(glob.glob(f"{root}/*/{kind}.csv"))]
        pd.concat(parts, ignore_index=True).to_csv(f"{root}/all_datasets_{kind}.csv", index=False)

    pd.set_option("display.width", 160)
    print(f"\n[{args.name}] METHODS (error at step {args.horizon} in meters, lower is better)")
    print(methods.to_string(index=False))
    print(f"\n[{args.name}] COMPARISONS (gain in mm, positive = first method better, CI by person)")
    print(comps.to_string(index=False))
    print(f"\nSaved {outdir}/ (features.csv, predictions, tables)")


if __name__ == "__main__":
    main()
