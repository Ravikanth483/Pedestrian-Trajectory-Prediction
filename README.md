# A Comparative Study of Pedestrian Trajectory Prediction on ETH/UCY

MS in Data Science graduate project, University of Massachusetts Dartmouth (December 2026).
Author: Ravikanth Gurugubelli. Supervisor: Prof. Debarun Das.

The project predicts where each pedestrian will be **H steps ahead** (one step = 0.4 s) from their
recent frames, on the six ETH/UCY scenes (ETH, Hotel, Univ1, Univ3, Zara1, Zara2). It compares
constant velocity (CV) with five learned methods. Every learned method predicts a **correction to
the CV guess**, not a position, so CV is simply "predict a correction of zero":

- **RAG-kNN:** averages the corrections of the K most similar training situations. K is chosen on validation pedestrians.
- **RNN (motion only)** and **RNN (motion + social)**
- **LSTM (motion only)** and **LSTM (motion + social)**

All methods share one person-level split and the same seeds. Every comparison carries a 95%
confidence interval from resampling whole pedestrians (10,000 bootstrap samples), and the methods
are also compared across scenes with paired t-tests.

---

## Quick start

**Requirements:** Python 3.10 or newer. About 1 GB of free disk space, almost all of it PyTorch.
No GPU is needed; everything in this project runs on the CPU.

```bash
git clone https://github.com/Ravikanth483/Pedestrian-Trajectory-Prediction.git
cd Pedestrian-Trajectory-Prediction

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

**The raw data is already in the repository** (`raw/`), so there is nothing to download.

All commands below must be run **from the repository root**, because the scripts use relative paths.

### Check the install in one second

This runs the full pipeline on the smallest scene and skips the neural networks, so it works even
before PyTorch has finished installing:

```bash
python run_dataset.py raw/zara1/test/crowds_zara01.txt zara1 --no-lstm
```

Expected output:

```
[step 1] raw rows 5153, empty removed 0, repeated removed 0, kept 5153
[step 4] horizon 5 steps   usable 4265   train 3404 rows / 118 people   test 861 rows / 30 people
[step 5] K sweep on validation people: best K = 2380 (validation error 0.2747 m)

[zara1] METHODS (error at step 5 in meters, lower is better)
           method  horizon_steps    K  mean_error_m  rmse_m  ...
Constant velocity              5             0.3148  0.4093  ...
              RAG              5 2380        0.3102  0.4033  ...

[zara1] COMPARISONS (gain in mm, positive = first method better, CI by person)
              comparison  gain_mm  ci_low_mm  ci_high_mm real
RAG vs Constant velocity    4.623      2.089       7.095  YES
```

If those numbers appear, the install is correct and the results reproduce.

### You do not have to run anything to see the results

Every output is committed. The quickest way in:

| File | What it holds |
|---|---|
| `results_h5/all_datasets_methods.csv` | Error of all six methods on all six scenes |
| `results_h5/all_datasets_comparisons.csv` | Every pairwise gain with its 95% interval |
| `results_window_horizon/results_comparison.csv` | The full window x horizon grid (552 rows) |
| `results_window_horizon/paired_ttest_results.csv` | 60 paired t-tests across scenes |
| `figures/` | Every figure in the report |

---

## Reproducing the results

### 1. The main comparison (about 6.5 minutes for all six scenes)

```bash
python run_dataset.py raw/eth/test/biwi_eth.txt eth
python run_dataset.py raw/hotel/test/biwi_hotel.txt hotel
python run_dataset.py raw/univ/test/students001.txt univ1
python run_dataset.py raw/univ/test/students003.txt univ3
python run_dataset.py raw/zara1/test/crowds_zara01.txt zara1
python run_dataset.py raw/zara2/test/crowds_zara02.txt zara2
```

Timed on a MacBook Pro with Apple silicon, CPU only.

Useful flags:

| Flag | Effect |
|---|---|
| `--no-lstm` | Skip the four networks. PyTorch is then not needed |
| `--horizon N` | Predict N steps ahead instead of 5 |
| `--sweep` | Diagnostic: the K curve on test rows, plus a check that no pedestrian appears on both sides of the split |

Each run writes `results_h5/<scene>/` containing `methods.csv`, `comparisons.csv`, `ksweep.csv`,
`predictions.csv` (every test row with each method's prediction and error) and `features.csv`.

### 2. The figures

```bash
python make_figures.py
```

Reads `results_h5/` and writes `figures/`.

### 3. The paired t-tests across scenes

```bash
python window_average_stats.py
```

Averages RMSE over the four history lengths, then runs paired t-tests with the **scenes** as the
paired units: 15 method comparisons x 4 horizons = 60 tests. H = 50 is excluded because only two
scenes reach it. Writes `avg_rmse_over_windows.csv`, `paired_ttest_results.csv` and
`figures/fig3_avg_rmse_all_datasets.png` inside `results_window_horizon/`.

Requires `results_window_horizon/results_comparison.csv`, which is already committed.

### 4. The history window x horizon experiment (several hours)

```bash
python run_dataset.py --window-experiment --quick   # 3 epochs, 1 seed: checks the code runs. NOT results
python run_dataset.py --window-experiment           # the real run, several hours on a laptop CPU
python run_dataset.py --window-experiment --plot-only   # redraw the figures from saved results
```

`--quick` writes to a separate `_QUICK_TEST` folder and stamps every figure "CODE CHECK ONLY", so it
cannot be confused with results.

The full run trains 4 networks x 3 seeds in each of 92 cells, so it is long. **It is resumable:**
finished cells are kept and the same command continues where it stopped. To run a slice instead:

```bash
python run_dataset.py --window-experiment --datasets zara1 --windows 8 --horizons 5
```

---

## Repository layout

| Path | What it is |
|---|---|
| `run_dataset.py` | The whole pipeline for one scene: cleaning, DBSCAN groups, motion and social features, H-step target, person split, RAG with K sweep, CV, the four networks, evaluation with bootstrap intervals. Also holds the window x horizon experiment |
| `window_average_stats.py` | Averages RMSE over the four history lengths, draws the per-scene average-RMSE figure, and runs the paired t-tests across scenes |
| `make_figures.py` | Every figure and diagram in the report, made from the files in `results_h5/` |
| `raw/` | The ETH/UCY annotation files (frame, pedestrian id, x, y) |
| `results_h5/` | Outputs of the main run, one folder per scene plus the combined tables |
| `results_window_horizon/` | Outputs of the window x horizon experiment and the paired t-tests |
| `figures/` | The figures used in the report |

Only `raw/<scene>/test/` is used. The `train/` and `val/` folders are leftovers from the public
benchmark distribution and are never read; this project makes its own split, by person.

---

## Results

Mean error at step 5 (meters; lower is better). The value in brackets is the K chosen for RAG.

| Dataset | CV | RAG (K) | RNN motion | RNN motion + social | LSTM motion | LSTM motion + social |
|---|---|---|---|---|---|---|
| ETH | 0.7609 | 0.7096 (68) | 0.6813 | 0.6751 | 0.6764 | 0.6719 |
| Hotel | 0.2938 | 0.2800 (60) | 0.2360 | 0.2525 | 0.2578 | 0.2600 |
| Univ1 | 0.3002 | 0.2933 (321) | 0.2878 | 0.2935 | 0.2886 | 0.2931 |
| Univ3 | 0.4162 | 0.4050 (625) | 0.3970 | 0.4047 | 0.4023 | 0.4024 |
| Zara1 | 0.3148 | 0.3102 (2380) | 0.2957 | 0.2988 | 0.2951 | 0.2990 |
| Zara2 | 0.2028 | 0.2077 (5417) | 0.1897 | 0.2204 | 0.1839 | 0.2044 |

Main findings:

- Both motion-only networks are really better than CV on all six datasets. Across scenes the
  networks beat CV significantly in all 16 paired t-tests.
- Adding the social features never made a network really better, and made it really worse in 6 of 12
  comparisons. The damage comes mostly from people standing still.
- The LSTM is not generally better than the plain RNN. No paired t-test separates them at any horizon.
- RAG beats CV on 5 of 6 datasets, by at most 6.7%.

---

## How the experiments are set up

**Person-level split.** Pedestrians, not rows, are divided: test 20% (seed 42), validation 15% of the
rest (seed 0). One person's frames are 0.4 s apart and so are near-copies; splitting rows at random
would put the same person on both sides. `--sweep` prints how many people appear on both sides for a
random split versus this one; the grouped split prints 0.

**History window x horizon.** Windows of **8, 16, 32 and 64 rows** x horizons of **5, 15, 25, 35 and
50 steps** (2 to 20 s), on all six scenes, for CV, RAG and the four networks.

- One person-level split per scene, shared by every cell.
- For a given horizon, every method and window is scored on the same rows. A window reaches back up
  to N rows; frames before a person appears are zeros with a valid flag of 0, so the window changes
  only how much history a network may see. `mean_history_rows` records how much it actually saw.
- RAG has no window; its K is chosen for each horizon on the validation pedestrians, so its result is
  the same for every window.
- Cells with fewer than 5 test pedestrians are skipped: 92 of the 120 cells were run.

Findings:

- A longer window does not separate RNN and LSTM. Real differences between the motion-only networks:
  8, 7, 5 and 6 of 23 cells for windows 8, 16, 32 and 64, with no consistent winner (RNN 17, LSTM 9).
- At a 5-step horizon the window changes errors by about 1 cm or less on every dataset.
- At long horizons on Univ1 and Univ3, where people have long histories, errors are lower with longer
  windows (e.g. Univ3 at 35 steps, LSTM motion only: 3.87 m with 8 rows, 3.45 m with 64), but not
  consistently, and windows were not compared with each other statistically.
- On ETH, Hotel and Zara1 most people have only about 7-15 earlier rows, so longer windows add little.
- Motion only beats motion + social in 80 of the 82 real differences.
- Some cells have few test pedestrians (for example Hotel at 25 steps: 5), and many tests are made
  (368 bootstrap comparisons, 60 paired t-tests), so single significant cells should be read with caution.

---

## Data

The ETH [1] and UCY [2] pedestrian datasets, in the commonly used text format (frame, pedestrian id,
x, y in meters).

[1] S. Pellegrini, A. Ess, K. Schindler, L. Van Gool, "You'll never walk alone: Modeling social behavior for multi-target tracking," ICCV 2009.

[2] A. Lerner, Y. Chrysanthou, D. Lischinski, "Crowds by example," Computer Graphics Forum, 2007.
