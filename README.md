# Predicting Pedestrian Positions Five Steps Ahead

MS in Data Science graduate project, University of Massachusetts Dartmouth (December 2026).
Author: Ravikanth Gurugubelli. Supervisor: Prof. Debarun Das.

The project predicts where each pedestrian will be **5 steps (about 2 seconds) ahead** from their last
8 observed frames, on the six ETH/UCY scenes (ETH, Hotel, Univ1, Univ3, Zara1, Zara2). It compares
constant velocity (CV) with five learned methods. Every learned method predicts a correction to the CV guess:

- **RAG-kNN:** averages the corrections of the K most similar training situations. K is chosen on validation pedestrians.
- **RNN (motion only)** and **RNN (motion + social)**
- **LSTM (motion only)** and **LSTM (motion + social)**

All methods use the same person-level split and seeds. Every comparison has a 95% confidence interval from
resampling whole pedestrians (10,000 bootstrap samples).

## Results

Mean error at step 5 (FDE@5, meters; lower is better). The value in brackets is the K chosen for RAG.

| Dataset | CV | RAG (K) | RNN motion | RNN motion + social | LSTM motion | LSTM motion + social |
|---|---|---|---|---|---|---|
| ETH | 0.7609 | 0.7096 (68) | 0.6813 | 0.6751 | 0.6764 | 0.6719 |
| Hotel | 0.2938 | 0.2800 (60) | 0.2360 | 0.2525 | 0.2578 | 0.2600 |
| Univ1 | 0.3002 | 0.2933 (321) | 0.2878 | 0.2935 | 0.2886 | 0.2931 |
| Univ3 | 0.4162 | 0.4050 (625) | 0.3970 | 0.4047 | 0.4023 | 0.4024 |
| Zara1 | 0.3148 | 0.3102 (2380) | 0.2957 | 0.2988 | 0.2951 | 0.2990 |
| Zara2 | 0.2028 | 0.2077 (5417) | 0.1897 | 0.2204 | 0.1839 | 0.2044 |

Main findings:

- Both motion-only networks are really better than CV on all six datasets.
- Adding the social features never made a network really better, and made it really worse in 6 of 12 comparisons.
  The damage comes mostly from people standing still.
- The LSTM is not generally better than the plain RNN.
- RAG beats CV on 5 of 6 datasets, by at most 6.7%.

## Repository layout

| Path | What it is |
|---|---|
| `run_dataset.py` | The whole pipeline for one dataset: cleaning, DBSCAN groups, motion and social features, H-step target, person split, RAG with K sweep, CV, the four networks, evaluation with bootstrap intervals |
| `make_figures.py` | Every figure and diagram in the report, made from the files in `results_h5/` |
| `window_average_stats.py` | Averages RMSE over the four history lengths, draws the per-scene average-RMSE figure, and runs the paired t-tests across scenes |
| `raw/` | The ETH/UCY annotation files (frame, pedestrian id, x, y) |
| `results_h5/` | Outputs of the final run (one folder per dataset plus the combined tables) |
| `results_window_horizon/` | Outputs of the history window x horizon experiment (see below) |
| `figures/` | The figures used in the report |

## How to run

Python 3.10 or newer.

```bash
pip install -r requirements.txt

python run_dataset.py raw/eth/test/biwi_eth.txt eth
python run_dataset.py raw/hotel/test/biwi_hotel.txt hotel
python run_dataset.py raw/univ/test/students001.txt univ1
python run_dataset.py raw/univ/test/students003.txt univ3
python run_dataset.py raw/zara1/test/crowds_zara01.txt zara1
python run_dataset.py raw/zara2/test/crowds_zara02.txt zara2

python make_figures.py
```

All six runs take about 6.5 minutes on a MacBook Pro with Apple silicon, using the CPU only.
`--horizon 1` runs the earlier next-step setup, and `--no-lstm` skips the networks, so PyTorch is not needed.

Each run writes `results_h5/<dataset>/`:

- `methods.csv`: mean error, RMSE and K for each method
- `comparisons.csv`: gains with 95% intervals
- `ksweep.csv`: RAG validation error for every K
- `predictions.csv`: every test row with each method's prediction and error
- `features.csv`

The combined tables are `results_h5/all_datasets_methods.csv` and `results_h5/all_datasets_comparisons.csv`.

## Extra experiment: history window x horizon

Question: does a longer history separate the RNN from the LSTM? `run_dataset.py --window-experiment`
repeats the comparison for history windows of **8, 16, 32 and 64 rows** (8 is the window used above) and
horizons of **5, 15, 25, 35 and 50 steps** (2 to 20 seconds), on all six datasets, for CV, RAG and the four networks.

- One person-level split per dataset (test 20%, seed 42; validation 15% of the rest, seed 0), shared by every cell.
- For a given horizon, every method and window is scored on the same rows. A window reaches back up to W rows;
  frames before a person appears are zeros with a valid flag of 0, so the window changes only how much history
  a network may see. `mean_history_rows` records how much it actually saw.
- RAG has no window; its K is chosen for each horizon on the validation pedestrians.
- Paired 95% person-level intervals for RNN vs LSTM (for each input set) and motion only vs motion + social.
- Cells with fewer than 5 test pedestrians are skipped: 92 of the 120 cells were run.

```bash
python run_dataset.py --window-experiment              # all six datasets (several hours on a laptop CPU)
python run_dataset.py --window-experiment --plot-only  # redraw the figures from the saved results
```

The run is resumable: finished cells are kept, so the same command continues after an interruption.
Outputs in `results_window_horizon/`: `results_comparison.csv` (mean error, RMSE and median for every
dataset x window x horizon x method), `comparisons.csv` (paired gains with 95% intervals),
`data_availability.csv` (rows and pedestrians per dataset and horizon) and `figures/` (two figures per dataset).

Findings:

- A longer window does not separate RNN and LSTM. Real differences between the motion-only networks:
  8, 7, 5 and 6 of 23 cells for windows 8, 16, 32 and 64, with no consistent winner (RNN 17, LSTM 9).
- At a 5-step horizon the window changes errors by about 1 cm or less on every dataset.
- At long horizons on Univ1 and Univ3, where people have long histories, errors are lower with longer windows
  (e.g. Univ3 at 35 steps, LSTM motion only: 3.87 m with 8 rows, 3.45 m with 64), but not consistently, and
  windows were not compared with each other statistically.
- On ETH, Hotel and Zara1 most people have only about 7-15 earlier rows, so longer windows add little.
- Motion only beats motion + social in 80 of the 82 real differences.
- Some cells have few test pedestrians (for example Hotel at 25 steps: 5), and many tests are made
  (368), so single significant cells should be read with caution.

## Paired t-tests across scenes

`window_average_stats.py` reads `results_window_horizon/results_comparison.csv` and writes:

- `results_window_horizon/avg_rmse_over_windows.csv` - each method's RMSE averaged over N = 8, 16, 32 and 64,
  one row per scene and horizon.
- `results_window_horizon/paired_ttest_results.csv` - 15 method comparisons x 4 horizons = 60 paired t-tests
  (`scipy.stats.ttest_rel`), with the scenes as the paired units. H = 50 is left out: only two scenes reach it.
- `results_window_horizon/figures/fig3_avg_rmse_all_datasets.png` - average RMSE against horizon, one panel per
  scene, with +/-1 SD over the four windows.

Run it after `run_dataset.py` has produced `results_comparison.csv`:

```
python window_average_stats.py
```

Findings: the networks beat constant velocity significantly at every horizon; no test separates RNN from LSTM;
motion-only beats motion+social significantly at H = 35.

## Data

The ETH [1] and UCY [2] pedestrian datasets, in the commonly used text format (frame, pedestrian id, x, y in meters).

[1] S. Pellegrini, A. Ess, K. Schindler, L. Van Gool, "You'll never walk alone: Modeling social behavior for multi-target tracking," ICCV 2009.
[2] A. Lerner, Y. Chrysanthou, D. Lischinski, "Crowds by example," Computer Graphics Forum, 2007.
