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
| `run_dataset.py` | The whole pipeline for one dataset: cleaning, DBSCAN groups, motion and social features, 5-step target, person split, RAG with K sweep, CV, the four networks, evaluation with bootstrap intervals |
| `make_figures.py` | Every figure and diagram in the report, made from the files in `results_h5/` |
| `neo4j/load.cypher` | Builds the Neo4j graph from the six `predictions.csv` files |
| `neo4j/queries.cypher` | Seven queries: checks, one pedestrian's path and final prediction, per-pedestrian summaries |
| `raw/` | The ETH/UCY annotation files (frame, pedestrian id, x, y) |
| `results_h5/` | Outputs of the final run (one folder per dataset plus the combined tables) |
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

## Neo4j (storing and viewing the predictions)

Neo4j is used only to store and query the final predictions. It plays no part in training or evaluation.

1. In Neo4j Desktop, create and start an instance.
2. Copy the `results_h5` folder into the instance's `import` folder.
3. Run `neo4j/load.cypher` in Query. It expects these node counts:
   - Dataset 6
   - Method 6
   - Pedestrian 373
   - Position 12,904
   - Prediction 66,492
4. Run the queries in `neo4j/queries.cypher` one at a time.

## Data

The ETH [1] and UCY [2] pedestrian datasets, in the commonly used text format (frame, pedestrian id, x, y in meters).

[1] S. Pellegrini, A. Ess, K. Schindler, L. Van Gool, "You'll never walk alone: Modeling social behavior for multi-target tracking," ICCV 2009.
[2] A. Lerner, Y. Chrysanthou, D. Lischinski, "Crowds by example," Computer Graphics Forum, 2007.
