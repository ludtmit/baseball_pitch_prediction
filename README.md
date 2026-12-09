# Predicting the Next Baseball Pitch (ECE 539, Team G19)

Given the pitcher, the batter, the ball-strike count and the previous pitches of the at-bat, predict the next pitch's category with a probability for each: fastball, offspeed, breaking or slider. Data: 2026 MLB regular-season Statcast pitches via [pybaseball](https://github.com/jldbc/pybaseball).

## Results (held-out test set, Aug 31 – Sep 27, 107,395 pitches, scored once)

| Model | Accuracy | Balanced accuracy | Log loss (lower is better) | Breaking-ball recall |
|---|---|---|---|---|
| League mix (always picks fastball) | 56.3% | 25.0% | 1.135 | 0% |
| Pitcher's mix (proposal baseline) | 56.6% | 27.0% | 1.010 | 1.4% |
| Pitcher × count mix | 57.1% | 31.3% | 0.989 | 7.0% |
| **Full model, 3 networks (selected on dev)** | **57.6%** | **35.0%** | **0.951** | **11.2%** |
| Full model without pitch history | 57.3% | 34.4% | 0.958 | 9.4% |
| Full model, class-weighted loss | 43.0% | 50.8% | 1.134 | 57.8% |
| Full model, balanced training sample | 41.3% | 48.9% | 1.176 | 60.2% |
| Pretrained branches, then fine-tuned | 57.5% | 36.4% | 0.948 | 10.6% |

The final model was chosen by lowest **dev** log loss before the test set was scored. The pretraining comparison was added afterward. Full tables: `P3/results_dev.csv`, `P3/results_test.csv`, `P3/results_pretraining.csv`.

## System

Pitcher MLP (pitcher embedding + game state) and hitter MLP (batter embedding + count, batter side, last 5 pitches) each output 4 pitch probabilities. A combination MLP takes those 8 probabilities plus 2 matchup flags (same-hand, pitcher throws right) and outputs the final 4 probabilities. All three networks are trained end to end with Adam: loss = final cross-entropy + 0.5 × each branch's own cross-entropy. Players with fewer than 100 training pitches share one "unknown player" embedding.

## Layout

| Folder | Owner | Contents |
|---|---|---|
| `P1/` | P1 | Data pipeline, shared train/dev/test split, baselines (`pipeline.py`, `baselines.ipynb`, `test_pipeline.py`) |
| `P2/` | P2 | Pitcher MLP design notes; its code is in `P3/baseball_predict.ipynb` ("Mitchell A/B" cells) |
| `P3/` | P3 | The full system in `baseball_predict.ipynb`: features, hitter MLP, pitcher MLP, combination MLP, final experiments; saved results CSVs |
| `P4/` | P4 | Evaluation: accuracy, log loss, confusion matrix (`evaluate.py`) |
| `statcast_2026.parquet` | all | Shared data snapshot (2026 regular season) |

## Setup

Python 3.10+ or Google Colab (a T4 GPU runtime is recommended for the model).

```
pip install -r requirements.txt
```

## Data

The notebook loads `statcast_2026.parquet` straight from this repository, so no download step is needed. To rebuild the data from Statcast instead, uncomment cell A in the notebook, or run `python P1/pipeline.py` (about 20+ minutes; it saves `data/statcast_2026.csv.gz`).

Split: whole games in date order, earliest 70% train (498,004 pitches), next 15% dev (107,233), latest 15% test (107,395). No game is split across sets.

## Run

**Full model and final results:** open `P3/baseball_predict.ipynb` in Colab and run the cells top to bottom, skipping cell A (optional Statcast download), cell F (an early general model) and the download cells. Cell J trains the four model variants with early stopping on dev, selects one on dev, scores the test set once and saves `results_dev.csv` and `results_test.csv` (about 10 minutes on a T4 GPU). Cell K runs the pretraining comparison.

**Baselines and evaluator:**

```
python P1/test_pipeline.py              # self-check of the pipeline on made-up data
python P1/pipeline.py                   # baselines on dev -> data/dev_*.csv
python P4/evaluate.py data/dev_pitcher_mix.csv
```

Class order differs between files: the notebook uses fastball, slider, offspeed, breaking; P1 and P4 use fastball, offspeed, breaking, slider. Notebook cell I exports predictions by class name in P4's order.
