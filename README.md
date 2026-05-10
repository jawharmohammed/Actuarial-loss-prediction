# Actuarial Loss Estimation

Code and notebooks for a Kaggle competition predicting incurred claim costs.

## Structure

```
ACTUARIAL-LOSS-ESTIMATION/
├── src/actuarial_loss_estimation/      # production package
│   ├── paths.py / config.py / utils.py
│   ├── data/                           # IO + train/val split
│   ├── features/                       # date/keyword/tfidf/embeddings/preprocessor + build orchestrator
│   ├── models/                         # baselines, lightgbm, optuna tuning, evaluate
│   └── pipelines/                      # python -m … entry points
├── configs/                            # YAML configs (data, features, baseline, lightgbm)
├── notebooks/                          # exploratory notebooks
├── data/{raw,processed,submissions}/
├── tests/
├── main.py
└── pyproject.toml
```

## Quick start

```bash
pip install uv
uv sync
source .venv/bin/activate
```

Place the Kaggle CSVs at `data/raw/train.csv` and `data/raw/test.csv`.

## Pipelines

All pipelines are runnable as modules. Add `--help` for options.

```bash
# 1. Build processed features (writes data/processed/{*_features.parquet, y_*_log.npy, embeddings_*.npy})
python -m actuarial_loss_estimation.pipelines.build_features
python -m actuarial_loss_estimation.pipelines.build_features --no-embeddings   # skip OpenAI calls

# 2. Train Dummy / Ridge / LightGBM baselines and write a submission
python -m actuarial_loss_estimation.pipelines.train_baseline

# 3. Optuna HPO + final LightGBM retrain + submission
python -m actuarial_loss_estimation.pipelines.train_lightgbm
python -m actuarial_loss_estimation.pipelines.train_lightgbm --use-embeddings
python -m actuarial_loss_estimation.pipelines.train_lightgbm --n-trials 5      # quick smoke
```

OpenAI embeddings require `OPENAI_API_KEY` in the environment.

## Configs

Edit `configs/*.yaml` to tweak behaviour without touching code:

- `data.yaml`     — target / id / split / target cap.
- `features.yaml` — clip thresholds, TF-IDF + SVD, OpenAI embedding settings, drop columns.
- `baseline.yaml` — Ridge alpha, LightGBM defaults, embeddings on/off, submission filename.
- `lightgbm.yaml` — Optuna budget, search space bounds, final-train estimator scaling.

## Notebooks

- `01_eda.ipynb` — EDA, schema, missingness, target distributions.
- `02_feature_engineering.ipynb` — original feature-engineering notebook (mirrored by `src/.../features/`).
- `03_baseline.ipynb` — baseline models notebook (mirrored by `pipelines/train_baseline.py`).
- `04_lightgbm_optuna.ipynb` — Optuna HPO notebook (mirrored by `pipelines/train_lightgbm.py`).

The package in `src/` is the canonical implementation of the notebooks for repeatable runs.
