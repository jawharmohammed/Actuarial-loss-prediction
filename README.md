# Actuarial Loss Estimation

Code and notebooks for the `Actuarial loss prediction` Kaggle competition predicting `UltimateIncurredClaimCost`.

## Project walkthrough

The four notebooks form a sequential pipeline; each one builds on artifacts from the previous step. The `src/` package mirrors them as runnable, repeatable modules.

### 1. EDA — [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)
Loads the raw train/test CSVs, inspects schema, dtypes, and missingness, and characterises the prediction problem.
- **Target is extremely right-skewed** (skew ≈ 37.6, kurtosis ≈ 3 940). The top 1 % of claims exceed \$139 k and the top 0.1 % exceed \$333 k → modelling in `log1p` space and capping the target around \$1 M is essential.
- **Missingness is negligible** — only `MaritalStatus` has 29 nulls (0.05 %), no complex imputation needed.
- **Outlier-prone features** identified: `HoursWorkedPerWeek` has impossible values up to 640 (clip at 80), `WeeklyWages` and `InitialIncurredClaimCost` are heavily skewed (clip at the 99.5th percentile + `log1p`).
- **`InitialIncurredClaimCost` is the strongest single predictor** (Pearson r ≈ 0.40 with the log target).
- **Free-text descriptions are short** (median 7 words, max 14) and the costliest claims cluster around back strains, soft-tissue injuries, and fractures → keyword flags for body part / injury type should carry signal.
- **No covariate shift** between train and test (max numeric mean drift ≈ 3.3 %), so standard k-fold CV is a good strategy for training.

### 2. Feature engineering — [`notebooks/02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb)
Builds the processed feature matrices and persists them under `data/processed/` for downstream notebooks.
- Applies the EDA-derived clips, then derives **temporal cyclical features** (`AccidentMonth_{sin,cos}`, `AccidentDayOfWeek_{sin,cos}`, `ReportingDelay_log1p`) and **wage/cost ratios** (`HourlyWage`, `DailyWage`, `InitialCostToWageRatio`, `InitialCost_log1p`).
- Extracts **binary keyword flags** from `ClaimDescription` for injury mechanism (fall, strain, fracture, …), body part (back/neck, head, …) and severity (surgery, amputation, permanent), plus a composite `claim_desc_severity_score`.
- Reduces the description to **10 TF-IDF + TruncatedSVD components**; the SVD pertinence visualisation shows each component's variance share, its Pearson correlation with `log1p(target)`, and its top loading terms (e.g. components anchored on "surgery / fracture / back" act as severity proxies).
- Generates **OpenAI `text-embedding-3-small` sentence embeddings** (1 536-dim) for the same descriptions, batched and run concurrently against the API.
- Fits a `ColumnTransformer` (log-wages, ordinal `PartTimeFullTime`, one-hot `Gender` / `MaritalStatus` with mode imputation) and writes `train/val/test_features.parquet`, `y_{train,val}_log.npy`, and `embeddings_{train,val,test}.npy`.

### 3. Baselines — [`notebooks/03_baseline.ipynb`](notebooks/03_baseline.ipynb)
Establishes reference performance and a unified evaluation framework (RMSE / MAE / MedAE / MAPE / R² in dollar space).
- Trains three baselines on the processed features: **Dummy mean**, **Ridge** (median-impute → standard-scale → `Ridge(alpha=10)`) and **LightGBM** with sensible defaults.
- Trains a fourth model: **LightGBM + tabular + PCA-50 of the OpenAI embeddings** to test whether sentence vectors add signal on top of keyword flags + TF-IDF SVD.
- Compares all models, plots **gain-based feature importance**, a **predicted-vs-true log-log scatter** for the best model, and writes a Kaggle submission for it.

### 4. LightGBM HPO — [`notebooks/04_lightgbm_optuna.ipynb`](notebooks/04_lightgbm_optuna.ipynb)
Tunes LightGBM with Optuna, scoring trials by mean RMSE/$ over **5-fold CV on the training set only** (val held out for the final honest check).
- Search space covers `learning_rate`, tree shape (`num_leaves`, `max_depth`, `min_child_samples`), regularisation (`reg_alpha`, `reg_lambda`, `min_split_gain`), sampling (`subsample`, `colsample_bytree`), and a categorical `target_type ∈ {log1p, raw}` — when `raw`, the objective itself becomes a hyperparameter (`regression`, `tweedie`, `gamma`).
- Reports HPO history, parameter-importance plots, top-30 feature importances on the final model, and writes the tuned submission.

## Structure

```
ACTUARIAL-LOSS-ESTIMATION/
├── src/actuarial_loss_estimation/      
│   ├── paths.py / config.py / utils.py
│   ├── data/                           # IO + train/val split
│   ├── features/                       # date/keyword/tfidf/embeddings/preprocessor + build orchestrator
│   ├── models/                         # baselines, lightgbm, optuna tuning, evaluate
│   └── pipelines/                      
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

OpenAI embeddings require `OPENAI_API_KEY` in the `.env` file.

## Configs

- `data.yaml`     — target / id / split / target cap.
- `features.yaml` — clip thresholds, TF-IDF + SVD, OpenAI embedding settings, drop columns.
- `baseline.yaml` — Ridge alpha, LightGBM defaults, embeddings on/off, submission filename.
- `lightgbm.yaml` — Optuna budget, search space bounds, final-train estimator scaling.

## Notebooks

- `01_eda.ipynb` — EDA, schema, missingness, target distributions.
- `02_feature_engineering.ipynb` — original feature-engineering notebook (mirrored by `src/.../features/`).
- `03_baseline.ipynb` — baseline models notebook (mirrored by `pipelines/train_baseline.py`).
- `04_lightgbm_optuna.ipynb` — Optuna HPO notebook (mirrored by `pipelines/train_lightgbm.py`).
