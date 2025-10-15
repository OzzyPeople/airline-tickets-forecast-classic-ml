# Airline Ticket Prices Forecast

A reproducible machine learning pipeline for forecasting airline ticket prices. It includes feature engineering, model training with cross-validated hyperparameter search, and experiment tracking using MLflow. The project uses scikit-learn pipelines and LightGBM, managed with Poetry.

## Features
- End-to-end sklearn `Pipeline` with custom transformers
- LightGBM and linear baseline model; grid search over hyperparameters
- Metrics: RMSE and MAPE
- MLflow experiment tracking with local file backend (`src/pipeline/mlruns`)
- Configurable hyperparameter grids via `configs/params.yaml`

## Project structure
```text
AIR_TICKET_PRICE/
├─ configs/
│  └─ params.yaml                 # model search grids
├─ data/
│  ├─ Data_Train.xlsx             # training data (expects `price` target)
│  └─ Test_set.xlsx               # optional test set
├─ notebook/
│  └─ preprocess.ipynb            # exploratory / preprocessing notebook
├─ src/
│  ├─ pipeline/
│  │  ├─ make_dataset.py          # transformers: dates, duration, stops, etc.
│  │  ├─ make_features.py         # feature engineering (e.g., MonthCyclical)
│  │  ├─ training.py              # main training + MLflow logging
│  │  ├─ evaluate.py              # rmse, mape
│  │  └─ mlruns/                  # local MLflow runs (auto-created)
│  ├─ utils/
│  │  └─ helpers.py               # data loading / parsing helpers
│  └─ serving/                    # (placeholder for inference/serving code)
├─ pyproject.toml                 # Poetry project & dependencies
├─ poetry.lock
└─ README.md
```

## Installation
This project uses Python 3.11 and Poetry.

1) Install Poetry (if you don't have it):
```bash
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
```
You may need to restart your shell so that `poetry` is on PATH.

2) Install dependencies:
```bash
poetry install
```

3) Activate the virtualenv for your shell session:
```bash
poetry env use 3.11
poetry shell
```

## Data format
Training file `data/Data_Train.xlsx` must include a `price` column as the target and, at minimum, the following feature columns (case-insensitive; spaces are normalized to snake_case):
- `date_of_journey` (e.g., `24/03/2019`)
- `dep_time` (e.g., `22:20`)
- `arrival_time` (e.g., `01:10 25 Mar` or `01:10`)
- `duration` (e.g., `2h 50m`, `3h`, or `45m`)
- `total_stops` (e.g., `non-stop`, `1 stop`, `2 stops`)
- `additional_info` (e.g., `No info`, `In-flight meal not included`)
- other typical columns from airline fare datasets (e.g., `airline`, `source`, `destination`, `route`)

Columns are normalized to lowercase snake_case internally.

## Configuration
Hyperparameter search grids are defined in `configs/params.yaml`. Example:
```yaml
param_grids:
  lightgbm:
    model:
      - LGBMRegressor
    model__n_estimators: [300, 700]
    model__learning_rate: [0.03, 0.1]
    model__num_leaves: [31, 63]
    model__max_depth: [-1, 8]
```
You can add more models and grids following the same pattern.

## Training & experiment tracking
Run the training pipeline (from the project root):
```bash
poetry run python -m src.pipeline.training
```
What happens:
- Data is loaded from `data/Data_Train.xlsx` via `src/utils/helpers.py`.
- A preprocessing pipeline parses dates and times, transforms duration and stops, extracts calendar/time parts, and encodes/standardizes features.
- GridSearchCV runs cross-validation with metrics RMSE and MAPE.
- MLflow logs metrics, parameters, CV results, and the best model artifacts to `src/pipeline/mlruns`.

To explore results:
- Open the local MLflow UI:
```bash
poetry run mlflow ui --backend-store-uri src/pipeline/mlruns --port 5000
```
Then visit `http://127.0.0.1:5000` in your browser.

## Inference
After training, you can load the best model from a specific run using MLflow model URIs, for example:
```python
python -m src.serving.inference

```
You can find `<run_id>` in the MLflow UI.

## Troubleshooting
- If `Data_Train.xlsx` is missing or columns differ, adjust file paths and parsing in `src/utils/helpers.py` and transformers in `src/pipeline/make_dataset.py`.
- Ensure your Python version matches `pyproject.toml` (3.11).
- If MLflow UI shows no runs, verify you executed `training.py` and that `src/pipeline/mlruns` was created.
- On Windows PowerShell, prefer running commands within `poetry shell` to ensure the virtualenv is active.

## License
MIT
