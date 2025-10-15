from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from src.pipeline.make_dataset import NormalizeColumns, DatesTransfer, MapTotalStops, DurationToMinutes, AdditionalInfoToNumeric, TimePartsExtractor, ColWise
import numpy as np
from src.pipeline.evaluate import rmse, mape
import pandas as pd
from src.utils.helpers import load_data
import mlflow
import mlflow.sklearn
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer
from  src.pipeline.make_features import MonthCyclical
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]          # .../AIR_TICKET_PRICE
CONFIG_PATH  = PROJECT_ROOT / "configs" / "params.yaml"
DATA_DIR     = PROJECT_ROOT / "data"
TRAIN_PATH   = DATA_DIR / "Data_Train.xlsx"                 # adjust names if different
TEST_PATH    = DATA_DIR / "Test_set.xlsx"

for p in [CONFIG_PATH, TRAIN_PATH]:
    print(f"{p} -> exists: {p.exists()}")

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)


# Step 1. Load data
X, y = load_data(TRAIN_PATH)

# Map model names to actual classes
model_map = {
    "LGBMRegressor": LGBMRegressor
}
param_grids = []
for name, grid in config["param_grids"].items():
    model_class = model_map[grid["model"][0]]
    grid_copy = grid.copy()
    grid_copy["model"] = [model_class(random_state=42)] if name != "svr" else [model_class()]
    param_grids.append(grid_copy)

# Step 2. Define the pipeline

pre_features = Pipeline([
    ("normalize_cols", NormalizeColumns),
    ("dates_transfer", DatesTransfer()),
    ("map_total_stops", MapTotalStops()),
    ("duration_to_min", DurationToMinutes()),
    ("add_info_to_numeric", AdditionalInfoToNumeric(threshold=0.01)),
    ("time_parts", TimePartsExtractor()),
])

fe = Pipeline([
    ("month_cyclical", MonthCyclical(month_col="journey_month")),
    # add other FE steps here (flags, ratios, etc.)
])

full_pipeline = Pipeline([
    ("pre_features", pre_features),        # your domain transforms
    ("feature_engineering", fe),           # new columns like sin/cos month
    ("colwise", ColWise),     # impute/encode/scale
    ("model", Ridge(alpha=1.0)),
])

# Step 3. Set up MLflow experiment and autologging
mlflow.set_tracking_uri("file:./mlruns")       # local tracking
mlflow.set_experiment("airline-price-forecasting")

# Autolog captures sklearn params, cv results, and the final estimator
mlflow.sklearn.autolog(log_models=True, log_input_examples=False)

# Step 4. Grid search with cross-validation inside an MLflow run
rmse_scorer = make_scorer(rmse, greater_is_better=False)  # minimize
mape_scorer = make_scorer(mape, greater_is_better=False)  # minimize

with mlflow.start_run(run_name="ridge_lgbm_svr_grid"):
    gcv = GridSearchCV(
        estimator=full_pipeline,
        param_grid=param_grids,
        scoring={"rmse": rmse_scorer, "mape": mape_scorer},
        refit="rmse",
        cv=5, n_jobs=-1, return_train_score=False
    )
    gcv.fit(X, y)

    # Log human-friendly (positive) metrics for the best model
    mlflow.log_metric("best_cv_rmse",  -gcv.best_score_)  # negate because scorer is "negative"
    # find the index for the refit scorer in cv_results_ and log MAPE too
    best_idx = gcv.best_index_
    best_mape_neg = gcv.cv_results_["mean_test_mape"][best_idx]
    mlflow.log_metric("best_cv_mape",  -best_mape_neg)

    # Optionally log the whole cv table as an artifact
    import pandas as pd, io
    cv_df = pd.DataFrame({
        "params": gcv.cv_results_["params"],
        "mean_test_rmse": gcv.cv_results_["mean_test_rmse"],
        "mean_test_mape": gcv.cv_results_["mean_test_mape"],
        "rank_test_rmse": gcv.cv_results_["rank_test_rmse"],
    })
    buf = io.BytesIO(cv_df.to_csv(index=False).encode("utf-8"))
    mlflow.log_artifact(local_path=mlflow.artifacts.download_artifacts(artifact_uri="."))  # no-op to init
    with open("cv_results.csv", "wb") as f:
        f.write(buf.getvalue())
    mlflow.log_artifact("cv_results.csv")

    # Log and register the best estimator
    mlflow.sklearn.log_model(
        sk_model=gcv.best_estimator_,
        artifact_path="model",
        registered_model_name="airfare-regressor"  # optional: uses the Model Registry
    )

# Later, load for inference:
# loaded = mlflow.sklearn.load_model("runs:/<run_id>/model")
# y_pred = loaded.predict(X_test)
