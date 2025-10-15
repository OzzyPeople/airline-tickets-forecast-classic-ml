# src/serving/inference.py
import os
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))

# 1) Point MLflow to the store that contains your 'models/' folder
TRACKING_URI = r"file:///C:/Users/ozzyg/Documents/mydocs/1_work/AIR_TICKET_PRICE/src/pipeline/mlruns"
mlflow.set_tracking_uri(TRACKING_URI)

# 2) (Option A) Load by name + stage (if you set registered_model_name in training)
MODEL_NAME = "airfare-regressor"
MODEL_URI  = f"models:/{MODEL_NAME}/1"          # or "models:/airfare-regressor/Production"

# If you want the newest version automatically, use the client:
# client = MlflowClient(tracking_uri=TRACKING_URI)
# versions = client.search_model_versions(f"name='{MODEL_NAME}'")
# latest_ver = max(int(v.version) for v in versions)
# MODEL_URI = f"models:/{MODEL_NAME}/{latest_ver}"

print("Loading:", MODEL_URI)
model = mlflow.sklearn.load_model(MODEL_URI)

def predict_from_file(xlsx_path: str):
    X = pd.read_excel(xlsx_path)  # raw columns; your pipeline handles preprocessing
    return model.predict(X)

if __name__ == "__main__":
    test_path = os.path.join(PROJECT_ROOT, "data", "Test_set.xlsx")
    preds = predict_from_file(test_path)
    print(preds)

