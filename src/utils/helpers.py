import pandas as pd
from datetime import datetime

def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_excel(file_path)
    df = pd.read_excel(file_path)
    df = df.copy()
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df = df.drop_duplicates()
    X = df.drop(columns=["price"])
    y = df["price"].values
    return X, y

# --- 1) Column normalization (lowercase + snake_case)
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    return df

# --- 2) Time parsing
def _parse_arrival_time(x):
    s = str(x).strip()
    for fmt in ['%H:%M %d %b', '%Y-%m-%d %H:%M:%S', '%H:%M']:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return pd.NaT