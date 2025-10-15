import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn import set_config
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer, make_column_selector
from src.utils.helpers import _parse_arrival_time, normalize_columns

set_config(transform_output="pandas")  # keep DataFrame outputs with column names



NormalizeColumns = FunctionTransformer(
    normalize_columns, feature_names_out="one-to-one"
)

class DatesTransfer(BaseEstimator, TransformerMixin):
    """
    - date_of_journey -> datetime (dayfirst)
    - dep_time -> datetime (HH:MM)
    - arrival_time -> flexible parser
    """
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X['date_of_journey'] = pd.to_datetime(
            X['date_of_journey'], format='%d/%m/%Y', errors='coerce'
        )
        X['dep_time_parsed'] = X['dep_time'].astype(str).str.strip().apply(
            lambda t: pd.to_datetime(t, format='%H:%M', errors='coerce')
        )
        X['arrival_time_parsed'] = X['arrival_time'].apply(_parse_arrival_time)
        return X

# --- 3) total_stops -> num_stops ---------------------------------------------
class MapTotalStops(BaseEstimator, TransformerMixin):
    """
    - Fill NA with '0'
    - 'non-stop' -> 0
    - '1 stop' / '2 stops' -> extract leading integer
    """
    def fit(self, X, y=None):
        return self
    def _to_int(self, s):
        s = str(s).lower().strip()
        if s in ('', 'nan'):
            return 0
        if 'non' in s:
            return 0
        m = re.search(r'(\d+)', s)
        return int(m.group(1)) if m else np.nan
    def transform(self, X):
        X = X.copy()
        X['total_stops'] = X['total_stops'].fillna('0')
        X['num_stops'] = X['total_stops'].apply(self._to_int)
        X = X.drop(columns=['total_stops'])
        return X

# --- 4) Duration -> minutes ---------------------------------------------------
class DurationToMinutes(BaseEstimator, TransformerMixin):
    """
    Parses strings like:
      '2h 50m' -> 170
      '3h'     -> 180
      '45m'    -> 45
    """
    def fit(self, X, y=None):
        return self
    def _duration_to_min(self, s):
        s = str(s).strip().lower()
        if s in ('', 'nan'):
            return np.nan
        h = m = 0
        m1 = re.search(r'(\d+)\s*h', s)
        m2 = re.search(r'(\d+)\s*m', s)
        if m1: h = int(m1.group(1))
        if m2: m = int(m2.group(1))
        # handle bare number like '2h' or '50m' covered above; for '120' assume minutes
        if not (m1 or m2) and s.isdigit():
            return int(s)
        return 60*h + m
    def transform(self, X):
        X = X.copy()
        X['dur_min'] = X['duration'].apply(self._duration_to_min)
        X = X.drop(columns=['duration'])
        return X

# --- 5) Additional_Info -> numeric flags with learned rare categories ---------
class AdditionalInfoToNumeric(BaseEstimator, TransformerMixin):
    """
    - s = additional_info normalized (lower, strip)
    - additional_unknown: ['no info','no_info']
    - meal_included: 1 if NOT 'in-flight meal not included'
    - checkin_baggage_included: 1 if NOT 'no check-in baggage included'
    - other: 1 if value is in rare categories (learned on fit, excl. 'no info' group)
    """
    def __init__(self, threshold=0.01):
        self.threshold = threshold
        self.rare_cats_ = None
        self.fields_com_ = {'no info', 'no_info'}
    def fit(self, X, y=None):
        s = X['additional_info'].astype(str).str.strip().str.lower()
        ratio = s.value_counts(normalize=True, dropna=False)
        rare = set(ratio[ratio < self.threshold].index)
        self.rare_cats_ = {c for c in rare if c not in self.fields_com_}
        return self
    def transform(self, X):
        X = X.copy()
        s = X['additional_info'].astype(str).str.strip().str.lower()
        X['add_unknown'] = s.isin(self.fields_com_).astype(int)
        X['meal_incl'] = (~s.eq('in-flight meal not included')).astype(int)
        X['checkin_baggage_incl'] = (~s.eq('no check-in baggage included')).astype(int)
        X['add_other'] = s.isin(self.rare_cats_).astype(int)
        X = X.drop(columns=['additional_info'])
        return X

class TimePartsExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['journey_week'] = X['date_of_journey'].dt.isocalendar().week
        X['journey_week_day'] = X['date_of_journey'].dt.dayofweek
        #X['journey_year'] = X['date_of_journey'].dt.year
        X['journey_month'] = X['date_of_journey'].dt.month
        X['journey_day'] = X['date_of_journey'].dt.day
        X['arr_hour'] = X['arrival_time_parsed'].dt.hour
        X['arr_minute'] = X['arrival_time_parsed'].dt.minute
        X['dep_hour'] = X['dep_time_parsed'].dt.hour
        X['dep_minute'] = X['dep_time_parsed'].dt.minute
        X = X.drop(columns=['route', 'dep_time', 'date_of_journey', 'arrival_time_parsed', 'arrival_time', 'dep_time_parsed'])
        return X

numeric_selector = make_column_selector(dtype_include=np.number)
categorical_selector = make_column_selector(dtype_include=object)

ColWise = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()), #for linear models
    ]), numeric_selector),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), categorical_selector),
], remainder="passthrough") #keeps all columns not specified in the transformers
