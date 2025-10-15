from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class MonthCyclical(BaseEstimator, TransformerMixin):
    def __init__(self, month_col="journey_month"):
        self.month_col = month_col
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        m = X[self.month_col].astype(int)
        X["journey_month_sin"] = np.sin(2*np.pi*m/12)
        X["journey_month_cos"] = np.cos(2*np.pi*m/12)
        X = X.drop(columns=['journey_month'])
        return X

