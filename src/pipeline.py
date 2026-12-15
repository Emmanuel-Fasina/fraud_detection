import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time"] + V_COLUMNS + ["Amount"]
FEATURE_COLUMNS = V_COLUMNS + ["Amount_log", "Hour"]

# The settings of your best run, lgbm_no_weight
MODEL_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Turns raw payment columns into the columns the model uses."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        missing = [c for c in RAW_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        out = X.copy()
        out["Amount_log"] = np.log1p(out["Amount"])
        out["Hour"] = (out["Time"] // 3600) % 24
        return out[FEATURE_COLUMNS]


def build_pipeline(random_state=42):
    return Pipeline([
        ("features", FeatureBuilder()),
        ("scaler", StandardScaler()),
        ("model", LGBMClassifier(**MODEL_PARAMS, random_state=random_state,
                                 n_jobs=-1, verbose=-1)),
    ])