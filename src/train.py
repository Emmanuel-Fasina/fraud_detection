import os
from pathlib import Path
import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/creditcard.csv"
RANDOM_STATE = 42  # use the same number as your notebook


def load_and_prepare():
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    df["Amount_log"] = np.log1p(df["Amount"])
    df["Hour"] = (df["Time"] // 3600) % 24
    df = df.drop(columns=["Time", "Amount"])
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return train_test_split(X, y, test_size=0.2, stratify=y,
                            random_state=RANDOM_STATE)


def main():
    X_train, X_test, y_train, y_test = load_and_prepare()
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ratio = (y_train == 0).sum() / (y_train == 1).sum()
    params = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15,
              "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8, "random_state": 42, "n_jobs": -1, "verbose": -1}  # use your best run's value
    model = LGBMClassifier(**params)
    ROOT = Path(__file__).resolve().parent.parent
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run(run_name="lightgbm_train_py"):
        mlflow.log_params(params)
        model.fit(X_train_s, y_train)
        proba = model.predict_proba(X_test_s)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = {
            "pr_auc": average_precision_score(y_test, proba),
            "roc_auc": roc_auc_score(y_test, proba),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        }
        mlflow.log_metrics(metrics)
        os.makedirs("models", exist_ok=True)
        joblib.dump({"model": model, "scaler": scaler}, "models/fraud_model.joblib")
        mlflow.log_artifact("models/fraud_model.joblib")
        print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()