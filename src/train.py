from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from src.pipeline import MODEL_PARAMS, build_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_PATH = ROOT / "models" / "fraud_pipeline.joblib"
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return train_test_split(X, y, test_size=0.2, stratify=y,
                            random_state=RANDOM_STATE)


def evaluate(pipeline, X, y, threshold=0.5):
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }


def main():
    X_train, X_test, y_train, y_test = load_data()
    pipeline = build_pipeline(RANDOM_STATE)

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run(run_name="lgbm_pipeline"):
        pipeline.fit(X_train, y_train)
        metrics = evaluate(pipeline, X_test, y_test)
        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_metrics(metrics)

        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))
        print({k: round(v, 4) for k, v in metrics.items()})

    loaded = joblib.load(MODEL_PATH)
    print("Reload check:", loaded.predict_proba(X_test.head(3))[:, 1])


if __name__ == "__main__":
    main()