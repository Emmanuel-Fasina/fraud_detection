import joblib
import numpy as np
import pandas as pd
import pytest

from src.pipeline import (FEATURE_COLUMNS, RAW_COLUMNS, FeatureBuilder,
                          build_pipeline)


def make_raw_rows(n=400, seed=0):
    """Makes fake payments with the same columns as the real data."""
    rng = np.random.default_rng(seed)
    data = {"Time": rng.integers(0, 172_800, n).astype(float)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(size=n)
    data["Amount"] = rng.gamma(2.0, 40.0, n)
    return pd.DataFrame(data)[RAW_COLUMNS]


def test_feature_builder_makes_the_right_columns():
    raw = make_raw_rows(5)
    raw.loc[0, "Time"] = 13 * 3600.0   # 13 hours after the start
    raw.loc[1, "Time"] = 37 * 3600.0   # 37 hours after the start, so hour 13 of day 2
    raw.loc[0, "Amount"] = 0.0

    out = FeatureBuilder().transform(raw)

    assert list(out.columns) == FEATURE_COLUMNS
    assert out.loc[0, "Hour"] == 13
    assert out.loc[1, "Hour"] == 13
    assert out.loc[0, "Amount_log"] == 0.0
    assert "Time" not in out.columns
    assert "Amount" not in out.columns


def test_feature_builder_stops_when_a_column_is_missing():
    raw = make_raw_rows(5).drop(columns=["Amount"])

    with pytest.raises(ValueError):
        FeatureBuilder().transform(raw)


def test_saved_pipeline_gives_same_probabilities(tmp_path):
    X = make_raw_rows(400)
    y = (X["V1"] > 1).astype(int)   # a simple rule so the model can learn

    pipe = build_pipeline(random_state=0)
    pipe.fit(X, y)

    path = tmp_path / "pipe.joblib"
    joblib.dump(pipe, path)
    loaded = joblib.load(path)

    before = pipe.predict_proba(X.head(10))[:, 1]
    after = loaded.predict_proba(X.head(10))[:, 1]

    assert before.shape == (10,)
    assert ((before >= 0) & (before <= 1)).all()
    np.testing.assert_allclose(before, after) 