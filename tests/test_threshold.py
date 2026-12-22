import numpy as np
import pytest

from src.threshold import EUR_TO_NGN, cost_at


def test_cost_counts_missed_fraud_and_false_alarms():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.1])
    amounts = np.array([100.0, 50.0, 10.0, 10.0])

    cost, missed, alarms = cost_at(y, proba, amounts, 0.5, false_alarm_cost=1000)

    assert missed == 1
    assert alarms == 1
    assert cost == pytest.approx(50.0 * EUR_TO_NGN + 1000)