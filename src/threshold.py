import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.pipeline import build_pipeline
from src.train import MODEL_PATH, RANDOM_STATE, ROOT, load_data

EUR_TO_NGN = 1475.50            #Excahange Rate from Euro to Naira as at 2026-12-17
FALSE_ALARM_COST_NGN = 1500   # ASSUMPTION: cost to check one flagged payment
GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)


def cost_at(y, proba, amounts, threshold, false_alarm_cost):
    """Total cost in naira, plus how many frauds we missed and false alarms we raised."""
    flagged = proba >= threshold
    missed = (y == 1) & ~flagged
    false_alarms = (y == 0) & flagged
    lost = amounts[missed].sum() * EUR_TO_NGN
    checks = false_alarms.sum() * false_alarm_cost
    return lost + checks, int(missed.sum()), int(false_alarms.sum())


def cost_table(y, proba, amounts, false_alarm_cost):
    rows = []
    for t in GRID:
        cost, missed, alarms = cost_at(y, proba, amounts, t, false_alarm_cost)
        rows.append({"threshold": t, "cost_ngn": cost,
                     "missed": missed, "false_alarms": alarms})
    return pd.DataFrame(rows)


def main():
    X_train, X_test, y_train, y_test = load_data()
    y_tr, y_te = y_train.to_numpy(), y_test.to_numpy()
    amounts_tr = X_train["Amount"].to_numpy()
    amounts_te = X_test["Amount"].to_numpy()

    # 1. Fair scores for the training rows (5-fold cross-validation)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(build_pipeline(RANDOM_STATE), X_train, y_train,
                            cv=cv, method="predict_proba")[:, 1]

    # 2. Pick the threshold on the training scores
    table = cost_table(y_tr, oof, amounts_tr, FALSE_ALARM_COST_NGN)
    best = float(table.loc[table["cost_ngn"].idxmin(), "threshold"])
    print("Best threshold (chosen on training data):", best)

    # 3. What if my false alarm cost guess is wrong?
    for fa in [500, 1500, 5000]:
        t = cost_table(y_tr, oof, amounts_tr, fa)
        pick = t.loc[t["cost_ngn"].idxmin(), "threshold"]
        print(f"If a false alarm costs {fa:>5} naira, the best threshold is {pick}")

    # 4. Judge on the test data, one time
    model = joblib.load(MODEL_PATH)
    proba_te = model.predict_proba(X_test)[:, 1]
    nothing = amounts_te[y_te == 1].sum() * EUR_TO_NGN
    rows = [{"plan": "Flag nothing", "threshold": "-",
             "missed": int((y_te == 1).sum()), "false_alarms": 0,
             "cost_ngn": nothing}]
    for name, t in [("Default 0.5", 0.5), (f"Chosen {best}", best)]:
        cost, missed, alarms = cost_at(y_te, proba_te, amounts_te, t,
                                       FALSE_ALARM_COST_NGN)
        rows.append({"plan": name, "threshold": t, "missed": missed,
                     "false_alarms": alarms, "cost_ngn": cost})
    result = pd.DataFrame(rows)
    result["cost_ngn"] = result["cost_ngn"].map("{:,.0f}".format)
    print(result.to_string(index=False))

    # 5. Save a chart and the chosen threshold
    plt.figure(figsize=(7, 4))
    plt.plot(table["threshold"], table["cost_ngn"] / 1e6)
    plt.axvline(best, linestyle="--")
    plt.xlabel("Threshold")
    plt.ylabel("Total cost (million naira)")
    plt.title("Cost of mistakes on training data")
    (ROOT / "docs").mkdir(exist_ok=True)
    plt.savefig(ROOT / "docs" / "cost_curve.png", dpi=150, bbox_inches="tight")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    (MODEL_PATH.parent / "threshold.json").write_text(json.dumps(
        {"threshold": best, "eur_to_ngn": EUR_TO_NGN,
         "false_alarm_cost_ngn": FALSE_ALARM_COST_NGN}, indent=2))


if __name__ == "__main__":
    main()