# Credit Card Fraud Detection

**Question:** Which card payments should a bank block, when missing a fraud costs more than a false alarm?

## Data
Kaggle ULB credit card fraud dataset. Put `creditcard.csv` in the `data/` folder.

## How to run
1. `pip install -r requirements.txt`
2. Open `notebooks/Credit_Card_Fraud_Detection.ipynb`

## Results
## What I found in the data (SQL)
- Fraud is rare: 492 of 284,807 payments (0.17%).
- Fraud is highest at hour 2 of the data (1.7%).
- The 500 to 999 amount band has the highest fraud rate (0.41%).
- Average fraud payment is 122.21 and average normal payment is 88.29 (euros) with a median of 9.25 vs 22.00.
- 1,081 rows were copies and were removed.

The SQL is in `sql/01_eda.sql`. Run it with `python src/run_sql.py`.
## Models

| Model | PR-AUC | Precision | ROC-AUC | Recall | F1 |

| LightGBM (no weight) | 79% | 97% | 90% | 71% | 80% |
| Logistic regression (balanced) | 68% | 96% | 5% | 87% | 10% |
| LightGBM (soft weight) | 16% | 88% | 21% | 76% | 33% |
| LightGBM (small trees weight10) | 6% | 78% | 11% | 56% | 19% |
| LightGBM (full weight) | 4% | 85% | 5% | 73% | 10% |

Accuracy is not used, because only 0.17% of payments are fraud.
All runs are tracked in MLflow. Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` to see them.

![MLflow runs](docs/mlflow_runs.png)

## What the model still misses
The model caught 68 frauds and missed 27. So the caught about 72% of the fraud cases.
The model also flagged 7 normal transactions as false positives, which is very low,hence, when the model says **FRAUD**, It is right about 91% of the time.
Half of the missed frauds happened between hours 9 and 17, with only 27 cases, this is not a strong pattern. Also,
NB: Hour is counted from the first payment in the data, so it may not be real clock time.

NB: Amount in euros
Half of the missed fraud were about 2 euros or less
Not all were small, the biggest amount was about 1100 euros

## How to train and test

python -m src.train      # trains the pipeline, logs it to MLflow, saves models/fraud_pipeline.joblib
python -m pytest         # runs the unit tests

## Current best model

LightGBM in a scikit-learn pipeline (feature building, scaling, model).
Test PR-AUC about 0.80 (precision 0.91, recall 0.72).
Note: I chose this model using the test set, so the score is a little optimistic.

## Choosing the threshold

I chose the cutoff threshold using cross-validation alongside minimizing cost.

- Missed fraud costs the payment amount (converted to naira at a rate of 1475.50 as of 2026-12-17).
- A false alarm costs an assumed 1,500 naira.
- The threshold was chosen on cross-validated training scores, then checked once on the test set.

        plan threshold  missed  false_alarms    cost_ngn
Flag nothing         -      95             0  21,787,690
Default 0.5        0.5      27             7   5,674,399
Chosen 0.05       0.05      21            14   5,631,677

![Cost curve](docs/cost_curve.png)

Limits: the costs are assumptions, and the test set has only about 95 frauds, so the results are noisy.