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