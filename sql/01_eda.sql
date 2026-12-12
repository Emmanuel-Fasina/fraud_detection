-- Question 1: How many payments are fraud?
-- Insight: Out of the 284 thousand plus transactions in the dataset, 492 were classified as fraud, therefore leading
-- to fraud comprising 0.17% of the transaction.
SELECT
    COUNT(*) AS total_payments,
    SUM(Class) AS fraud_count,
    ROUND(100.0 * SUM(Class) / COUNT(*), 3) AS fraud_percent
FROM 'data/creditcard.csv';

-- Question 2: Which hour of the day has the most fraud?
-- Insight: Hour 2 (counted from the start of the data, not a real clock time) 
-- has most fraud cases: 57 and the largest percentage of fraud occurrence in a hourly rate with 1.71%
SELECT
    CAST(FLOOR(Time / 3600) AS INT) % 24 AS hour_of_day,
    COUNT(*) AS total_payments,
    SUM(Class) AS fraud_count,
    ROUND(100.0 * SUM(Class) / COUNT(*), 3) AS fraud_percent
FROM 'data/creditcard.csv'
GROUP BY 1
ORDER BY 1;

-- Question 3: Does fraud depend on how big the payment is?
-- Insight: The 500 to 999 band has the highest fraud rate: 0.41%. 
-- Under 10 has a lower fraud rate (0.26%) but still has a large number of fraud cases (249).
    CASE
        WHEN Amount < 10 THEN '1. under 10'
        WHEN Amount < 100 THEN '2. 10 to 99'
        WHEN Amount < 500 THEN '3. 100 to 499'
        WHEN Amount < 1000 THEN '4. 500 to 999'
        ELSE '5. 1000 and above'
    END AS amount_band,
    COUNT(*) AS total_payments,
    SUM(Class) AS fraud_count,
    ROUND(100.0 * SUM(Class) / COUNT(*), 3) AS fraud_percent
FROM 'data/creditcard.csv'
GROUP BY 1
ORDER BY 1;

-- Question 4: Is the average fraud payment bigger than a normal one?
-- Insight: Fraud has a bigger average (122.21 vs 88.29), but has a lower median 
-- indicating few large fraud cases pulling the average up
SELECT
    Class,
    COUNT(*) AS payments,
    ROUND(AVG(Amount), 2) AS average_amount,
    ROUND(MEDIAN(Amount), 2) AS middle_amount,
    ROUND(MAX(Amount), 2) AS biggest_amount
FROM 'data/creditcard.csv'
GROUP BY Class
ORDER BY Class;

-- Question 5: How many rows are copies of other rows?
-- Insight: Total rows: 284807 and unique rows: 283726. Therefore, there are 1081 rows that are copies of other rows.
SELECT
    (SELECT COUNT(*) FROM 'data/creditcard.csv') AS total_rows,
    (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM 'data/creditcard.csv')) AS unique_rows;