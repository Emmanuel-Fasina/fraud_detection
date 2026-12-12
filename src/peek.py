import duckdb

print(duckdb.sql("DESCRIBE SELECT * FROM 'data/creditcard.csv'").df())
print(duckdb.sql("SELECT * FROM 'data/creditcard.csv' LIMIT 5").df())
