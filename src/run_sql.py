import duckdb
from pathlib import Path

sql_text = Path("sql/01_eda.sql").read_text()
queries = [q.strip() for q in sql_text.split(";") if q.strip()]

for q in queries:
    print("-" * 70)
    print(q.splitlines()[0])
    print(duckdb.sql(q).df().to_string(index=False))