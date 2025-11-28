import sqlite3

conn = sqlite3.connect("data/northwind.sqlite")
cur = conn.cursor()

cur.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name;")
rows = cur.fetchall()

for name, t in rows:
    print(f"{t}: {name}")

conn.close()
