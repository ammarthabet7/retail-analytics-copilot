from agent.tools.sqlite_tool import SQLiteExecutor

def test_basic_sql():
    executor = SQLiteExecutor("data/northwind.sqlite")
    tables = executor.pragma_tables()
    print("Tables:", tables)
    assert "Orders" in tables or "orders" in tables, "Northwind main tables should be present"

    res = executor.execute("SELECT COUNT(*) FROM Orders")
    print("Order count:", res)
    assert res["success"], f"Expected query to run successfully. Error: {res.get('error')}"
    assert res["rows"][0][0] > 0, "Order count should be positive"

if __name__ == "__main__":
    test_basic_sql()
    print("SQLite executor test passed.")
