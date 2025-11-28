# Add to test_sql_direct.py
from agent.tools.sqlite_tool import SQLiteExecutor

executor = SQLiteExecutor(db_path="data/northwind.sqlite")

# Check category names
sql1 = "SELECT CategoryName FROM Categories;"
print("Categories:", executor.execute(sql1))

# Check if there's Beverages data in June 2014
sql2 = """
SELECT COUNT(*) 
FROM Orders o 
JOIN OrderDetails od ON o.OrderID = od.OrderID 
JOIN Products p ON od.ProductID = p.ProductID 
JOIN Categories c ON p.CategoryID = c.CategoryID 
WHERE c.CategoryName = 'Beverages' 
AND o.OrderDate BETWEEN '2014-06-01' AND '2014-06-30';
"""
print("Beverages orders in June 2014:", executor.execute(sql2))

# Try with ANY category
sql3 = """
SELECT c.CategoryName, COUNT(*) as cnt
FROM Orders o 
JOIN OrderDetails od ON o.OrderID = od.OrderID 
JOIN Products p ON od.ProductID = p.ProductID 
JOIN Categories c ON p.CategoryID = c.CategoryID 
WHERE o.OrderDate BETWEEN '2014-06-01' AND '2014-06-30'
GROUP BY c.CategoryName;
"""
print("All categories in June 2014:", executor.execute(sql3))
