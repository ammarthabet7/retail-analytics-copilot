import dspy

# Training examples: question + schema + error_feedback + correct SQL
training_examples = [
    # Basic aggregations
    dspy.Example(
        question="How many orders were placed in 1996?",
        schema="Orders: OrderID, CustomerID, EmployeeID, OrderDate, ShippedDate",
        error_feedback="",
        sql="SELECT COUNT(DISTINCT OrderID) FROM Orders WHERE strftime('%Y', OrderDate) = '1996';"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    dspy.Example(
        question="How many customers are in Germany?",
        schema="Customers: CustomerID, CustomerName, Country",
        error_feedback="",
        sql="SELECT COUNT(DISTINCT CustomerID) FROM Customers WHERE Country = 'Germany';"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    # JOINs and revenue
    dspy.Example(
        question="Top 3 products by total revenue all-time",
        schema="Products: ProductID, ProductName, Price\nOrderDetails: OrderDetailID, OrderID, ProductID, Quantity",
        error_feedback="",
        sql="SELECT p.ProductName, SUM(od.Quantity * p.Price) AS revenue FROM Products p JOIN OrderDetails od ON p.ProductID = od.ProductID GROUP BY p.ProductName ORDER BY revenue DESC LIMIT 3;"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    # Date ranges with BETWEEN
    dspy.Example(
        question="Total revenue from Beverages during Summer Beverages 1996 (1996-07-01 to 1996-07-31)?",
        schema="Orders: OrderID, OrderDate\nOrderDetails: OrderDetailID, OrderID, ProductID, Quantity\nProducts: ProductID, ProductName, CategoryID, Price\nCategories: CategoryID, CategoryName",
        error_feedback="",
        sql="SELECT ROUND(SUM(od.Quantity * p.Price), 2) FROM Orders o JOIN OrderDetails od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = 'Beverages' AND o.OrderDate BETWEEN '1996-07-01' AND '1996-07-31';"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    dspy.Example(
        question="Which category had highest quantity during Winter Classics 1996 (1996-12-01 to 1996-12-31)?",
        schema="Categories: CategoryID, CategoryName\nProducts: ProductID, CategoryID\nOrderDetails: OrderID, ProductID, Quantity\nOrders: OrderID, OrderDate",
        error_feedback="",
        sql="SELECT c.CategoryName, SUM(od.Quantity) AS total_quantity FROM Orders o JOIN OrderDetails od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE o.OrderDate BETWEEN '1996-12-01' AND '1996-12-31' GROUP BY c.CategoryName ORDER BY total_quantity DESC LIMIT 1;"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    # AOV calculations
    dspy.Example(
        question="Average Order Value in 1996",
        schema="Orders: OrderID, OrderDate\nOrderDetails: OrderID, ProductID, Quantity\nProducts: ProductID, Price",
        error_feedback="",
        sql="SELECT ROUND(SUM(od.Quantity * p.Price) / COUNT(DISTINCT o.OrderID), 2) FROM Orders o JOIN OrderDetails od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID WHERE strftime('%Y', o.OrderDate) = '1996';"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    # Error recovery examples
    dspy.Example(
        question="Orders in July 1996",
        schema="Orders: OrderID, OrderDate",
        error_feedback="Previous SQL failed: no such function: YEAR. Use strftime('%Y', date) instead.",
        sql="SELECT COUNT(*) FROM Orders WHERE strftime('%Y-%m', OrderDate) = '1996-07';"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    dspy.Example(
        question="Revenue during campaign dates 1996-06-01 to 1996-06-30",
        schema="Orders: OrderID, OrderDate\nOrderDetails: OrderID, Quantity\nProducts: ProductID, Price",
        error_feedback="Previous attempt failed: near BETWEWEN syntax error. Use BETWEEN correctly.",
        sql="SELECT SUM(od.Quantity * p.Price) FROM Orders o JOIN OrderDetails od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID WHERE o.OrderDate BETWEEN '1996-06-01' AND '1996-06-30';"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    # More JOINs
    dspy.Example(
        question="Total revenue by category in 1996",
        schema="Categories: CategoryID, CategoryName\nProducts: ProductID, CategoryID, Price\nOrderDetails: OrderID, ProductID, Quantity\nOrders: OrderID, OrderDate",
        error_feedback="",
        sql="SELECT c.CategoryName, ROUND(SUM(od.Quantity * p.Price), 2) AS revenue FROM Orders o JOIN OrderDetails od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE strftime('%Y', o.OrderDate) = '1996' GROUP BY c.CategoryName ORDER BY revenue DESC;"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    dspy.Example(
        question="Top customer by total spending in 1996",
        schema="Customers: CustomerID, CustomerName\nOrders: OrderID, CustomerID, OrderDate\nOrderDetails: OrderID, ProductID, Quantity\nProducts: ProductID, Price",
        error_feedback="",
        sql="SELECT c.CustomerName, SUM(od.Quantity * p.Price) AS total_spending FROM Customers c JOIN Orders o ON c.CustomerID = o.CustomerID JOIN OrderDetails od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID WHERE strftime('%Y', o.OrderDate) = '1996' GROUP BY c.CustomerName ORDER BY total_spending DESC LIMIT 1;"
    ).with_inputs('question', 'schema', 'error_feedback'),
        # AOV during Winter Classics 1997 (pattern only, dates taken from docs)
    dspy.Example(
        question="Using the AOV definition from the KPI docs, what was the Average Order Value during 'Winter Classics 1997'?",
        schema="""
Tables:
- orders(OrderID, CustomerID, EmployeeID, OrderDate, RequiredDate, ShippedDate, ShipVia, Freight, ShipName, ShipAddress, ShipCity, ShipRegion, ShipPostalCode, ShipCountry)
- order_items(OrderID, ProductID, UnitPrice, Quantity, Discount)
""",
        error_feedback="",
        sql=(
            "SELECT ROUND(SUM(oi.UnitPrice * oi.Quantity * (1 - COALESCE(oi.Discount, 0))) "
            "/ COUNT(DISTINCT o.OrderID), 2) AS AverageOrderValue "
            "FROM orders o "
            "JOIN order_items oi ON o.OrderID = oi.OrderID "
            "WHERE o.OrderDate BETWEEN '1997-12-01' AND '1997-12-31';"
        ),
    ).with_inputs("question", "schema", "error_feedback"),

    # Gross margin top customer in 1997 (pattern only, year filter on 1997)
    dspy.Example(
        question=(
            "Per the KPI definition of gross margin, who was the top customer by gross margin in 1997? "
            "Assume CostOfGoods is approximated by 70% of UnitPrice if not available."
        ),
        schema="""
Tables:
- orders(OrderID, CustomerID, EmployeeID, OrderDate, RequiredDate, ShippedDate, ShipVia, Freight, ShipName, ShipAddress, ShipCity, ShipRegion, ShipPostalCode, ShipCountry)
- order_items(OrderID, ProductID, UnitPrice, Quantity, Discount)
- products(ProductID, ProductName, SupplierID, CategoryID, UnitPrice, UnitsInStock, UnitsOnOrder, ReorderLevel, Discontinued)
- customers(CustomerID, CompanyName, ContactName, Country)
""",
        error_feedback="",
        sql=(
            "SELECT c.CompanyName AS customer, "
            "SUM((oi.UnitPrice - 0.7 * oi.UnitPrice) * oi.Quantity * (1 - COALESCE(oi.Discount, 0))) AS margin "
            "FROM orders o "
            "JOIN order_items oi ON o.OrderID = oi.OrderID "
            "JOIN products p ON oi.ProductID = p.ProductID "
            "JOIN customers c ON o.CustomerID = c.CustomerID "
            "WHERE strftime('%Y', o.OrderDate) = '1997' "
            "GROUP BY c.CompanyName "
            "ORDER BY margin DESC "
            "LIMIT 1;"
        ),
    ).with_inputs("question", "schema", "error_feedback"),

]

# Test examples
test_examples = [
    dspy.Example(
        question="How many orders in 1996?",
        schema="Orders: OrderID, OrderDate",
        error_feedback="",
        sql="SELECT COUNT(OrderID) FROM Orders WHERE strftime('%Y', OrderDate) = '1996';"  # Accept DISTINCT or not
    ).with_inputs('question', 'schema', 'error_feedback'),

    dspy.Example(
        question="Revenue from Beverages during 1996-07-01 to 1996-07-31",
        schema="Orders: OrderID, OrderDate\nOrderDetails: OrderID, ProductID, Quantity\nProducts: ProductID, CategoryID, Price\nCategories: CategoryID, CategoryName",
        error_feedback="",
        sql="SELECT SUM(od.Quantity * p.Price) FROM Orders o JOIN OrderDetails od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = 'Beverages' AND o.OrderDate BETWEEN '1996-07-01' AND '1996-07-31';"
    ).with_inputs('question', 'schema', 'error_feedback'),
    
    dspy.Example(
        question="Top 5 products by revenue",
        schema="Products: ProductID, ProductName, Price\nOrderDetails: OrderID, ProductID, Quantity",
        error_feedback="",
        sql="SELECT p.ProductName, SUM(od.Quantity * p.Price) AS revenue FROM Products p JOIN OrderDetails od ON p.ProductID = od.ProductID GROUP BY p.ProductName ORDER BY revenue DESC LIMIT 5;"
    ).with_inputs('question', 'schema', 'error_feedback'),
]

