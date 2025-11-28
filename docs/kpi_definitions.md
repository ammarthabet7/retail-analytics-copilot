# KPI Definitions

## Average Order Value (AOV)

AOV is calculated as:
SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT OrderID)
Use the Order Details table for price, quantity, and discount information.

## Gross Margin

Gross Margin is calculated as:
SUM((UnitPrice - CostOfGoods) * Quantity * (1 - Discount))
Since Northwind does not contain product cost, approximate CostOfGoods as 70% of UnitPrice.
