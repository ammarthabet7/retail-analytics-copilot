import dspy

# SQL examples
sql_examples = [
    dspy.Example(
        question="How many orders were placed in 1996?",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="What are the top 5 products by revenue?",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Show total revenue by category.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="List all suppliers from USA.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Count customers per country.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Average order value in 1996.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Top 3 customers by total spending.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="How many products in each category?",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Total orders in July 1996.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Count of employees.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Products with price above 50.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Orders shipped in August 1996.",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Revenue per month in 1996.",
        query_type="sql",
    ).with_inputs("question"),
]

# RAG examples
rag_examples = [
    dspy.Example(
        question="What's the return policy for unopened items?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="How long does shipping take?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="What are the payment terms?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="Do you offer international shipping?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="What's the refund process?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="Return window for perishables?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="How is gross margin defined?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="What are the product categories available?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="What is AOV calculation formula?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="Policy for opened beverages.",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="Catalog of available products.",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="Return policy for dairy products.",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="What campaigns are documented in the marketing calendar?",
        query_type="rag",
    ).with_inputs("question"),
]

# Hybrid examples – focus on campaign + KPI/metrics
hybrid_examples = [
    dspy.Example(
        question="Total Beverages revenue during Summer Beverages 1996.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Revenue for the Summer Beverages 1996 campaign.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Sales during Winter Classics 1996 campaign period.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Top category in Summer Beverages 1996 period.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Calculate AOV for Winter Classics 1996 using the KPI definition.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Confections revenue during Winter Classics 1996 using the gross margin definition.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Best Dairy products in Summer 1996 considering the return policy and campaign dates.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Beverages sales in Summer 1996 combining policy details and campaign dates.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="During Summer Beverages 1996, what was total quantity sold?",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Using the KPI definition, calculate margin for Winter Classics 1996.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Revenue from Produce during the Summer Beverages 1996 campaign.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Best customer in Winter Classics 1996 according to the gross margin formula.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Total orders during Summer Beverages 1996 campaign dates using KPI definitions.",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Which category sold most in Winter Classics 1996 as defined in the docs and calendar?",
        query_type="hybrid",
    ).with_inputs("question"),
    # extra hybrids that emphasize KPI + campaign
    dspy.Example(
        question="Using the AOV formula from the KPI definitions document, what was the average order value during the Summer Beverages 1996 campaign?",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="According to the KPI definitions, which customer had the highest gross margin during Winter Classics 1996?",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Based on the marketing calendar, which product category sold the most units during the Summer Beverages 1996 promotion?",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Using the gross margin definition from the KPI docs and the Winter Classics 1996 dates, who is the top-margin customer?",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Per the KPI document's AOV formula and the Summer Beverages 1996 period in the marketing calendar, what is the campaign AOV?",
        query_type="hybrid",
    ).with_inputs("question"),
]

training_examples = sql_examples + rag_examples + hybrid_examples

# Test set (unchanged)
test_examples = [
    # RAG tests
    dspy.Example(
        question="What's the return window for unopened Beverages?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="How is Average Order Value calculated?",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="Product catalog categories list",
        query_type="rag",
    ).with_inputs("question"),
    dspy.Example(
        question="Seafood return policy details",
        query_type="rag",
    ).with_inputs("question"),

    # SQL tests
    dspy.Example(
        question="Top 3 products by revenue all-time",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="How many customers total?",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="Count orders in 1996",
        query_type="sql",
    ).with_inputs("question"),
    dspy.Example(
        question="List all employees",
        query_type="sql",
    ).with_inputs("question"),

    # Hybrid tests
    dspy.Example(
        question="Total Beverages revenue during Summer Beverages 1996",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Best category by quantity in Summer Beverages 1996 campaign",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="AOV during Winter Classics 1996 using KPI definition",
        query_type="hybrid",
    ).with_inputs("question"),
    dspy.Example(
        question="Top customer margin in Winter Classics 1996 period",
        query_type="hybrid",
    ).with_inputs("question"),
]
