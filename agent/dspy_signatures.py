import dspy


class RouterSignature(dspy.Signature):
    """
    Classify if query needs sql, rag, or hybrid.

    Rules:
    - sql: Pure database queries about counts, totals, top N, filtering by standard dates/values
      Examples: "How many orders in 1996?", "Top 3 products by revenue"

    - rag: Policy or documentation lookup (return policy, shipping, KPI definitions, catalog info)
      Examples: "Revenue during Summer Beverages 1996", "AOV for Winter Classics campaign"

    - hybrid: Queries mentioning campaign names like "Summer Beverages" or "Winter Classics"
      OR combining database calculations with policy/KPI definitions
      Examples: "What's the return window?", "How is AOV calculated?"
    """
    question: str = dspy.InputField()
    query_type: str = dspy.OutputField(desc="Must be exactly one of: sql, rag, hybrid")


class SQLGeneratorSignature(dspy.Signature):
    """
    Generate ONE valid SQLite query for the question using ONLY the schema below.

    CRITICAL RULES:
    - Use only table and column names that appear in the schema text.
    - Revise the tables and columns names twice before using them.
    - Use SQLite syntax.
    - Do not invent new functions.
    - If error_feedback is not empty, it explains a previous error. You MUST fix that exact
      problem while keeping the rest of the query logically similar.
    - Return only raw SQL. No comments, no markdown, no backticks.
    """
    question: str = dspy.InputField()
    schema: str = dspy.InputField(desc="Database schema (tables + columns).")
    error_feedback: str = dspy.InputField(
        desc="SQLite error message and analysis from a previous attempt, or empty if first try."
    )
    sql: str = dspy.OutputField(desc="Single valid SQLite SELECT query.")


class Router(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(RouterSignature)

    def forward(self, question: str) -> str:
        result = self.classify(question=question)
        return result.query_type


class SQLGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        # Use Predict instead of ChainOfThought to avoid LiteLLM caching bug
        self.generate = dspy.Predict(SQLGeneratorSignature)

    def forward(self, question: str, schema: str, error_feedback: str = "") -> str:
        result = self.generate(
            question=question,
            schema=schema,
            error_feedback=error_feedback,
        )
        return result.sql
