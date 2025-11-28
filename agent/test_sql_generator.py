import dspy
from agent.dspy_signatures import SQLGenerator

lm = dspy.LM(
    model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M",
    api_base="http://127.0.0.1:11434",
    api_key="ollama",
    max_tokens=2000,
    temperature=0.0,
)
dspy.configure(lm=lm)

def test_sql_generator():
    generator = SQLGenerator()
    question = "How many orders were placed in 1997?"
    context = "Table: Orders. Field: OrderDate."
    sql = generator(question, context)
    print("Generated SQL:", sql)
    assert "SELECT" in sql.upper(), "Should generate a SELECT query"

if __name__ == "__main__":
    test_sql_generator()
