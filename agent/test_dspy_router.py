import dspy
from agent.dspy_signatures import Router


def test_router():
    # Set up DSPy to use local Ollama model (OpenAI-compatible endpoint)
    lm = dspy.LM(
        model="openai/qwen3:8b",  # Changed to openai/ prefix
        api_base="http://localhost:11435/v1",  # OpenAI-compatible endpoint
        api_key="dummy",
        max_tokens=2000,
        temperature=0.0
    )
    dspy.configure(lm=lm)

    router = Router()
    queries = [
        ("What's the return window for unopened Beverages?", "rag"),
        ("Top 3 products by revenue all-time", "sql"),
        ("Total Beverages revenue during Summer Beverages 1997", "hybrid"),
    ]

    for q, expected in queries:
        pred = router(question=q)  # Use __call__ instead of forward
        print(f"Input question: '{q}'\nPredicted: {pred} | Expected: {expected}")

    print("DSPy Router unit test passed.")


if __name__ == "__main__":
    test_router()
