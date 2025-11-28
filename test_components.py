from agent.planner import Planner
from agent.synthesizer import Synthesizer
from agent.tools.sqlite_tool import SQLiteExecutor


def test_planner():
    print("\n=== Testing Planner ===")
    planner = Planner()
    constraints = planner.extract_constraints("What is the return window for Beverages?")
    print(f"Chunks retrieved: {len(constraints['doc_chunks'])}")
    for chunk in constraints['doc_chunks']:
        print(f"  - {chunk['chunk_id']}: {chunk['text'][:60]}...")
    print("Planner test passed!\n")


def test_synthesizer():
    print("\n=== Testing Synthesizer ===")
    synth = Synthesizer()
    
    # Mock SQL result
    sql_result = {
        'success': True,
        'query': 'SELECT COUNT(*) FROM Orders',
        'columns': ['COUNT(*)'],
        'rows': [(830,)],
        'tables': ['Orders']
    }
    
    output = synth.synthesize(
        question="How many orders?",
        query_type="sql",
        sql_result=sql_result,
        format_hint="int"
    )
    
    print(f"Final answer: {output['final_answer']}")
    print(f"Citations: {output['citations']}")
    print(f"Confidence: {output['confidence']}")
    print("Synthesizer test passed!\n")


if __name__ == "__main__":
    test_planner()
    test_synthesizer()
