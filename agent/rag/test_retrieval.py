from agent.rag.retrieval import MarkdownCorpus, BM25Retriever
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

def test_bm25_retriever():
    corpus = MarkdownCorpus("docs")
    retriever = BM25Retriever(corpus)
    # Example query: return window for Beverages
    res = retriever.query("return window for unopened Beverages", top_k=2)
    print("Results:")
    for r in res:
        print(r)
    assert any("Beverages" in r['text'] for r in res), "Should retrieve chunk mentioning Beverages"

if __name__ == "__main__":
    test_bm25_retriever()
    print("BM25 retriever test passed.")
