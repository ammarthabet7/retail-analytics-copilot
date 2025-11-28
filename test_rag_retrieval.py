from agent.rag.retrieval import MarkdownCorpus, BM25Retriever

corpus = MarkdownCorpus("docs")
print("All chunks in corpus:")
for chunk_id, text in corpus.get_chunks():
    print(f"{chunk_id}: {text[:60]}...")

print("\n" + "="*60)

retriever = BM25Retriever(corpus)
results = retriever.query("return window for unopened Beverages", top_k=5)
print("\nTop 5 results for 'return window for unopened Beverages':")
for r in results:
    print(f"Score {r['score']:.2f}: {r['chunk_id']}")
    print(f"  Text: {r['text'][:100]}")
