from agent.rag.retrieval import MarkdownCorpus, BM25Retriever


class Planner:
    def __init__(self, docs_dir="docs"):
        self.corpus = MarkdownCorpus(docs_dir)
        self.retriever = BM25Retriever(self.corpus)
    
    def extract_constraints(self, question, top_k=3):
        """
        Extract constraints from docs (dates, KPIs, categories, policies)
        Returns dict with retrieved chunks and extracted info
        """
        chunks = self.retriever.query(question, top_k=top_k)
        
        constraints = {
            'question': question,
            'doc_chunks': chunks,
            'chunk_ids': [c['chunk_id'] for c in chunks],
            'context_text': '\n\n'.join([f"{c['chunk_id']}: {c['text']}" for c in chunks])
        }
        
        return constraints
