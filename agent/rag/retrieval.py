import os
from pathlib import Path
from rank_bm25 import BM25Okapi

class MarkdownCorpus:
    def __init__(self, docs_dir):
        self.docs_dir = docs_dir
        self.chunks = []
        self.chunk_sources = []
        self._load_and_chunk()

    def _load_and_chunk(self):
        # Each .md file, split by paragraph. Each chunk gets an ID: filename::chunkN
        for p in Path(self.docs_dir).glob('*.md'):
            with open(p, encoding='utf-8') as f:
                text = f.read().replace('\r\n', '\n')
            paragraphs = [para.strip() for para in text.split('\n\n') if para.strip()]
            for idx, para in enumerate(paragraphs):
                self.chunks.append(para)
                self.chunk_sources.append(f"{p.stem}::chunk{idx}")

    def get_chunks(self):
        return list(zip(self.chunk_sources, self.chunks))

class BM25Retriever:
    def __init__(self, markdown_corpus):
        self.corpus = markdown_corpus
        self.chunk_texts = [chunk for _, chunk in self.corpus.get_chunks()]
        self.tokenized = [c.split() for c in self.chunk_texts]
        self.bm25 = BM25Okapi(self.tokenized)

    def query(self, query, top_k=2):
        tokenized = query.split()
        scores = self.bm25.get_scores(tokenized)
        
        # Boost product_policy for return/policy questions
        for i, (src, txt) in enumerate(self.corpus.get_chunks()):
            filename = src.split('::')[0]
            if 'return' in query.lower() or 'policy' in query.lower():
                if 'policy' in filename:
                    scores[i] += 5.0  # Strong boost
        
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in ranked[:top_k]:
            src, txt = self.corpus.get_chunks()[idx]
            results.append({'chunk_id': src, 'text': txt, 'score': float(score)})
        return results

