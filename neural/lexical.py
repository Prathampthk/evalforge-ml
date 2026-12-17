"""Corpus-fitted BM25 baseline with fixed k1/b, sparse postings and stable ID ties."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    def __init__(self, texts: list[str], ids: list[str], k1: float = 1.2, b: float = 0.75):
        if len(texts) != len(ids) or len(set(ids)) != len(ids) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 corpus or parameters")
        self.vectorizer = CountVectorizer()
        counts = self.vectorizer.fit_transform(texts).astype(np.float32).tocsc()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        average = float(lengths.mean())
        df = np.diff(counts.indptr)
        self.idf = np.log1p((len(ids) - df + 0.5) / (df + 0.5))
        self.normalizer = k1 * (1 - b + b * lengths / max(average, 1e-12))
        self.counts, self.ids, self.k1 = counts, ids, k1

    def retrieve(self, query: str, k: int) -> list[str]:
        vector = self.vectorizer.transform([query])
        if not vector.nnz:
            return []
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for term in vector.indices:
            column = self.counts.getcol(term)
            scores[column.indices] += (
                self.idf[term] * column.data * (self.k1 + 1) / (column.data + self.normalizer[column.indices])
            )
        return [self.ids[i] for i in np.lexsort((np.asarray(self.ids), -scores))[:k]]
