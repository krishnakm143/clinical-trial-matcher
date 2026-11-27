"""Hybrid retrieval: BM25 (lexical) + dense embeddings, fused with Reciprocal Rank Fusion.

Dense vectors come from sentence-transformers when installed (`pip install .[embeddings]`),
otherwise from a TF-IDF + truncated-SVD (LSA) model so the pipeline stays dependency-light.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .models import Trial

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and or the of in for with to on at by is are be as from vs after than".split())

# Small clinical synonym map: patient language -> trial language.
SYNONYMS = {
    "t2d": "type 2 diabetes", "t2dm": "type 2 diabetes", "diabetic": "diabetes",
    "ckd": "chronic kidney disease", "hfref": "heart failure reduced ejection fraction",
    "mdd": "major depressive disorder", "ra": "rheumatoid arthritis", "mci": "mild cognitive impairment",
    "mcrpc": "metastatic castration resistant prostate cancer", "hr+": "hormone receptor positive",
}


def tokenize(text: str) -> list[str]:
    text = text.lower()
    for k, v in SYNONYMS.items():
        text = re.sub(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", v, text)
    return [t for t in _TOKEN.findall(text) if t not in _STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            out[i] = sum(
                self.idf.get(q, 0) * tf[q] * (self.k1 + 1) / (tf[q] + norm) for q in query if q in tf
            )
        return out


class DenseEncoder:
    def __init__(self, corpus: list[str]):
        self.backend = "lsa"
        try:
            from sentence_transformers import SentenceTransformer  # optional

            self._st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.backend = "minilm"
        except Exception:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2))
            x = self._tfidf.fit_transform(corpus)
            k = max(2, min(64, x.shape[0] - 1, x.shape[1] - 1))
            self._svd = TruncatedSVD(n_components=k, random_state=7).fit(x)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "minilm":
            v = self._st.encode(texts)
        else:
            v = self._svd.transform(self._tfidf.transform(texts))
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


@dataclass
class Hit:
    trial: Trial
    score: float
    bm25_rank: int
    dense_rank: int


class HybridRetriever:
    def __init__(self, trials: list[Trial], rrf_k: int = 60):
        self.trials, self.rrf_k = trials, rrf_k
        texts = [t.document() for t in trials]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.encoder = DenseEncoder(texts)
        self.matrix = self.encoder.encode(texts)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        lexical = self.bm25.scores(tokenize(query))
        dense = self.matrix @ self.encoder.encode([query])[0]
        lex_rank = _ranks(lexical)
        den_rank = _ranks(dense)
        fused = [1 / (self.rrf_k + lex_rank[i]) + 1 / (self.rrf_k + den_rank[i]) for i in range(len(self.trials))]
        order = np.argsort(fused)[::-1][:k]
        return [Hit(self.trials[i], float(fused[i]), int(lex_rank[i]), int(den_rank[i])) for i in order]


def _ranks(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores), dtype=int)
    ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
    return ranks
