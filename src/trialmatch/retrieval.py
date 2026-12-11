"""Hybrid retrieval: BM25 (lexical) + dense embeddings, fused with Reciprocal Rank Fusion.

Built to scale past a toy registry: BM25 weights are precomputed into a sparse doc x term matrix (a query
is a column sum), the dense side is a precomputed, L2-normalised doc matrix (a query is one mat-vec), and
the whole index is persisted to a cache directory keyed by a fingerprint of the corpus, so a 700-trial
index loads in milliseconds instead of being refit on every start.

Dense vectors come from sentence-transformers when installed (`pip install .[embeddings]` and
TRIALMATCH_DENSE=minilm), otherwise from TF-IDF + truncated SVD (LSA). The LSA transform is
re-implemented from stored arrays (vocabulary, idf, SVD components), so the cache is plain `.npz`
with no pickle.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import sparse

from .models import Trial

log = logging.getLogger(__name__)
INDEX_VERSION = "2"
Method = Literal["bm25", "dense", "hybrid"]

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and or the of in for with to on at by is are be as from vs after than".split())

# Small clinical synonym map: patient language -> trial language.
SYNONYMS = {
    "t2d": "type 2 diabetes", "t2dm": "type 2 diabetes", "diabetic": "diabetes",
    "ckd": "chronic kidney disease", "hfref": "heart failure reduced ejection fraction",
    "hfpef": "heart failure preserved ejection fraction", "chf": "heart failure",
    "mdd": "major depressive disorder", "ra": "rheumatoid arthritis", "mci": "mild cognitive impairment",
    "mcrpc": "metastatic castration resistant prostate cancer", "hr+": "hormone receptor positive",
    "nsclc": "non small cell lung cancer", "copd": "chronic obstructive pulmonary disease copd",
    "afib": "atrial fibrillation",
}
_SYN_RE = re.compile("|".join(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])" for k in SYNONYMS))


def tokenize(text: str) -> list[str]:
    text = _SYN_RE.sub(lambda m: SYNONYMS[m.group(0)], text.lower())
    return [t for t in _TOKEN.findall(text) if t not in _STOP]


def cache_dir() -> Path:
    return Path(os.getenv("TRIALMATCH_CACHE", Path.home() / ".cache" / "trialmatch"))


class BM25:
    """Okapi BM25 with the per-(doc, term) weights precomputed into a CSR matrix."""

    def __init__(self, docs: list[list[str]] | None = None, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        if docs is None:
            return
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                rows.append(i)
                cols.append(vocab.setdefault(t, len(vocab)))
                vals.append(c)
        n = len(docs)
        tf = sparse.csr_matrix((np.array(vals, float), (rows, cols)), shape=(n, len(vocab)))
        dl = np.array([len(d) for d in docs], float)
        avgdl = dl.mean() if n else 1.0
        df = np.bincount(tf.indices, minlength=len(vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * dl / max(avgdl, 1e-9))
        tf = tf.tocoo()
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.matrix = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).tocsc()
        self.vocab = vocab

    @property
    def n_docs(self) -> int:
        return self.matrix.shape[0]

    def scores(self, query: list[str]) -> np.ndarray:
        idx = [self.vocab[q] for q in query if q in self.vocab]  # repeated query terms count again, as in Okapi
        if not idx:
            return np.zeros(self.n_docs)
        return np.asarray(self.matrix[:, idx].sum(axis=1)).ravel()

    def state(self) -> dict:
        m = self.matrix.tocsr()
        terms = sorted(self.vocab, key=self.vocab.get)
        return {"bm25_data": m.data, "bm25_indices": m.indices, "bm25_indptr": m.indptr,
                "bm25_shape": np.array(m.shape), "bm25_vocab": np.array(terms, dtype=str)}

    @classmethod
    def from_state(cls, z) -> BM25:
        self = cls()
        shape = tuple(int(x) for x in z["bm25_shape"])
        self.matrix = sparse.csr_matrix((z["bm25_data"], z["bm25_indices"], z["bm25_indptr"]), shape=shape).tocsc()
        self.vocab = {t: i for i, t in enumerate(z["bm25_vocab"].tolist())}
        return self


def _ngrams(tokens: list[str]) -> list[str]:
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)]


class DenseEncoder:
    """MiniLM sentence embeddings when available and requested, else LSA (TF-IDF uni+bigrams -> SVD)."""

    def __init__(self, corpus: list[str] | None = None, backend: str | None = None, n_components: int = 128):
        want = (backend or os.getenv("TRIALMATCH_DENSE", "auto")).lower()
        self.backend = "lsa"
        if want in ("auto", "minilm"):
            try:
                from sentence_transformers import SentenceTransformer  # optional

                self._st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                self.backend = "minilm"
            except Exception:
                if want == "minilm":
                    log.warning("sentence-transformers unavailable; falling back to LSA")
        if self.backend == "lsa" and corpus is not None:
            self._fit_lsa(corpus, n_components)

    def _fit_lsa(self, corpus: list[str], n_components: int) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        big = len(corpus) > 200
        tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                                min_df=2 if big else 1, max_features=60000 if big else None, sublinear_tf=big)
        x = tfidf.fit_transform(corpus)
        k = max(2, min(n_components, x.shape[0] - 1, x.shape[1] - 1))
        svd = TruncatedSVD(n_components=k, random_state=7).fit(x)
        self.vocab = dict(tfidf.vocabulary_)
        self.idf = tfidf.idf_.astype(np.float32)
        self.components = svd.components_.astype(np.float32)
        self.sublinear = big

    def _tfidf(self, texts: list[str]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for i, text in enumerate(texts):
            counts = Counter(g for g in _ngrams(tokenize(text)) if g in self.vocab)
            for g, c in counts.items():
                rows.append(i)
                cols.append(self.vocab[g])
                vals.append(1 + math.log(c) if self.sublinear else c)
        x = sparse.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(texts), len(self.vocab)))
        x = x.multiply(self.idf).tocsr()
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel()) + 1e-12
        return sparse.diags(1 / norms) @ x

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "minilm":
            v = np.asarray(self._st.encode(texts), dtype=np.float32)
        else:
            v = np.asarray(self._tfidf(texts) @ self.components.T, dtype=np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def state(self) -> dict:
        if self.backend != "lsa":
            return {"dense_backend": np.array(self.backend)}
        terms = sorted(self.vocab, key=self.vocab.get)
        return {"dense_backend": np.array("lsa"), "lsa_vocab": np.array(terms, dtype=str), "lsa_idf": self.idf,
                "lsa_components": self.components, "lsa_sublinear": np.array(self.sublinear)}

    @classmethod
    def from_state(cls, z) -> DenseEncoder:
        backend = str(z["dense_backend"])
        if backend == "minilm":
            return cls(backend="minilm")
        self = cls.__new__(cls)
        self.backend = "lsa"
        self.vocab = {t: i for i, t in enumerate(z["lsa_vocab"].tolist())}
        self.idf, self.components = z["lsa_idf"], z["lsa_components"]
        self.sublinear = bool(z["lsa_sublinear"])
        return self


@dataclass
class Hit:
    trial: Trial
    score: float
    bm25_rank: int
    dense_rank: int


def corpus_fingerprint(trials: list[Trial], backend: str) -> str:
    h = hashlib.sha1(f"v{INDEX_VERSION}|{backend}".encode())
    for t in trials:
        h.update(t.id.encode())
        h.update(t.document().encode())
    return h.hexdigest()[:16]


class HybridRetriever:
    def __init__(self, trials: list[Trial], rrf_k: int = 60, cache: str | Path | bool | None = None,
                 dense_backend: str | None = None, n_components: int = 128):
        """`cache`: a directory to persist/load the index, True for the default cache dir, None/False for in-memory."""
        self.trials, self.rrf_k = trials, rrf_k
        self.loaded_from_cache = False
        backend = (dense_backend or os.getenv("TRIALMATCH_DENSE", "auto")).lower()
        self.fingerprint = corpus_fingerprint(trials, backend)
        if not trials:  # an empty corpus is valid input: every search returns nothing
            self.bm25, self.encoder, self.matrix, self.index_path = None, DenseEncoder(backend="lsa"), np.zeros((0, 1)), None
            return
        directory = cache_dir() if cache is True else Path(cache) if cache else None
        self.index_path = directory / f"index-{self.fingerprint}.npz" if directory else None
        if self.index_path and self.index_path.exists():
            try:
                with np.load(self.index_path, allow_pickle=False) as z:
                    self.bm25 = BM25.from_state(z)
                    self.encoder = DenseEncoder.from_state(z)
                    self.matrix = z["dense_matrix"]
                if self.bm25.n_docs == len(trials) == len(self.matrix):
                    self.loaded_from_cache = True
                    return
            except Exception as exc:  # corrupt / foreign cache -> rebuild
                log.warning("ignoring unreadable index cache %s: %s", self.index_path, exc)
        texts = [t.document() for t in trials]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.encoder = DenseEncoder(texts, backend=backend, n_components=n_components)
        self.matrix = self.encoder.encode(texts)
        if self.index_path:
            self.save(self.index_path)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, dense_matrix=self.matrix, **self.bm25.state(), **self.encoder.state())
        tmp.replace(path)
        return path

    def scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        lexical = self.bm25.scores(tokenize(query))
        dense = self.matrix @ self.encoder.encode([query])[0]
        return lexical, dense

    def search(self, query: str, k: int = 5, method: Method = "hybrid") -> list[Hit]:
        if not self.trials or k <= 0:
            return []
        lexical, dense = self.scores(query)
        lex_rank, den_rank = _ranks(lexical), _ranks(dense)
        if method == "bm25":
            final = lexical
        elif method == "dense":
            final = dense
        else:
            final = 1 / (self.rrf_k + lex_rank) + 1 / (self.rrf_k + den_rank)
        order = np.argsort(-final, kind="stable")[:k]
        return [Hit(self.trials[i], float(final[i]), int(lex_rank[i]), int(den_rank[i])) for i in order]


def _ranks(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores), dtype=int)
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return ranks
