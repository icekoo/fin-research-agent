"""Hybrid retrieval: BM25 + NumPy dense vectors fused with RRF.

The retriever is deliberately dependency-light: BM25 comes from ``rank_bm25``
and dense similarity is a single NumPy dot product over L2-normalised vectors,
so no FAISS/torch install is required.  FAISS or a cross-encoder reranker can be
added later behind :meth:`HybridRetriever._rank_dense` / an extra stage without
touching callers.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.embedding_client import EmbeddingClient, normalize_matrix
from src.retrieval.tokenization import load_jsonl, metadata_matches, tokenize

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_DIR = REPO_ROOT / "data" / "index"


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], k: int = 60,
             weights: Optional[Sequence[float]] = None) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion over several ranked id lists.

    ``score(d) = sum_i w_i / (k + rank_i(d))`` with 1-based ranks.  Ids absent
    from a list contribute nothing, which is what makes RRF robust to channels
    with very different score scales.
    """
    weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")
    scores: Dict[str, float] = {}
    for weight, ids in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def render_parent_table(parent: Mapping[str, Any]) -> str:
    """Flatten a logical parent table into text for the reader/LLM."""
    table = parent.get("table") or {}
    lines = [f"表名：{table.get('table_title') or '未识别表名'}"]
    if table.get("unit"):
        lines.append(f"单位：{table['unit']}")
    pages = table.get("source_pages") or parent.get("source_pages")
    if pages:
        lines.append(f"数据来源页：{pages}")
    for row in table.get("rows") or []:
        cells = [str(c).replace("\n", " ").strip() for c in (row.get("cells") or [])]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


class HybridRetriever:
    """Load a persisted index and answer ``search`` calls."""

    def __init__(self, index_dir: Optional[Path] = None, mode: str = "auto",
                 embedding_client: Optional[EmbeddingClient] = None,
                 rrf_k: int = 60, weights: Optional[Mapping[str, float]] = None,
                 parents: Optional[Mapping[str, Dict[str, Any]]] = None):
        self.index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
        if not (self.index_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"index not found at {self.index_dir}; run "
                f"`python -m src.ingestion.indexer --mode bm25` first")
        self.meta = json.loads((self.index_dir / "meta.json").read_text(encoding="utf-8"))
        self.chunks: List[Dict[str, Any]] = load_jsonl(self.index_dir / "chunks.jsonl")
        with open(self.index_dir / "bm25_tokens.pkl", "rb") as handle:
            self._tokens: List[List[str]] = pickle.load(handle)
        if len(self._tokens) != len(self.chunks):
            raise ValueError("index is inconsistent: token count != chunk count")
        self.bm25 = BM25Okapi(self._tokens)
        self.rrf_k = rrf_k
        self.weights = dict(weights or {"bm25": 1.0, "dense": 1.0})
        self._id_to_index = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}

        # Dense side (optional).
        self.dense_ids: List[str] = []
        self.dense_matrix: Optional[np.ndarray] = None
        dense_path = self.index_dir / "dense_embeddings.npy"
        ids_path = self.index_dir / "dense_ids.json"
        if dense_path.exists() and ids_path.exists():
            matrix = np.load(dense_path)
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if matrix.shape[0] == len(ids):
                self.dense_matrix = normalize_matrix(matrix)
                self.dense_ids = ids
        self.embedding_client = embedding_client if embedding_client is not None else EmbeddingClient.from_env()

        requested = mode
        if mode == "auto":
            mode = "hybrid" if self.dense_available else "bm25"
        elif mode == "hybrid" and not self.dense_available:
            mode = "bm25"
        elif mode == "dense" and not self.dense_available:
            raise RuntimeError("dense mode requested but no dense index / embedding client is available")
        self.mode = mode
        self.requested_mode = requested
        self.last_channels = {"bm25": 0, "dense": 0}

        # Parent tables live next to the index when produced by the chunk pipeline.
        if parents is not None:
            self.parents: Dict[str, Dict[str, Any]] = dict(parents)
        else:
            parent_path = self.index_dir / "parents.jsonl"
            if parent_path.exists():
                self.parents = {row["parent_id"]: row for row in load_jsonl(parent_path)}
            else:
                self.parents = {}

    @property
    def dense_available(self) -> bool:
        return self.dense_matrix is not None and bool(self.dense_ids)

    def describe(self) -> Dict[str, Any]:
        return {
            "index_dir": str(self.index_dir),
            "chunk_count": len(self.chunks),
            "mode": self.mode,
            "requested_mode": self.requested_mode,
            "dense_count": len(self.dense_ids),
            "dense_available": self.dense_available,
            "index_mode": self.meta.get("mode"),
            "embedding_model": self.meta.get("embedding_model"),
            "rrf_k": self.rrf_k,
        }

    # ------------------------------------------------------------------ filters
    @staticmethod
    def _mask_for(chunks: Sequence[Dict[str, Any]], filters: Optional[Mapping[str, Any]]) -> Optional[np.ndarray]:
        if not filters:
            return None
        mask = np.array([metadata_matches(c, dict(filters)) for c in chunks], dtype=bool)
        return mask

    # ------------------------------------------------------------------ channels
    def search_bm25(self, query: str, top_n: int = 50,
                    filters: Optional[Mapping[str, Any]] = None) -> List[Tuple[str, float]]:
        tokens = tokenize(query)
        if not tokens or not self.chunks:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)
        mask = self._mask_for(self.chunks, filters)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        top_n = min(top_n, positive.size)
        if positive.size > top_n:
            part = np.argpartition(-scores[positive], top_n - 1)[:top_n]
            positive = positive[part]
        ordered = positive[np.argsort(-scores[positive])]
        return [(self.chunks[i]["chunk_id"], float(scores[i])) for i in ordered]

    def search_dense(self, query: str, top_n: int = 50,
                     filters: Optional[Mapping[str, Any]] = None) -> List[Tuple[str, float]]:
        if not self.dense_available:
            return []
        if self.embedding_client is None or not getattr(self.embedding_client, "available", False):
            raise RuntimeError("dense index exists but the embedding client is not configured")
        query_vec = self.embedding_client.embed([query])
        if query_vec.size == 0:
            return []
        scores = self.dense_matrix @ query_vec[0]
        mask = self._mask_for(self.chunks, filters)
        if mask is not None:
            allowed_ids = np.array([
                mask[self._id_to_index[cid]] if cid in self._id_to_index else False
                for cid in self.dense_ids
            ], dtype=bool)
            scores = np.where(allowed_ids, scores, -np.inf)
        valid = np.flatnonzero(np.isfinite(scores))
        if valid.size == 0:
            return []
        top_n = min(top_n, valid.size)
        if valid.size > top_n:
            part = np.argpartition(-scores[valid], top_n - 1)[:top_n]
            valid = valid[part]
        ordered = valid[np.argsort(-scores[valid])]
        return [(self.dense_ids[i], float(scores[i])) for i in ordered]

    # ------------------------------------------------------------------ fusion
    def search(self, query: str, top_k: int = 5,
               filters: Optional[Mapping[str, Any]] = None,
               expand_parents: bool = True,
               diversify_by_doc: bool = True) -> List[Dict[str, Any]]:
        """Retrieve ``top_k`` chunks.

        ``diversify_by_doc`` round-robins the fused ranking across documents.
        A 270-page annual report easily outranks the other side of a
        "A 与 B 对比" question and fills every slot, which starves the writer of
        the second company's evidence. Round-robin only changes *selection
        order*: a single-document query is unaffected because there is nothing
        to interleave.
        """
        pool = max(top_k * 6, 30)
        bm25_hits = self.search_bm25(query, top_n=pool, filters=filters) if self.mode in {"bm25", "hybrid"} else []
        dense_hits = self.search_dense(query, top_n=pool, filters=filters) if self.mode in {"dense", "hybrid"} else []

        channel_scores: Dict[str, Dict[str, float]] = {
            "bm25": {cid: score for cid, score in bm25_hits},
            "dense": {cid: score for cid, score in dense_hits},
        }
        ranked_lists: List[List[str]] = []
        weights: List[float] = []
        if bm25_hits:
            ranked_lists.append([cid for cid, _ in bm25_hits])
            weights.append(self.weights.get("bm25", 1.0))
        if dense_hits:
            ranked_lists.append([cid for cid, _ in dense_hits])
            weights.append(self.weights.get("dense", 1.0))
        if not ranked_lists:
            self.last_channels = {"bm25": 0, "dense": 0}
            return []
        fused = rrf_fuse(ranked_lists, k=self.rrf_k, weights=weights)
        self.last_channels = {"bm25": len(bm25_hits), "dense": len(dense_hits)}

        seen_parents: Dict[str, str] = {}

        def build(chunk_id: str, score: float) -> Optional[Dict[str, Any]]:
            idx = self._id_to_index.get(chunk_id)
            if idx is None:
                return None
            chunk = self.chunks[idx]
            parent_id = chunk.get("parent_id")
            parent = self.parents.get(parent_id) if (expand_parents and parent_id) else None
            if parent_id and parent is not None:
                # Table fragments from the same logical table collapse to one
                # hit; RRF is already sorted, so the first one is the best.
                if parent_id in seen_parents:
                    return None
                seen_parents[parent_id] = chunk_id
            return {
                "chunk_id": chunk_id,
                "score": float(score),
                "bm25_score": channel_scores["bm25"].get(chunk_id),
                "dense_score": channel_scores["dense"].get(chunk_id),
                "chunk_type": chunk.get("chunk_type"),
                "doc_id": chunk.get("doc_id"),
                "text": chunk.get("text"),
                "search_text": chunk.get("search_text"),
                "source_pages": chunk.get("source_pages") or [],
                "metadata": chunk.get("metadata") or {},
                "parent_id": parent_id,
                "parent": None if parent is None else {
                    "parent_id": parent_id,
                    "table_title": (parent.get("table") or {}).get("table_title"),
                    "unit": (parent.get("table") or {}).get("unit"),
                    "source_pages": (parent.get("table") or {}).get("source_pages"),
                    "text": render_parent_table(parent),
                },
            }

        groups: Dict[str, List[Tuple[str, float]]] = {}
        doc_order: List[str] = []
        for chunk_id, score in fused:
            idx = self._id_to_index.get(chunk_id)
            if idx is None:
                continue
            doc_id = self.chunks[idx].get("doc_id") or ""
            if doc_id not in groups:
                groups[doc_id] = []
                doc_order.append(doc_id)
            groups[doc_id].append((chunk_id, score))

        results: List[Dict[str, Any]] = []
        if diversify_by_doc and len(doc_order) > 1:
            cursors = {doc: 0 for doc in doc_order}
            while len(results) < top_k:
                advanced = False
                for doc in doc_order:
                    if len(results) >= top_k:
                        break
                    bucket = groups[doc]
                    while cursors[doc] < len(bucket):
                        chunk_id, score = bucket[cursors[doc]]
                        cursors[doc] += 1
                        item = build(chunk_id, score)
                        if item is not None:
                            results.append(item)
                            advanced = True
                            break
                if not advanced:
                    break
        else:
            for chunk_id, score in fused:
                if len(results) >= top_k:
                    break
                item = build(chunk_id, score)
                if item is not None:
                    results.append(item)
        return results[:top_k]


def load_retriever(index_dir: Optional[Path] = None, mode: str = "auto",
                   parents: Optional[Mapping[str, Dict[str, Any]]] = None) -> HybridRetriever:
    return HybridRetriever(index_dir=index_dir, mode=mode, parents=parents)


__all__ = ["HybridRetriever", "rrf_fuse", "render_parent_table", "load_retriever", "DEFAULT_INDEX_DIR"]
