"""Tests for BM25/dense hybrid retrieval, metadata filters and parent expansion."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ingestion.indexer import build_index
from src.retrieval.embedding_client import EmbeddingClient
from src.retrieval.hybrid_retriever import HybridRetriever, rrf_fuse
from src.retrieval.tokenization import metadata_matches, tokenize
from eval.eval_rag import default_report_path, gold_match, index_tag

REPO_ROOT_PATH = Path(__file__).resolve().parents[1]


def _chunk(chunk_id, text, *, doc="格力电器：2025年年度报告", pages=(8,),
           chunk_type="text", companies=("格力电器",), doc_type="filing",
           parent_id=None, embedding_ready=True):
    return {
        "chunk_id": chunk_id,
        "chunk_type": chunk_type,
        "doc_id": "doc-" + doc,
        "parent_id": parent_id,
        "text": text,
        "search_text": " ".join(companies) + " " + text,
        "source_pages": list(pages),
        "embedding_ready": embedding_ready,
        "over_embedding_budget": not embedding_ready,
        "review_required": False,
        "metadata": {
            "source_file": f"appliance/filings/{companies[0]}/{doc}.pdf",
            "companies": list(companies),
            "company": companies[0] if len(companies) == 1 else None,
            "doc_type": doc_type,
            "industry": "appliance",
            "section_path": "第二节 > 九、非经常性损益项目及金额",
            "unit": "元",
        },
    }


class FakeEmbeddingClient:
    available = True
    model = "fake-embedding"

    def embed(self, texts):
        vectors = []
        for text in texts:
            vec = np.zeros(8, dtype=np.float32)
            for char in str(text):
                vec[ord(char) % 8] += 1.0
            norm = np.linalg.norm(vec) or 1.0
            vectors.append(vec / norm)
        return np.asarray(vectors, dtype=np.float32)


class HybridRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.chunks_path = self.root / "all_chunks.jsonl"
        self.index_dir = self.root / "index"
        self.chunks = [
            _chunk("c1", "格力电器 2025 年非经常性损益项目及金额：政府补助 100 元"),
            _chunk("c2", "美的集团 2026 年前三季度营业收入 367,364,936 千元",
                   doc="美的集团：2026年第三季度报告", pages=(2,), companies=("美的集团",)),
            _chunk("c3", "家电行业周报：美的集团与格力电器 2026 年上半年营收对比",
                   doc="消费家电_上海证券_20260907_周报", pages=(3,),
                   companies=("美的集团", "格力电器"), doc_type="research"),
            _chunk("c4a", "非经常性损益 项目 2025 年金额 政府补助 100",
                   chunk_type="table", parent_id="p1"),
            _chunk("c4b", "非经常性损益 其他项目 2025 年金额 50",
                   chunk_type="table", parent_id="p1"),
            _chunk("c5", "超长表格块：营业收入 分季度 明细", chunk_type="table",
                   embedding_ready=False),
        ]
        # Filler documents keep BM25 IDF positive: with only a handful of docs a
        # term present in half the corpus gets idf == 0 and every score collapses
        # to zero, which is an artifact of the fixture rather than the retriever.
        for i in range(6):
            self.chunks.append(_chunk(
                f"f{i}", f"公司治理 董事会 监事会 内部控制 风险管理 关联交易 对外担保 第{i}节",
                doc=f"其他公司{i}：2025年年度报告", pages=(20 + i,),
                companies=(f"其他公司{i}",)))
        with open(self.chunks_path, "w", encoding="utf-8") as handle:
            for record in self.chunks:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        with open(self.root / "parents.jsonl", "w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "parent_id": "p1",
                "parent_type": "logical_table",
                "source_pages": [8],
                "table": {
                    "table_title": "九、非经常性损益项目及金额",
                    "unit": "元",
                    "source_pages": [8],
                    "rows": [{"cells": ["项目", "2025年金额"]},
                             {"cells": ["政府补助", "100"]}],
                },
            }, ensure_ascii=False) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, mode="bm25", client=None):
        return build_index(chunks_path=self.chunks_path, index_dir=self.index_dir,
                           mode=mode, embedding_client=client, progress=False)

    def test_bm25_finds_keyword_chunk(self):
        meta = self._build()
        self.assertEqual(meta["mode"], "bm25")
        retriever = HybridRetriever(index_dir=self.index_dir, mode="bm25")
        results = retriever.search("格力电器 非经常性损益", top_k=5)
        self.assertTrue(results)
        self.assertIn("c1", {r["chunk_id"] for r in results})
        # BM25 length normalisation may rank a short table fragment above the
        # prose chunk; what matters is that within its own document the prose
        # answer is the first text chunk. Results are doc-diversified, so a
        # chunk from another document can legitimately appear in between.
        same_doc = [r for r in results
                    if r["metadata"]["source_file"].endswith("格力电器：2025年年度报告.pdf")]
        text_hits = [r for r in same_doc if r["chunk_type"] == "text"]
        self.assertEqual(text_hits[0]["chunk_id"], "c1")

    def test_company_filter_excludes_other_company(self):
        self._build()
        retriever = HybridRetriever(index_dir=self.index_dir, mode="bm25")
        results = retriever.search("营业收入", top_k=10, filters={"companies": ["美的集团"]})
        self.assertTrue(results)
        for item in results:
            self.assertIn("美的集团", item["metadata"]["companies"])

    def test_doc_type_filter_blocks_research(self):
        self._build()
        retriever = HybridRetriever(index_dir=self.index_dir, mode="bm25")
        results = retriever.search("美的集团 格力电器 营收", top_k=10,
                                   filters={"companies": ["美的集团", "格力电器"],
                                            "doc_type": "filing"})
        self.assertTrue(results)
        self.assertTrue(all(item["metadata"]["doc_type"] == "filing" for item in results))
        self.assertNotIn("c3", {item["chunk_id"] for item in results})

    def test_auto_mode_degrades_to_bm25_without_key(self):
        self._build(mode="bm25")
        retriever = HybridRetriever(index_dir=self.index_dir, mode="auto",
                                    embedding_client=EmbeddingClient(api_key=None, model=None))
        self.assertEqual(retriever.mode, "bm25")
        self.assertTrue(retriever.search("非经常性损益", top_k=2))

    def test_table_fragments_collapse_to_parent(self):
        self._build()
        retriever = HybridRetriever(index_dir=self.index_dir, mode="bm25")
        results = retriever.search("非经常性损益 金额", top_k=6)
        parent_hits = [r for r in results if r["parent_id"] == "p1"]
        self.assertEqual(len(parent_hits), 1)
        self.assertIsNotNone(parent_hits[0]["parent"])
        self.assertIn("政府补助", parent_hits[0]["parent"]["text"])
        self.assertEqual(parent_hits[0]["parent"]["unit"], "元")

    def test_dense_channel_skips_non_ready_chunks(self):
        meta = self._build(mode="hybrid", client=FakeEmbeddingClient())
        self.assertTrue(meta["dense_ready"])
        self.assertEqual(meta["dense_count"], len(self.chunks) - 1)  # c5 is not ready
        retriever = HybridRetriever(index_dir=self.index_dir, mode="hybrid",
                                    embedding_client=FakeEmbeddingClient())
        self.assertTrue(retriever.dense_available)
        results = retriever.search("格力电器 非经常性损益", top_k=3, expand_parents=False)
        self.assertTrue(results)
        self.assertIsNotNone(results[0]["dense_score"])
        self.assertNotIn("c5", {r["chunk_id"] for r in results})

    def test_rrf_fusion_prefers_shared_documents(self):
        fused = rrf_fuse([["a", "b", "c"], ["c", "a", "d"]], k=60)
        order = [doc_id for doc_id, _ in fused]
        self.assertEqual(order[:2], ["a", "c"])  # both appear in both channels
        self.assertGreater(fused[0][1], fused[-1][1])

    def test_metadata_filter_supports_doc_id_and_industry(self):
        record = self.chunks[0]
        self.assertTrue(metadata_matches(record, {"doc_id": record["doc_id"]}))
        self.assertFalse(metadata_matches(record, {"doc_id": "missing"}))
        self.assertTrue(metadata_matches(record, {"industry": "appliance"}))
        self.assertFalse(metadata_matches(record, {"industry": "semi"}))

    def test_tokenizer_strips_numeric_commas(self):
        tokens = tokenize("营业收入 170,447,058,533.57 元")
        self.assertIn("170447058533.57", tokens)


class DocumentDiversificationTest(unittest.TestCase):
    """Multi-document questions must not be answered from one annual report only."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        chunks_path = self.root / "all_chunks.jsonl"
        rows = []
        # Document A dominates on term frequency; document B is the other side
        # of a "A vs B" question and would otherwise never surface.
        for i in range(3):
            rows.append(_chunk(f"a{i}", "营业收入 营业收入 营业收入 营业收入 明细" + " 甲" * i,
                               doc="甲公司：2025年年度报告", companies=("甲公司",)))
        for i in range(3):
            rows.append(_chunk(f"b{i}", "营业收入 明细" + " 乙" * 30,
                               doc="乙公司：2025年年度报告", pages=(30 + i,),
                               companies=("乙公司",)))
        for i in range(14):
            rows.append(_chunk(f"f{i}", f"公司治理 董事会 监事会 风险管理 第{i}节",
                               doc=f"其他公司{i}：2025年年度报告", pages=(50 + i,),
                               companies=(f"其他公司{i}",)))
        with open(chunks_path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        build_index(chunks_path=chunks_path, index_dir=self.root / "index",
                    mode="bm25", progress=False)
        self.retriever = HybridRetriever(index_dir=self.root / "index", mode="bm25")

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_robin_covers_both_documents(self):
        results = self.retriever.search("营业收入", top_k=4, diversify_by_doc=True)
        docs = {r["doc_id"] for r in results}
        self.assertIn("doc-甲公司：2025年年度报告", docs)
        self.assertIn("doc-乙公司：2025年年度报告", docs)

    def test_without_diversification_one_document_dominates(self):
        # Document A has exactly 3 chunks, all ranked above document B's.
        results = self.retriever.search("营业收入", top_k=3, diversify_by_doc=False)
        self.assertEqual({r["doc_id"] for r in results}, {"doc-甲公司：2025年年度报告"})

    def test_single_document_query_is_unaffected(self):
        diversified = self.retriever.search("营业收入", top_k=3, diversify_by_doc=True,
                                            filters={"companies": ["甲公司"]})
        plain = self.retriever.search("营业收入", top_k=3, diversify_by_doc=False,
                                      filters={"companies": ["甲公司"]})
        self.assertEqual([r["chunk_id"] for r in diversified], [r["chunk_id"] for r in plain])


class GoldMatchTest(unittest.TestCase):
    def test_doc_and_page_matching(self):
        result = {"metadata": {"source_file": "appliance/filings/格力电器/格力电器：2025年年度报告.pdf"},
                  "source_pages": [7, 8]}
        self.assertTrue(gold_match(result, {"doc": "格力电器：2025年年度报告", "pages": [8]}))
        self.assertFalse(gold_match(result, {"doc": "格力电器：2025年年度报告", "pages": [9]}))
        self.assertFalse(gold_match(result, {"doc": "美的集团：2025年度报告", "pages": [8]}))


class ReportPathTest(unittest.TestCase):
    def test_default_path_never_reuses_baseline_name(self):
        mvp = REPO_ROOT_PATH / "data" / "index_mvp"
        path = default_report_path(mvp, "hybrid", 5)
        self.assertEqual(path.name, "mvp_hybrid_top5.json")
        self.assertNotEqual(path.name, "bm25_baseline.json")

    def test_default_path_encodes_ablation_flags(self):
        full = REPO_ROOT_PATH / "data" / "index"
        path = default_report_path(full, "bm25", 5, strip_period_filters=True,
                                   no_diversify=True)
        self.assertEqual(path.name, "all_bm25_top5_nofilter_nodiv.json")

    def test_index_tag(self):
        self.assertEqual(index_tag(REPO_ROOT_PATH / "data" / "index"), "all")
        self.assertEqual(index_tag(REPO_ROOT_PATH / "data" / "index_mvp"), "mvp")
        self.assertEqual(index_tag(REPO_ROOT_PATH / "data" / "index_custom"), "custom")


if __name__ == "__main__":
    unittest.main()
