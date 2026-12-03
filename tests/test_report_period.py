"""Tests for fiscal-period filters and embedding-client robustness.

The corpus ships ``fiscal_period=None`` everywhere (ingestion refuses to invent
accounting facts), so the period used for filtering is always derived. These
tests pin the derivation rules for every filename shape in the corpus plus the
failure modes that used to break long dense builds.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.ingestion.indexer import build_index
from src.retrieval.embedding_client import EmbeddingClient
from src.retrieval.periods import enrich_record_period, parse_period, resolve_period
from src.retrieval.tokenization import metadata_matches


def _record(source_file, doc_type="filing", pages=(1,), **meta):
    return {
        "chunk_id": "c1", "chunk_type": "text", "doc_id": "d1", "parent_id": None,
        "text": "营业收入 1,000 元", "search_text": "营业收入",
        "source_pages": list(pages), "embedding_ready": True,
        "metadata": {"source_file": source_file, "doc_type": doc_type,
                     "companies": ["测试公司"], **meta},
    }


class ParsePeriodTest(unittest.TestCase):
    def test_annual_variants(self):
        cases = {
            "格力电器：2025年年度报告.pdf": (2025, "annual"),
            "美的集团：2025年度报告.pdf": (2025, "annual"),
            "新能源车_比亚迪_2025年_年度报告.PDF": (2025, "annual"),
            "腾讯控股：2025 年报.pdf": (2025, "annual"),
            "阿里巴巴-W：2026财务年度报告.pdf": (2026, "annual"),
        }
        for name, (year, period) in cases.items():
            info = parse_period(name, "filing")
            self.assertEqual((info.report_year, info.fiscal_period), (year, period), name)

    def test_interim_not_mistaken_for_annual(self):
        # "半年度报告" contains "年度报告": the annual rule must not win.
        for name in ("格力电器：2026年半年度报告.pdf", "美的集团：2026中期报告.pdf",
                     "腾讯控股：中期报告 2026.pdf", "理想汽车-Ｗ：2026中期报告.pdf"):
            info = parse_period(name, "filing")
            self.assertEqual(info.fiscal_period, "semi_annual", name)

    def test_quarter_variants(self):
        self.assertEqual(parse_period("美的集团：2026年第三季度报告.pdf", "filing").fiscal_period, "q3")
        self.assertEqual(parse_period("北方华创：2026年三季度报告.pdf", "filing").fiscal_period, "q3")
        # Chinese-numeral half year end quarter (Tencent/HK style).
        tencent = parse_period("腾讯控股：截至二零二六年九月三十日止三个月及九个月业绩公布.pdf", "filing")
        self.assertEqual((tencent.fiscal_period, tencent.report_year), ("q3", 2026))
        alibaba = parse_period(
            "阿里巴巴-W：2026年九月底止季度业绩及截至2026年9月30日止六个月中期业绩公告.pdf", "filing")
        self.assertEqual((alibaba.fiscal_period, alibaba.report_year), ("semi_annual", 2026))
        self.assertEqual(alibaba.period_end, "2026-09-30")

    def test_bare_quarter_uses_calendar_quarter_of_period_end(self):
        info = parse_period("阿里巴巴-W：2026年六月底止季度业绩公告.pdf", "filing")
        self.assertEqual((info.fiscal_period, info.report_year), ("q2", 2026))
        self.assertEqual(info.period_end, "2026-06-30")

    def test_research_has_no_fiscal_period(self):
        info = parse_period(
            "semi/research/半导体设备_东吴证券_20260519_半导体设备2025年报&2026年一季报总结.pdf",
            "research")
        self.assertIsNone(info.fiscal_period)
        self.assertIsNotNone(info.report_year)

    def test_missing_signal_returns_none_instead_of_guessing(self):
        info = parse_period("某公司：公告.pdf", "filing")
        self.assertIsNone(info.fiscal_period)
        self.assertIsNone(info.report_year)


class ResolvePeriodTest(unittest.TestCase):
    def test_metadata_wins_over_filename(self):
        record = _record("格力电器：2026年三季度报告.pdf", fiscal_period="q1", report_year=2027)
        info = resolve_period(record)
        self.assertEqual((info.fiscal_period, info.report_year), ("q1", 2027))
        self.assertEqual(info.period_source, "metadata")

    def test_filename_fills_missing_metadata(self):
        info = resolve_period(_record("格力电器：2025年年度报告.pdf"))
        self.assertEqual((info.fiscal_period, info.report_year), ("annual", 2025))
        self.assertEqual(info.period_source, "filename")

    def test_enrich_backfills_without_mutating_input(self):
        record = _record("美的集团：2026年第三季度报告.pdf")
        enriched = enrich_record_period(record)
        self.assertIsNone(record["metadata"].get("fiscal_period"))
        self.assertEqual(enriched["metadata"]["fiscal_period"], "q3")
        self.assertEqual(enriched["metadata"]["report_year"], 2026)
        self.assertEqual(enriched["metadata"]["period_source"], "filename")

    def test_enrich_is_idempotent(self):
        once = enrich_record_period(_record("美的集团：2025年度报告.pdf"))
        twice = enrich_record_period(once)
        self.assertEqual(once["metadata"], twice["metadata"])


class PeriodFilterTest(unittest.TestCase):
    def test_fiscal_period_match_and_reject(self):
        record = _record("格力电器：2025年年度报告.pdf")
        self.assertTrue(metadata_matches(record, {"fiscal_period": "annual", "report_year": 2025}))
        self.assertFalse(metadata_matches(record, {"fiscal_period": "q3", "report_year": 2025}))
        self.assertFalse(metadata_matches(record, {"fiscal_period": "annual", "report_year": 2026}))

    def test_period_aliases_accepted(self):
        record = _record("格力电器：2026年三季度报告.pdf")
        for key in ("fiscal_period", "period_type", "report_period"):
            self.assertTrue(metadata_matches(record, {key: "q3"}), key)
        for key in ("report_year", "fiscal_year", "year"):
            self.assertTrue(metadata_matches(record, {key: 2026}), key)

    def test_list_values_are_any_of(self):
        record = _record("美的集团：2026中期报告.pdf")
        self.assertTrue(metadata_matches(record, {"fiscal_period": ["annual", "semi_annual"]}))
        self.assertFalse(metadata_matches(record, {"fiscal_period": ["annual", "q3"]}))

    def test_unknown_period_fails_closed(self):
        record = _record("某公司：公告.pdf")
        self.assertFalse(metadata_matches(record, {"fiscal_period": "annual"}))
        self.assertFalse(metadata_matches(record, {"report_year": 2025}))
        # Without a period filter the record is still retrievable.
        self.assertTrue(metadata_matches(record, {"doc_type": "filing"}))

    def test_period_filter_combines_with_company_filter(self):
        record = _record("格力电器：2025年年度报告.pdf")
        self.assertTrue(metadata_matches(record, {"companies": ["格力电器"],
                                                  "fiscal_period": "annual"}))
        self.assertFalse(metadata_matches(record, {"companies": ["美的集团"],
                                                   "fiscal_period": "annual"}))


class _FakeEmbeddings:
    def __init__(self, outcomes, dim=4):
        self.outcomes = list(outcomes)
        self.dim = dim
        self.calls = 0
        self.sizes = []

    def create(self, model, input):
        self.calls += 1
        self.sizes.append(len(input))
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(data=[
            SimpleNamespace(index=i, embedding=[float(i + 1)] * self.dim)
            for i in range(len(input))
        ])


class _ApiError(Exception):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class EmbeddingClientRetryTest(unittest.TestCase):
    def _client(self, outcomes, **kwargs):
        client = EmbeddingClient(api_key="k", model="m", retry_sleep=lambda _s: None, **kwargs)
        fake = _FakeEmbeddings(outcomes)
        client._client = SimpleNamespace(embeddings=fake)
        return client, fake

    def test_retries_rate_limit_then_succeeds(self):
        client, fake = self._client([_ApiError("rate limit", 429), _ApiError("boom", 503)])
        matrix = client.embed(["a", "b"])
        self.assertEqual(matrix.shape, (2, 4))
        self.assertEqual(fake.calls, 3)
        self.assertEqual(client.retry_count, 2)
        self.assertAlmostEqual(float(np.linalg.norm(matrix[0])), 1.0, places=5)

    def test_auth_error_is_not_retried(self):
        client, fake = self._client([_ApiError("bad key", 401)])
        with self.assertRaises(_ApiError):
            client.embed(["a"])
        self.assertEqual(fake.calls, 1)
        self.assertEqual(client.retry_count, 0)

    def test_gives_up_after_max_retries(self):
        outcomes = [_ApiError("timeout", 504)] * 3
        client, fake = self._client(outcomes, max_retries=2)
        with self.assertRaises(_ApiError):
            client.embed(["a"])
        self.assertEqual(fake.calls, 3)  # 1 initial + 2 retries
        self.assertEqual(client.retry_count, 2)

    def test_batches_by_batch_size(self):
        client, fake = self._client([None] * 3, batch_size=2)
        matrix = client.embed(["a", "b", "c", "d", "e"])
        self.assertEqual(fake.sizes, [2, 2, 1])
        self.assertEqual(matrix.shape, (5, 4))

    def test_vector_count_mismatch_raises(self):
        client = EmbeddingClient(api_key="k", model="m", retry_sleep=lambda _s: None)
        client._client = SimpleNamespace(embeddings=SimpleNamespace(
            create=lambda model, input: SimpleNamespace(data=[])))
        with self.assertRaises(RuntimeError):
            client.embed(["a", "b"])

    def test_min_interval_is_throttled_without_real_sleeping(self):
        slept = []
        client = EmbeddingClient(api_key="k", model="m", min_interval=0.5,
                                 retry_sleep=slept.append)
        client._client = SimpleNamespace(embeddings=_FakeEmbeddings([None]))
        client.embed(["a"])
        # First call has no previous timestamp, so nothing to wait for.
        self.assertTrue(all(0 <= s <= 0.5 for s in slept))


class IndexPeriodMetadataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.chunks_path = self.root / "all_chunks.jsonl"
        rows = [
            _record("格力电器：2025年年度报告.pdf", pages=(8,)),
            _record("格力电器：2026年半年度报告.pdf", pages=(9,)),
            _record("美的集团：2026中期报告.pdf", pages=(3,)),
        ]
        for i, row in enumerate(rows):
            row["chunk_id"] = f"c{i}"
            row["text"] = f"营业收入 {i} 元"
            row["search_text"] = f"营业收入 {i} 元"
        with open(self.chunks_path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_backfills_period_metadata(self):
        index_dir = self.root / "index"
        meta = build_index(chunks_path=self.chunks_path, index_dir=index_dir,
                           mode="bm25", progress=False)
        self.assertIn("annual/2025", meta["period_distribution"])
        self.assertIn("semi_annual/2026", meta["period_distribution"])
        stored = [json.loads(line) for line in
                  (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        periods = {row["metadata"]["source_file"]: row["metadata"]["fiscal_period"] for row in stored}
        self.assertEqual(periods["格力电器：2025年年度报告.pdf"], "annual")
        self.assertEqual(periods["美的集团：2026中期报告.pdf"], "semi_annual")

    def test_explicit_hybrid_without_credentials_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            build_index(chunks_path=self.chunks_path, index_dir=self.root / "idx2",
                        mode="hybrid", embedding_client=EmbeddingClient(), progress=False)

    def test_auto_mode_without_credentials_still_builds_bm25(self):
        meta = build_index(chunks_path=self.chunks_path, index_dir=self.root / "idx3",
                           mode="auto", embedding_client=EmbeddingClient(), progress=False)
        self.assertEqual(meta["mode"], "bm25")
        self.assertFalse(meta["dense_ready"])


if __name__ == "__main__":
    unittest.main()
