"""Tests for the EDD helpers: status buckets and report-to-report diffs."""
from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from eval import compare_runs
from src.agent.graph import summarize
from src.agent.state import (
    ANSWERED_PASS, ANSWERED_WARN, ERROR_REFUSED, VALID_REFUSED,
    classify_result, status_rank,
)


def agent_row(qid: str, status: str, *, evidences: int = 5, calc: int = 0,
              citations: int = 3, retry: int = 0, error: str = "") -> dict:
    """Build a report row that lands in ``status`` when classified."""
    sentence = "美的营业总收入 4,585 亿元 [美的集团：2025年度报告 p.26]。"
    answer = sentence * max(citations, 1)
    refused = status in (VALID_REFUSED, ERROR_REFUSED)
    if refused:
        answer = "无法回答：检索到的语料中没有与该问题相关的证据。为避免编造，我不做推测。"
    row = {
        "question_id": qid,
        "question": f"question for {qid}",
        "answer": answer,
        "refused": refused,
        "evidences": [{"evidence_id": f"E{i}", "source_doc": "美的集团：2025年度报告",
                       "pages": [26], "content": "营业总收入 4,585 亿元"} for i in range(evidences)],
        "calc_results": [{"code": "result = 1 + 1", "result": 2, "values": {}} for _ in range(calc)],
        "loop_status": {"passed": status in (ANSWERED_PASS, VALID_REFUSED),
                        "retry_count": retry, "error": error or None},
    }
    if status == ERROR_REFUSED:
        row["error"] = error or "writer_llm_error: LLMFormatError"
    return row


def write_report(rows, path: Path) -> Path:
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


class ClassifyResultTest(unittest.TestCase):
    def test_answered_pass(self):
        self.assertEqual(classify_result(agent_row("q", ANSWERED_PASS)), ANSWERED_PASS)

    def test_answered_warn(self):
        self.assertEqual(classify_result(agent_row("q", ANSWERED_WARN)), ANSWERED_WARN)

    def test_valid_refusal_has_no_error(self):
        row = agent_row("q", VALID_REFUSED)
        self.assertTrue(row["refused"])
        self.assertFalse(row["error"] if "error" in row else None)
        self.assertEqual(classify_result(row), VALID_REFUSED)

    def test_error_refusal_is_not_a_valid_refusal(self):
        # The 402 / empty-message incident looked like a refusal; it must not
        # be filed under valid_refused just because the writer gave up politely.
        row = agent_row("q", ERROR_REFUSED)
        self.assertEqual(classify_result(row), ERROR_REFUSED)

    def test_error_from_loop_status_also_counts(self):
        row = agent_row("q", VALID_REFUSED)
        row["loop_status"]["error"] = "retriever_degraded"
        self.assertEqual(classify_result(row), ERROR_REFUSED)

    def test_status_rank_orders_quality(self):
        ordered = [ERROR_REFUSED, VALID_REFUSED, ANSWERED_WARN, ANSWERED_PASS]
        self.assertEqual([status_rank(s) for s in ordered], sorted(status_rank(s) for s in ordered))

    def test_summarize_splits_buckets(self):
        rows = [agent_row("a", ANSWERED_PASS), agent_row("b", ANSWERED_PASS),
                agent_row("c", VALID_REFUSED), agent_row("d", ERROR_REFUSED),
                agent_row("e", ANSWERED_WARN)]
        counts = summarize(rows)
        self.assertEqual(counts[ANSWERED_PASS], 2)
        self.assertEqual(counts[VALID_REFUSED], 1)
        self.assertEqual(counts[ERROR_REFUSED], 1)
        self.assertEqual(counts[ANSWERED_WARN], 1)
        self.assertEqual(sum(counts.values()), 5)


class AgentReportCompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, base_rows, new_rows):
        base = write_report(base_rows, self.dir / "base.json")
        new = write_report(new_rows, self.dir / "new.json")
        return base, new

    def test_identical_runs_have_no_regression(self):
        rows = [agent_row("q1", ANSWERED_PASS)]
        base, new = self._run(rows, [dict(r) for r in rows])
        result = compare_runs.compare(base, new)
        self.assertEqual(result["summary"]["regressed"], 0)
        self.assertEqual(result["summary"]["same"], 1)
        self.assertEqual(compare_runs.main(["--base", str(base), "--new", str(new)]), 0)

    def test_error_refusal_is_a_regression(self):
        base, new = self._run([agent_row("q4", ANSWERED_PASS)],
                              [agent_row("q4", ERROR_REFUSED)])
        result = compare_runs.compare(base, new)
        self.assertEqual(result["summary"]["regressed"], 1)
        row = result["rows"][0]
        self.assertIn("answered_pass -> error_refused", " ".join(row["regressions"]))
        with redirect_stdout(StringIO()):
            self.assertEqual(compare_runs.main(["--base", str(base), "--new", str(new)]), 1)

    def test_fixed_run_exits_zero(self):
        base, new = self._run([agent_row("q4", ERROR_REFUSED)],
                              [agent_row("q4", ANSWERED_PASS)])
        result = compare_runs.compare(base, new)
        self.assertEqual(result["summary"]["fixed"], 1)
        self.assertEqual(result["summary"]["regressed"], 0)
        with redirect_stdout(StringIO()):
            self.assertEqual(compare_runs.main(["--base", str(base), "--new", str(new)]), 0)

    def test_scalar_mismatch_style_drift_is_surfaced(self):
        # Same status, but the answer lost half its citations: that is drift,
        # not a clean pass, and --strict must turn it into a failure.
        base, new = self._run([agent_row("q4", ANSWERED_PASS, citations=6)],
                              [agent_row("q4", ANSWERED_PASS, citations=1)])
        result = compare_runs.compare(base, new)
        self.assertEqual(result["summary"]["drift"], 1)
        self.assertIn("citations 6 -> 1", " ".join(result["rows"][0]["warnings"]))
        with redirect_stdout(StringIO()):
            self.assertEqual(compare_runs.main(["--base", str(base), "--new", str(new)]), 0)
            self.assertEqual(compare_runs.main(
                ["--base", str(base), "--new", str(new), "--strict"]), 1)

    def test_calc_count_change_is_a_note_not_a_warning(self):
        # q1 used to run a bogus constant "calculation"; removing it is a fix.
        base, new = self._run([agent_row("q1", ANSWERED_PASS, calc=1)],
                              [agent_row("q1", ANSWERED_PASS, calc=0)])
        row = compare_runs.compare(base, new)["rows"][0]
        self.assertEqual(row["direction"], "SAME")
        self.assertEqual(row["warnings"], [])
        self.assertTrue(any("calc_runs 1 -> 0" in note for note in row["notes"]))

    def test_added_and_removed_questions_are_reported(self):
        base, new = self._run([agent_row("q1", ANSWERED_PASS)],
                              [agent_row("q2", ANSWERED_PASS)])
        result = compare_runs.compare(base, new)
        self.assertEqual(result["summary"]["removed"], 1)
        self.assertEqual(result["summary"]["added"], 1)

    def test_unlabelled_trap_question_matches_by_text(self):
        trap = {"question": "美的集团2027年一季度净利润是多少？", "answer": "无法回答：…",
                "refused": True, "evidences": [], "calc_results": [],
                "loop_status": {"passed": True, "retry_count": 0}}
        base, new = self._run([trap], [dict(trap)])
        result = compare_runs.compare(base, new)
        self.assertEqual(result["summary"]["questions"], 1)
        self.assertEqual(result["summary"]["same"], 1)

    def test_refusal_lost_is_flagged(self):
        trap = agent_row("trap", VALID_REFUSED)
        trap["question"] = "美的集团2027年一季度净利润是多少？"
        answered = agent_row("trap", ANSWERED_PASS)
        answered["question"] = trap["question"]
        base, new = self._run([trap], [answered])
        row = compare_runs.compare(base, new)["rows"][0]
        self.assertEqual(row["direction"], "FIXED")
        self.assertTrue(any("refusal_lost" in w for w in row["warnings"]))


class RetrievalReportCompareTest(unittest.TestCase):
    def _report(self, path: Path, rows) -> Path:
        payload = {"summary": {}, "queries": rows, "meta": {"retriever": {"mode": "hybrid"}}}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def _row(self, qid, hit=True, recall=1.0, rank=1):
        return {"id": qid, "question": f"q {qid}", "hit": hit, "recall": recall,
                "first_hit_rank": rank}

    def test_lost_hit_is_a_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._report(Path(tmp) / "b.json", [self._row("q4")])
            new = self._report(Path(tmp) / "n.json", [self._row("q4", hit=False, recall=0.0, rank=None)])
            result = compare_runs.compare(base, new)
            self.assertEqual(result["summary"]["regressed"], 1)
            joined = " ".join(result["rows"][0]["regressions"])
            self.assertIn("hit -> miss", joined)
            self.assertIn("recall", joined)

    def test_rank_improvement_is_fixed_without_penalty(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._report(Path(tmp) / "b.json", [self._row("q5", rank=2)])
            new = self._report(Path(tmp) / "n.json", [self._row("q5", rank=1)])
            result = compare_runs.compare(base, new)
            self.assertEqual(result["summary"]["fixed"], 1)
            self.assertEqual(result["summary"]["regressed"], 0)

    def test_mixing_report_shapes_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = write_report([agent_row("q1", ANSWERED_PASS)], Path(tmp) / "a.json")
            retrieval = self._report(Path(tmp) / "r.json", [self._row("q1")])
            with self.assertRaises(ValueError):
                compare_runs.compare(agent, retrieval)


if __name__ == "__main__":
    unittest.main()
