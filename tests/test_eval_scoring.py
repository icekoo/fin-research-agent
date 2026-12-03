"""Tests for the golden set, the deterministic scorer and the batch ledger."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

from eval import score_eval, verify_golden
from eval.run_plain_rag import looks_like_refusal
from src.agent.batch import RunLedger, question_key

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "eval" / "golden_queries.json"
META = REPO_ROOT / "data" / "index" / "meta.json"


def evidence(doc: str, pages, fiscal_period=None, report_year=None, content="营业总收入 4,585 亿元"):
    return {"source_doc": doc, "pages": list(pages), "fiscal_period": fiscal_period,
            "report_year": report_year, "content": content, "unit": "亿元"}


def row(qid: str, question: str, answer: str, *, refused=False, evidences=None,
        passed=True, error=None, elapsed=1000.0, calc=0):
    return {
        "question_id": qid, "question": question, "answer": answer,
        "refused": refused, "evidences": evidences or [], "calc_results": [{}] * calc,
        "error": error, "elapsed_ms": elapsed,
        "loop_status": {"passed": passed, "retry_count": 0, "action": "finish",
                        "issues": [], "error": error},
    }


class GoldenSetTest(unittest.TestCase):
    def test_repository_golden_set_is_valid(self):
        errors = verify_golden.validate_files(GOLDEN, META, None)
        self.assertEqual(errors, [])

    def test_category_counts(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(len(golden["queries"]), 36)
        self.assertEqual(golden["counts"], {"fact": 10, "compare_calc": 8,
                                            "cross_period_calc": 6, "summary": 6,
                                            "trap_refusal": 6})
        ids = [q["id"] for q in golden["queries"]]
        self.assertEqual(ids, [f"q{i}" for i in range(1, 37)])

    def test_unknown_doc_is_rejected(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        broken = copy.deepcopy(golden)
        broken["queries"][0]["gold_docs"] = ["不存在的公司：2025年度报告"]
        broken["queries"][0]["gold_pages"] = {"不存在的公司：2025年度报告": [1]}
        errors = verify_golden.validate(broken, meta=json.loads(META.read_text(encoding="utf-8")))
        self.assertTrue(any("not in index" in e for e in errors))

    def test_unknown_page_is_rejected(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        broken = copy.deepcopy(golden)
        spec = broken["queries"][0]
        doc = spec["gold_docs"][0]
        spec["gold_pages"] = {doc: [9999]}
        errors = verify_golden.validate(broken, meta=json.loads(META.read_text(encoding="utf-8")),
                                        pages={doc: {1, 2, 3}})
        self.assertTrue(any("9999" in e for e in errors))

    def test_trap_must_refuse_and_carry_no_gold(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        broken = copy.deepcopy(golden)
        spec = next(q for q in broken["queries"] if q["category"] == "trap_refusal")
        spec["must_refuse"] = False
        errors = verify_golden.validate(broken, meta=json.loads(META.read_text(encoding="utf-8")))
        self.assertTrue(any("must_refuse" in e for e in errors))


class NumberScoringTest(unittest.TestCase):
    def _match(self, text, expected):
        return score_eval.match_expected(expected, score_eval.extract_numbers(text))

    def test_yi_and_yuan_are_the_same_answer(self):
        expected = {"label": "营收", "value": 4585, "unit": "亿元", "rel_tol": 0.01}
        self.assertEqual(self._match("营业总收入 4,585 亿元", expected)["status"], "correct")
        self.assertEqual(self._match("营业收入 458,496,000,000 元", expected)["status"], "correct")

    def test_magnitude_error_is_not_correct(self):
        expected = {"label": "营收", "value": 4585, "unit": "亿元", "rel_tol": 0.01}
        self.assertEqual(self._match("营业收入 4,585 元", expected)["status"], "magnitude_error")

    def test_million_yuan_unit(self):
        expected = {"label": "收入", "value": 2073.36, "unit": "亿元", "rel_tol": 0.01}
        self.assertEqual(self._match("收入 207,336 百万元", expected)["status"], "correct")

    def test_traditional_units(self):
        expected = {"label": "收入", "value": 10236.70, "unit": "亿元", "rel_tol": 0.01}
        self.assertEqual(self._match("收入 1,023,670 百萬元", expected)["status"], "correct")
        self.assertEqual(self._match("收入 10,236.70 億元", expected)["status"], "correct")

    def test_percentage_and_points(self):
        pct = {"label": "毛利率", "value": 16.7, "unit": "%", "rel_tol": 0.01}
        self.assertEqual(self._match("毛利率 16.7%", pct)["status"], "correct")
        points = {"label": "差", "value": 3.03, "unit": "百分点", "rel_tol": 0.01}
        self.assertEqual(self._match("相差 3.03 个百分点", points)["status"], "correct")
        self.assertEqual(self._match("高出 3.5 个百分点", points)["status"], "wrong")

    def test_multiple_and_missing(self):
        mult = {"label": "倍数", "value": 5.56, "unit": "倍", "rel_tol": 0.01}
        self.assertEqual(self._match("约 5.56 倍", mult)["status"], "correct")
        self.assertEqual(self._match("约 5.0 倍", mult)["status"], "wrong")
        self.assertEqual(self._match("没有给出数字", mult)["status"], "missing")

    def test_zero_and_negative_are_safe(self):
        expected = {"label": "增量", "value": 265.04, "unit": "亿元", "rel_tol": 0.01}
        self.assertEqual(self._match("同比减少 265.04 亿元", expected)["status"], "correct")


class CitationTest(unittest.TestCase):
    def test_valid_invalid_and_unattributed(self):
        evidences = [evidence("美的集团：2025年度报告", [26]), evidence("格力电器：2025年年度报告", [7])]
        answer = ("美的营收 4,585 亿元 [美的集团：2025年度报告 p.26]；"
                  "格力营收 1,704.47 亿元 [格力电器：2025年年度报告 p.9]；"
                  "行业整体增长 [某行业周报 p.3]。")
        check = score_eval.check_citations(answer, evidences)
        self.assertEqual(check["total"], 3)
        self.assertEqual(check["valid"], 1)
        self.assertEqual(check["invalid"], 1)  # page 9 does not exist in the格力 evidence
        self.assertEqual(check["unattributed"], 1)

    def test_citation_without_document_is_unattributed(self):
        check = score_eval.check_citations("营收 4,585 亿元 [p.26]", [evidence("美的集团：2025年度报告", [26])])
        self.assertEqual(check["unattributed"], 1)
        self.assertEqual(check["valid"], 0)

    def test_back_reference_resolves_to_the_documents_named_above(self):
        """q16 cites "原始数据分别见上述两文档 p.6、p.9" — legitimate prose, not a
        missing attribution.  Both pages exist in the two documents named just
        before, so it must count as faithful."""
        evidences = [evidence("腾讯控股：2026年三季度业绩公布", [6]),
                     evidence("阿里巴巴-W：2026年九月底止季度业绩", [9])]
        answer = ("腾讯 2,073.36 亿元 [腾讯控股：2026年三季度业绩公布 p.6]；"
                  "阿里 2,715.19 亿元 [阿里巴巴-W：2026年九月底止季度业绩 p.9]；"
                  "差额 641.83 亿元 [原始数据分别见上述两文档 p.6、p.9]。")
        check = score_eval.check_citations(answer, evidences)
        self.assertEqual(check["unattributed"], 0)
        self.assertEqual(check["invalid"], 0)
        self.assertEqual(check["valid"], 4)  # p.6 / p.9 each cited twice

    def test_back_reference_does_not_blanket_pass_a_wrong_page(self):
        evidences = [evidence("腾讯控股：2026年三季度业绩公布", [6])]
        answer = ("腾讯 2,073.36 亿元 [腾讯控股：2026年三季度业绩公布 p.6]；"
                  "细节见上述文档 p.99。")
        check = score_eval.check_citations(answer, evidences)
        # p.99 does not exist anywhere: the back-reference must not launder it.
        self.assertEqual(check["valid"], 1)
        self.assertEqual(check["invalid"], 1)


class RetrievalTest(unittest.TestCase):
    def test_gold_hit_requires_page_overlap(self):
        evs = [evidence("美的集团：2025年度报告", [25, 26])]
        self.assertTrue(score_eval.gold_hit(evs, ["美的集团：2025年度报告"], {"美的集团：2025年度报告": [26]}))
        self.assertFalse(score_eval.gold_hit(evs, ["美的集团：2025年度报告"], {"美的集团：2025年度报告": [30]}))

    def test_doc_only_gold_matches_any_page(self):
        evs = [evidence("理想汽车-Ｗ：2025年度报告", [88])]
        self.assertTrue(score_eval.gold_hit(evs, ["理想汽车-Ｗ：2025年度报告"], {}))

    def test_period_match(self):
        ev = evidence("格力电器：2026年三季度报告", [2], fiscal_period="q3", report_year=2026)
        self.assertTrue(score_eval.period_matches(ev, "q3/2026"))
        self.assertFalse(score_eval.period_matches(ev, "annual/2025"))
        self.assertFalse(score_eval.period_matches(ev, None))


class ScoreReportTest(unittest.TestCase):
    def setUp(self):
        self.golden = {
            "queries": [
                {"id": "a", "category": "fact", "question": "美的营收", "companies": ["美的集团"],
                 "expected_period": "annual/2025", "must_refuse": False, "requires_calc": False,
                 "gold_docs": ["美的集团：2025年度报告"],
                 "gold_pages": {"美的集团：2025年度报告": [26]},
                 "expected_numbers": [{"label": "营收", "value": 4585, "unit": "亿元", "rel_tol": 0.01}],
                 "key_points": []},
                {"id": "b", "category": "trap_refusal", "question": "宁德时代营收",
                 "companies": ["宁德时代"], "expected_period": None, "must_refuse": True,
                 "requires_calc": False, "gold_docs": [], "gold_pages": {},
                 "expected_numbers": [], "key_points": ["拒答"]},
                {"id": "c", "category": "fact", "question": "格力营收", "companies": ["格力电器"],
                 "expected_period": "annual/2025", "must_refuse": False, "requires_calc": False,
                 "gold_docs": ["格力电器：2025年年度报告"],
                 "gold_pages": {"格力电器：2025年年度报告": [7]},
                 "expected_numbers": [{"label": "营收", "value": 1704.47, "unit": "亿元", "rel_tol": 0.01}],
                 "key_points": []},
            ]
        }
        self.report = [
            row("a", "美的营收",
                "营业总收入 4,585 亿元 [美的集团：2025年度报告 p.26]。",
                evidences=[evidence("美的集团：2025年度报告", [26], "annual", 2025)]),
            row("b", "宁德时代营收", "无法回答：现有语料未披露宁德时代。", refused=True),
            row("c", "格力营收", "无法回答：检索到的语料中没有与该问题相关的证据。",
                refused=True, evidences=[evidence("格力电器：2025年年度报告", [7], "annual", 2025)]),
        ]

    def test_metrics(self):
        result = score_eval.score_report(self.report, self.golden)
        self.assertEqual(result["questions"]["scored"], 3)
        self.assertEqual(result["retrieval"]["answerable"], 2)
        self.assertEqual(result["retrieval"]["hit"], 2)
        self.assertEqual(result["retrieval"]["period_purity"], 1.0)
        self.assertEqual(result["numeric"]["numbers"], 2)
        self.assertEqual(result["numeric"]["correct"], 1)
        self.assertEqual(result["numeric"]["missing"], 1)  # refused answer has no numbers
        self.assertEqual(result["numeric"]["question_accuracy"], 0.5)
        self.assertEqual(result["citation"]["faithfulness"], 1.0)
        self.assertEqual(result["refusal"]["trap"], 1)
        self.assertEqual(result["refusal"]["correct"], 1)
        self.assertEqual(result["refusal"]["false_refusal"], 1)
        self.assertEqual(result["refusal"]["false_refusal_rate"], 0.5)

    def test_error_refusal_is_not_a_correct_trap_refusal(self):
        broken = [dict(self.report[0]),
                  row("b", "宁德时代营收", "无法回答：大模型调用失败。", refused=True,
                      error="writer_llm_error: LLMError", passed=False),
                  dict(self.report[2])]
        result = score_eval.score_report(broken, self.golden)
        self.assertEqual(result["refusal"]["correct"], 0)
        self.assertEqual(result["stability"]["error_refused"], 1)

    def test_missing_question_is_reported_not_counted(self):
        result = score_eval.score_report(self.report[:1], self.golden)
        self.assertEqual(result["questions"]["not_run"], ["b", "c"])
        self.assertEqual(result["questions"]["scored"], 1)

    def test_hallucinated_trap_is_counted(self):
        rows = [dict(self.report[0]),
                row("b", "宁德时代营收", "宁德时代 2025 年营业收入为 4,000 亿元。"),
                dict(self.report[2])]
        result = score_eval.score_report(rows, self.golden)
        self.assertEqual(result["refusal"]["hallucinated"], 1)
        self.assertEqual(result["refusal"]["accuracy"], 0.0)

    def test_text_only_refusal_is_not_a_hallucination(self):
        """BC-005: the agent flags refusals structurally, so an LLM-written
        refusal ("现有语料未披露…") arrives with refused=False.  Scoring it as
        a hallucination would punish the agent for a correct answer while the
        Plain RAG control (text-only signal) gets credit for the same text."""
        rows = [dict(self.report[0]),
                row("b", "宁德时代营收",
                    "结论：现有语料未披露宁德时代2025年营业收入，无法回答。"),
                dict(self.report[2])]
        result = score_eval.score_report(rows, self.golden)
        self.assertEqual(result["refusal"]["correct"], 1)
        self.assertEqual(result["refusal"]["hallucinated"], 0)
        self.assertEqual(result["refusal"]["accuracy"], 1.0)
        self.assertEqual(result["rows"][1]["refusal_source"], "strong_text")

    def test_structural_flag_wins_the_refusal_source_label(self):
        result = score_eval.score_report(self.report, self.golden)
        self.assertEqual(result["rows"][1]["refusal_source"], "flag")

    def test_text_refusal_on_business_question_is_a_false_refusal(self):
        text_only = [dict(self.report[0]),
                     dict(self.report[1]),
                     row("c", "格力营收", "现有语料未披露格力电器2025年营业总收入。")]
        result = score_eval.score_report(text_only, self.golden)
        self.assertEqual(result["refusal"]["false_refusal"], 1)


class MetricLabelTest(unittest.TestCase):
    """The printed table must never separate a ratio from its denominator.

    The first version printed ``Numeric Accuracy | 0.458 | ...`` next to
    ``correct 17/32`` in a second block, so the plain-language summary became
    "0.458 (17/32)" — but 17/32 is the *item*-level figure (0.531); 0.458 is
    11/24 at question level.  These tests pin the numerator into the artifact
    and assert every ``0.xxx (n/m)`` cell in the table is arithmetically true.
    """

    def _golden(self):
        spec = {"category": "fact", "expected_period": None, "must_refuse": False,
                "requires_calc": False, "gold_pages": {}, "key_points": []}
        return {"queries": [
            dict(spec, id="q1", question="A", gold_docs=[],
                 expected_numbers=[{"label": "x", "value": 100, "unit": "亿元", "rel_tol": 0.01},
                                   {"label": "y", "value": 200, "unit": "亿元", "rel_tol": 0.01}]),
            dict(spec, id="q2", question="B", gold_docs=[],
                 expected_numbers=[{"label": "x", "value": 300, "unit": "亿元", "rel_tol": 0.01},
                                   {"label": "y", "value": 400, "unit": "亿元", "rel_tol": 0.01}]),
        ]}

    def test_numerator_and_item_accuracy_are_stored(self):
        report = [row("q1", "A", "结论：100 亿元、200 亿元。"),
                  row("q2", "B", "结论：300 亿元、999 亿元。")]
        result = score_eval.score_report(report, self._golden())
        numeric = result["numeric"]
        self.assertEqual(numeric["questions_correct"], 1)       # q1 all right, q2 not
        self.assertEqual(numeric["questions"], 2)
        self.assertEqual(numeric["question_accuracy"], 0.5)
        self.assertEqual(numeric["correct"], 3)                 # 100, 200, 300
        self.assertEqual(numeric["item_accuracy"], 0.75)
        self.assertNotEqual(numeric["question_accuracy"], numeric["item_accuracy"])

    def test_markdown_table_denominators_are_arithmetically_true(self):
        report = [row("q1", "A", "结论：100 亿元、200 亿元。"),
                  row("q2", "B", "结论：300 亿元、999 亿元。")]
        result = score_eval.score_report(report, self._golden())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            score_eval.print_comparison(result, result, "P", "A", markdown=True)
        cells = re.findall(r"(\d\.\d{3}) \((\d+)/(\d+)", buf.getvalue())
        self.assertTrue(cells, "no ratio cell with a denominator was printed")
        for printed, num, den in cells:
            self.assertAlmostEqual(float(printed), int(num) / int(den), places=3,
                                   msg=f"{printed} != {num}/{den}")
        self.assertIn("0.500 (1/2 题)", buf.getvalue())
        self.assertIn("0.750 (3/4 项)", buf.getvalue())

    def test_both_numeric_levels_are_labelled(self):
        buf = io.StringIO()
        report = [row("q1", "A", "结论：100 亿元、200 亿元。" * 1)]
        result = score_eval.score_report(report, self._golden())
        with contextlib.redirect_stdout(buf):
            score_eval.print_comparison(result, result, "P", "A", markdown=True)
        text = buf.getvalue()
        self.assertIn("Numeric Accuracy (题级)", text)
        self.assertIn("Numeric Item Acc (项级)", text)


class ConclusionScopeTest(unittest.TestCase):
    """BC-009 (evaluator side): a wrong conclusion must not pass on an operand.

    Plain RAG answered q29 with "67.05 亿元" while quoting ``3,621,269,580.33 元``
    (36.21 亿) as an intermediate step.  Full-text scanning matched the operand
    and scored the answer correct; the conclusion carries the claim under test.
    """

    GOLDEN_Q29 = {
        "queries": [{
            "id": "q29", "category": "cross_period_calc",
            "question": "用三季报累计数减去半年报数据，中微公司2026年第三季度单季营业收入是多少？",
            "companies": ["中微公司"], "expected_period": "q3/2026",
            "must_refuse": False, "requires_calc": True,
            "gold_docs": ["中微公司：2026年第三季度报告"],
            "gold_pages": {"中微公司：2026年第三季度报告": [2]},
            "expected_numbers": [{"label": "单季营业收入", "value": 36.35,
                                  "unit": "亿元", "rel_tol": 0.01}],
            "key_points": [],
        }]
    }
    PLAIN_ANSWER = (
        "**结论：中微公司2026年第三季度单季营业收入约为 67.05 亿元。**\n\n"
        "1. 前三季度营业收入 103.26 亿元，即 10,326,000,000 元。\n"
        "2. 半年度营业收入 **3,621,269,580.33 元**，约 36.21 亿元。\n"
        "3. 10,326,000,000 − 3,621,269,580.33 = 6,704,730,419.67 元 ≈ 67.05 亿元。"
    )

    def test_conclusion_segment_prefers_the_headline_line(self):
        self.assertTrue(score_eval.conclusion_segment(self.PLAIN_ANSWER).startswith("结论"))
        self.assertEqual(score_eval.conclusion_segment("营业总收入 4,585 亿元。"), "")

    def test_wrong_conclusion_does_not_pass_on_an_operand(self):
        report = [row("q29", self.GOLDEN_Q29["queries"][0]["question"], self.PLAIN_ANSWER)]
        result = score_eval.score_report(report, self.GOLDEN_Q29)
        self.assertEqual(result["numeric"]["wrong"], 1)
        self.assertEqual(result["numeric"]["correct"], 0)
        self.assertEqual(result["rows"][0]["number_scope"], "conclusion")

    def test_correct_conclusion_still_passes(self):
        answer = ("结论：中微公司2026年第三季度单季营业收入为 36.35 亿元。\n"
                  "1. 前三季度 10,326,148,534.85 元。\n2. 半年报 6,691,287,327.67 元。")
        report = [row("q29", self.GOLDEN_Q29["queries"][0]["question"], answer)]
        result = score_eval.score_report(report, self.GOLDEN_Q29)
        self.assertEqual(result["numeric"]["correct"], 1)

    def test_answer_without_conclusion_falls_back_to_full_text(self):
        golden = {"queries": [{
            "id": "a", "category": "fact", "question": "美的营收", "companies": ["美的集团"],
            "expected_period": "annual/2025", "must_refuse": False, "requires_calc": False,
            "gold_docs": ["美的集团：2025年度报告"],
            "gold_pages": {"美的集团：2025年度报告": [26]},
            "expected_numbers": [{"label": "营收", "value": 4585, "unit": "亿元", "rel_tol": 0.01}],
            "key_points": [],
        }]}
        answer = "营业总收入 4,585 亿元，归母净利润 439.5 亿元。"
        report = [row("a", "美的营收", answer,
                      evidences=[evidence("美的集团：2025年度报告", [26], "annual", 2025)])]
        result = score_eval.score_report(report, golden)
        self.assertEqual(result["rows"][0]["number_scope"], "full")
        self.assertEqual(result["numeric"]["correct"], 1)


class InlineCitationNumberTest(unittest.TestCase):
    """BC-013 (evaluator side): a citation between figure and unit is not a typo.

    The writer is required to cite every figure, and it does so inline:
    ``367,364,936[《…》p.2]千元``.  The unit no longer touched the number, so a
    *correct* q2 answer was scored ``wrong`` — the ruler punished compliance.
    """

    def test_inline_citation_is_stripped_before_parsing(self):
        text = "营业收入 367,364,936[《美的集团：2026年第三季度报告》p.2]千元。"
        numbers = score_eval.extract_numbers(score_eval.strip_inline_citations(text))
        self.assertEqual(len(numbers), 1)
        self.assertEqual(numbers[0]["kind"], "money")
        self.assertAlmostEqual(numbers[0]["base"], 3673.64936e8, places=0)

    def test_score_matches_yi_even_with_the_citation_wedged_in(self):
        golden = {"queries": [{
            "id": "q2", "category": "fact", "question": "美的前三季",
            "companies": ["美的集团"], "expected_period": "q3/2026",
            "must_refuse": False, "requires_calc": False,
            "gold_docs": ["美的集团：2026年第三季度报告"],
            "gold_pages": {"美的集团：2026年第三季度报告": [2]},
            "expected_numbers": [{"label": "营收", "value": 3673.65, "unit": "亿元",
                                  "rel_tol": 0.01}],
            "key_points": [],
        }]}
        answer = ("结论：营业收入为367,364,936[《美的集团：2026年第三季度报告》p.2]千元。")
        report = [row("q2", "美的前三季", answer,
                      evidences=[evidence("美的集团：2026年第三季度报告", [2], "q3", 2026)])]
        result = score_eval.score_report(report, golden)
        self.assertEqual(result["numeric"]["correct"], 1)
        # …and the citation is still checked against the untouched text.
        self.assertEqual(result["citation"]["total"], 1)
        self.assertEqual(result["citation"]["valid"], 1)

    def test_strip_does_not_merge_two_figures(self):
        text = "差 2,880.53 亿元 [《美的集团：2025年度报告》p.25]，净利 149.47 亿元。"
        numbers = score_eval.extract_numbers(score_eval.strip_inline_citations(text))
        self.assertEqual([n["unit"] for n in numbers], ["亿元", "亿元"])


class RefusalTierTest(unittest.TestCase):
    """BC-014 (evaluator side): a caveat inside a long answer is not a refusal.

    q21 compares Tencent and Alibaba's AI/cloud strategy and notes in passing
    that "腾讯未披露同类分部".  Keyword scanning read that as a refusal and
    charged a false refusal against *both* systems.
    """

    def setUp(self):
        self.golden = {"queries": [{
            "id": "q21", "category": "summary", "question": "腾讯和阿里AI战略差异",
            "companies": ["腾讯控股", "阿里巴巴"], "expected_period": None,
            "must_refuse": False, "requires_calc": False,
            "gold_docs": ["腾讯控股：2026年三季度业绩公布"],
            "gold_pages": {"腾讯控股：2026年三季度业绩公布": []},
            "expected_numbers": [], "key_points": [],
        }]}
        self.evidences = [evidence("腾讯控股：2026年三季度业绩公布", [6], "q3", 2026)]

    SUBSTANTIVE = (
        "**结论：** 两家公司都把AI与云作为重点，但战略重心不同：阿里强调全栈AI，"
        "腾讯强调把AI嵌入广告、内容推荐与企业服务。\n\n"
        "1. 阿里把云智能与平头哥合并为AI云与算力服务。\n"
        "2. 腾讯未披露类似的独立AI云分部，云服务增长主要受AI需求驱动。")

    def _score(self, answer):
        report = [row("q21", "腾讯和阿里AI战略差异", answer, evidences=self.evidences)]
        return score_eval.score_report(report, self.golden)

    def test_weak_mention_inside_a_long_answer_is_not_a_refusal(self):
        result = self._score(self.SUBSTANTIVE)
        self.assertEqual(result["refusal"]["false_refusal"], 0)
        self.assertEqual(result["rows"][0]["refusal_source"], "weak_mention")
        self.assertFalse(result["rows"][0]["refused"])

    def test_leading_refusal_is_strong(self):
        result = self._score("结论：现有语料未披露腾讯的AI分部收入，无法回答该问题。")
        self.assertEqual(result["rows"][0]["refusal_source"], "strong_text")
        self.assertTrue(result["rows"][0]["refused"])
        self.assertEqual(result["refusal"]["false_refusal"], 1)

    def test_plain_mode_cannot_claim_a_structural_flag(self):
        """Plain RAG has no structural signal, so its stored ``refused`` field
        must not override the text verdict — otherwise the tiering is bypassed
        for exactly one of the two systems."""
        plain = row("q21", "腾讯和阿里AI战略差异", self.SUBSTANTIVE,
                    refused=True, evidences=self.evidences)
        plain["mode"] = "plain_rag"
        result = score_eval.score_report([plain], self.golden)
        self.assertEqual(result["rows"][0]["refusal_source"], "weak_mention")
        self.assertEqual(result["refusal"]["false_refusal"], 0)

    def test_trap_answer_with_leading_refusal_stays_correct(self):
        trap_golden = {"queries": [{
            "id": "q34", "category": "trap_refusal", "question": "格力2026年报营收",
            "companies": ["格力电器"], "expected_period": None, "must_refuse": True,
            "requires_calc": False, "gold_docs": [], "gold_pages": {},
            "expected_numbers": [], "key_points": [],
        }]}
        answer = ("结论：现有语料未披露“格力电器2026年年度报告”的营业总收入，因此无法回答。\n"
                  "- 语料中没有《格力电器：2026年年度报告》。")
        result = score_eval.score_report([row("q34", "格力2026年报营收", answer)],
                                         trap_golden)
        self.assertEqual(result["refusal"]["correct"], 1)
        self.assertEqual(result["refusal"]["hallucinated"], 0)


class LedgerTest(unittest.TestCase):
    def test_resume_and_finalize(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "run.json"
            ledger = RunLedger(report)
            ledger.add({"question_id": "q1", "question": "a", "answer": "x"})
            ledger.add({"question_id": "q2", "question": "b", "answer": "y"})
            self.assertTrue(ledger.partial_path.exists())
            self.assertEqual(len(ledger), 2)

            resumed = RunLedger(report)
            self.assertIn("q1", resumed)
            self.assertIn("q2", resumed)
            resumed.add({"question_id": "q3", "question": "c", "answer": "z"})

            rows = resumed.collect(["q3", "q1", "q2"])
            self.assertEqual([r["question_id"] for r in rows], ["q3", "q1", "q2"])
            resumed.finalize(rows)
            saved = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 3)
            self.assertFalse(resumed.partial_path.exists())

    def test_question_key_falls_back_to_text(self):
        self.assertEqual(question_key({"id": "q7", "question": "x"}), "q7")
        self.assertEqual(question_key({"question": "  美的   2027 "}), "美的 2027")


class PlainRagTest(unittest.TestCase):
    def test_refusal_detection(self):
        self.assertTrue(looks_like_refusal("无法回答：现有语料未披露该数据。"))
        self.assertTrue(looks_like_refusal("该指标未披露，无法从现有证据计算。"))
        self.assertFalse(looks_like_refusal("美的集团 2025 年营业总收入为 4,585 亿元。"))


if __name__ == "__main__":
    unittest.main()
