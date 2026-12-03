"""Regression tests for the four defects found by the 6-question live sample.

Each class pins one bad case from ``docs/badcase_ledger.md`` and is written so it
**fails without the corresponding fix**:

* BC-006 — ``wants_calc`` ignored "减去/单季" wording, so q29 refused although
  the planner had already retrieved both operands.
* BC-007 — the writer emitted internal ids (``[E5 p.12]``) instead of document
  names, slipping past every deterministic citation check.
* BC-008 — the Alibaba dual-period announcement (九月底止季度 + 六个月中期) was
  labelled ``semi_annual`` only, so a natural-Q3 question dropped the only
  document that answers it; and q17's derived metric ("净利率") never expanded
  into the underlying line items, leaving the income-statement chunk unreachable.
* BC-009 — the calculator "solved" missing data with ``x - x`` (= 0), handing the
  writer a fake result it is instructed to trust.
"""
from __future__ import annotations

import unittest

from src.agent.nodes import (
    _distinct_periods, apply_research_scope, deterministic_issues,
    expand_derived_terms, has_self_cancellation, is_research_question,
    needs_quarter_table_hint, reconcile_calc_need, research_industry,
    research_slots, wants_calc, WRITER_SYSTEM,
)
from src.agent.state import EvidenceItem, SubQuery
from src.agent.tools import _period_match
from src.retrieval.periods import parse_period, parse_periods
from src.retrieval.tokenization import metadata_matches

Q29 = "用三季报累计数减去半年报数据，中微公司2026年第三季度单季营业收入是多少？"
Q17 = "美的集团和格力电器2026年第三季度单季净利率相差多少个百分点？"
Q1 = "格力电器2025年非经常性损益项目及金额合计是多少？"
ALIBABA_DUAL = ("阿里巴巴-W：2026年九月底止季度业绩及截至2026年9月30日止"
                "六个月中期业绩公告.pdf")


class CalcIntentTest(unittest.TestCase):
    """BC-006: explicit operations and cross-period derivation must ask for calc."""

    def test_subtraction_wording_triggers_calc(self):
        self.assertTrue(wants_calc(Q29))

    def test_single_period_fact_question_still_skips_calc(self):
        """BC-003 guard: "项目及金额合计" is one line item, not arithmetic."""
        self.assertFalse(wants_calc(Q1))

    def test_cross_period_is_detected_without_an_arithmetic_verb(self):
        self.assertEqual(set(_distinct_periods(Q29)), {"q3", "semi_annual"})
        # "半年报" contains "年报" — an interim question must not look annual.
        self.assertNotIn("annual", _distinct_periods("2026年半年报营业收入是多少？"))
        self.assertTrue(wants_calc("用半年报和三季报数据算中微单季收入是多少？"))

    def test_single_period_question_needs_no_calc(self):
        self.assertFalse(wants_calc("美的集团2026年前三季度营业收入是多少？"))

    def test_reconcile_overrides_the_model_and_keeps_sub_queries_in_sync(self):
        plan = {"intent": "fact", "needs_calc": False,
                "sub_queries": [{"query": "中微公司2026年第三季度单季营业收入",
                                 "company": "中微公司", "fiscal_year": 2026,
                                 "period_type": "q3"}]}
        out = reconcile_calc_need(plan, Q29)
        self.assertTrue(out["needs_calc"])
        self.assertTrue(out["sub_queries"][0]["needs_calc"])


class DerivedMetricExpansionTest(unittest.TestCase):
    """BC-008b: "净利率" never appears as a table row, so it must be expanded."""

    def test_margin_expands_into_line_items(self):
        query = expand_derived_terms(Q17, "美的集团 2026年第三季度 单季净利率")
        self.assertIn("营业收入", query)
        self.assertIn("净利润", query)

    def test_non_derived_question_is_left_alone(self):
        self.assertEqual(expand_derived_terms("美的营收是多少", "美的集团 营业收入"),
                         "美的集团 营业收入")

    def test_no_duplicate_terms(self):
        query = expand_derived_terms("毛利率", "美的 毛利率 营业收入")
        self.assertEqual(query.count("营业收入"), 1)

    def test_reconcile_rewrites_sub_query(self):
        plan = {"intent": "compare", "needs_calc": True,
                "sub_queries": [{"query": "美的集团 2026年第三季度 单季净利率",
                                 "company": "美的集团"}]}
        out = reconcile_calc_need(plan, Q17)
        self.assertIn("营业收入", out["sub_queries"][0]["query"])


class DualPeriodDocumentTest(unittest.TestCase):
    """BC-008a: one announcement can legitimately cover two fiscal periods."""

    def test_dual_document_lists_both_periods(self):
        periods = parse_periods(ALIBABA_DUAL, "filing")
        self.assertEqual(periods[0], "semi_annual")  # primary label is unchanged
        self.assertIn("q3", periods)

    def test_primary_label_unchanged_for_existing_behaviour(self):
        self.assertEqual(parse_period(ALIBABA_DUAL, "filing").fiscal_period, "semi_annual")

    def test_quarter_only_document_is_not_widened(self):
        self.assertEqual(parse_periods("美的集团：2026年第三季度报告.pdf", "filing"), ("q3",))

    def test_filter_accepts_the_dual_document_for_q3(self):
        record = {"metadata": {"source_file": f"internet/filings/阿里巴巴/{ALIBABA_DUAL}",
                               "companies": ["阿里巴巴"]}}
        self.assertTrue(metadata_matches(record, {"fiscal_period": "q3", "report_year": 2026}))
        self.assertTrue(metadata_matches(record, {"fiscal_period": "semi_annual"}))

    def test_filter_still_rejects_wrong_year(self):
        record = {"metadata": {"source_file": f"internet/filings/阿里巴巴/{ALIBABA_DUAL}"}}
        self.assertFalse(metadata_matches(record, {"fiscal_period": "q3", "report_year": 2025}))

    def test_single_period_document_is_not_matched_cross_period(self):
        record = {"metadata": {"source_file": "appliance/filings/美的集团/美的集团：2026年第三季度报告.pdf"}}
        self.assertTrue(metadata_matches(record, {"fiscal_period": "q3"}))
        self.assertFalse(metadata_matches(record, {"fiscal_period": "semi_annual"}))

    def test_evidence_period_match_accepts_the_dual_document(self):
        evidence = EvidenceItem(chunk_id="c1", source_doc=ALIBABA_DUAL.replace(".pdf", ""),
                                pages=[8], content="收入 271,519 百万元",
                                fiscal_period="semi_annual", report_year=2026)
        sub = SubQuery(query="阿里2026年第三季度收入", company="阿里巴巴",
                       fiscal_year=2026, period_type="q3")
        self.assertTrue(_period_match(sub, evidence))

    def test_evidence_period_match_still_flags_real_mismatch(self):
        evidence = EvidenceItem(chunk_id="c2", source_doc="美的集团：2025年度报告",
                                pages=[26], content="营业总收入 4,585 亿元",
                                fiscal_period="annual", report_year=2025)
        sub = SubQuery(query="美的2026年第三季度收入", company="美的集团",
                       fiscal_year=2026, period_type="q3")
        self.assertFalse(_period_match(sub, evidence))


class EvidenceIdCitationTest(unittest.TestCase):
    """BC-007: ``[E5 p.12]`` is not a citation anyone can verify."""

    def _evidence(self):
        return [EvidenceItem(chunk_id="c1", source_doc="美的集团：2026年第三季度报告",
                             pages=[2], content="营业收入 107,322,446 千元",
                             fiscal_period="q3", report_year=2026)]

    def test_internal_id_is_reported(self):
        answer = "季度报表未按产品披露毛利率 [E5 p.12]，未经审计 [E2 p.1,2]。"
        issues = deterministic_issues(answer, self._evidence(), [])
        self.assertTrue(any(issue.startswith("evidence_id_citation") for issue in issues), issues)

    def test_real_document_citation_passes(self):
        answer = "营业收入 107,322,446 千元 [美的集团：2026年第三季度报告 p.2]。"
        issues = deterministic_issues(answer, self._evidence(), [])
        self.assertEqual(issues, [])

    def test_writer_prompt_forbids_internal_ids(self):
        self.assertIn("E1 p.2", WRITER_SYSTEM)
        self.assertIn("禁止", WRITER_SYSTEM)


class ScientificNotationMoneyTest(unittest.TestCase):
    """BC-010: "1亿元=1e8元" is a conversion note, not a claim of "8元".

    The writer is told to state its conversion, so this phrasing is routine; the
    money regex read the tail of ``1e8元`` as a figure and failed a *correct*
    q29 answer in the critic.
    """

    def _evidence(self):
        return [EvidenceItem(chunk_id="c1", source_doc="中微公司：2026年第三季度报告",
                             pages=[11], content="营业总收入 10,326,148,534.85 元",
                             fiscal_period="q3", report_year=2026)]

    def test_conversion_note_is_not_flagged(self):
        answer = ("单季营业总收入 36.35 亿元 [中微公司：2026年第三季度报告 p.11]，"
                  "已按 1亿元=1e8元 换算。")
        issues = deterministic_issues(answer, self._evidence(), [{"result": 36.35}])
        self.assertEqual(issues, [])

    def test_untraceable_amount_still_flagged(self):
        answer = "单季营业总收入 99.99 亿元 [中微公司：2026年第三季度报告 p.11]。"
        issues = deterministic_issues(answer, self._evidence(), [{"result": 36.35}])
        self.assertTrue(any(issue.startswith("money_not_traceable") for issue in issues), issues)


class CalcNoopTest(unittest.TestCase):
    """BC-009: ``x - x`` is a fake result, not a calculation."""
    def test_self_subtraction_is_detected(self):
        self.assertTrue(has_self_cancellation(
            "gree_npm = 10.84\nresult = round(gree_npm - gree_npm, 4)"))

    def test_self_division_is_detected(self):
        self.assertTrue(has_self_cancellation("result = rev / rev"))

    def test_real_difference_is_fine(self):
        self.assertFalse(has_self_cancellation(
            "revenue_diff = 4585 - 1704.47\nresult = round(revenue_diff, 2)"))

    def test_swapped_operands_are_not_self_cancellation(self):
        # a - b is legitimate even though both sides are the same *kind* of term.
        self.assertFalse(has_self_cancellation("result = midea_npm - gree_npm"))


class ResearchRoutingTest(unittest.TestCase):
    """BC-013: a research-report question is not a dated filing.

    q24 asked about "四份汽车行业研报对2026年的判断"; the planner dutifully set
    ``fiscal_year=2026, period_type=annual`` (the question does say 2026) and the
    period filter removed every research report, leaving the one annual report
    tagged 2026 as the only candidate.
    """

    Q24 = "四份汽车行业研报对2026年行业景气与出海、智能化的判断是什么？"
    Q22 = "三份半导体设备行业研报的核心观点有哪些异同？"

    def test_research_question_is_recognised(self):
        self.assertTrue(is_research_question(self.Q24))
        self.assertTrue(is_research_question(self.Q22))
        self.assertTrue(is_research_question("三份家电行业研报的核心观点有哪些？"))

    def test_filing_question_is_not_research(self):
        # "年报" is the decisive signal even though 报告 appears in the wording.
        self.assertFalse(is_research_question("美的集团2025年年报披露的核心业务结构如何？"))
        self.assertFalse(is_research_question("格力电器2025年非经常性损益项目及金额合计是多少？"))

    def test_scope_drops_period_and_pins_doc_type(self):
        plan = {"intent": "summary", "needs_calc": False,
                "sub_queries": [{"query": "汽车行业研报 2026年 行业景气",
                                 "company": None, "fiscal_year": 2026,
                                 "period_type": "annual", "needs_calc": False},
                                {"query": "汽车行业研报 2026年 出海",
                                 "company": None, "fiscal_year": 2026,
                                 "period_type": "annual", "needs_calc": False}]}
        scoped = apply_research_scope(plan, self.Q24)
        for item in scoped["sub_queries"]:
            self.assertEqual(item["doc_type"], "research")
            self.assertIsNone(item["fiscal_year"])
            self.assertIsNone(item["period_type"])
            self.assertEqual(item["industry"], "auto")
        # The filters the retriever will actually use must carry no period.
        sq = SubQuery.model_validate(scoped["sub_queries"][0])
        self.assertEqual(sq.filters(), {"doc_type": "research", "industry": ["auto"]})

    def test_filing_plan_is_left_alone(self):
        plan = {"intent": "fact", "needs_calc": False,
                "sub_queries": [{"query": "美的集团2025年营业收入", "company": "美的集团",
                                 "fiscal_year": 2025, "period_type": "annual"}]}
        self.assertEqual(apply_research_scope(plan, "美的集团2025年年报营业收入是多少？"), plan)

    def test_industry_bucket_mapping(self):
        self.assertEqual(research_industry(self.Q22), "semi")
        self.assertEqual(research_industry(self.Q24), "auto")
        self.assertEqual(research_industry("三份家电行业研报的核心观点有哪些？"), "appliance")
        self.assertIsNone(research_industry("三份行业研报的观点有何异同？"))

    def test_five_slots_already_hold_five_documents(self):
        # diversify_by_doc round-robins, so 3–4 reports fit at k=5; only a sixth
        # document needs a bigger budget.
        self.assertEqual(research_slots(self.Q22), 0)
        self.assertEqual(research_slots(self.Q24), 0)
        self.assertEqual(research_slots("六份汽车行业研报的观点分别是什么？"), 1)
        self.assertEqual(research_slots("美的集团2025年营业收入是多少？"), 0)


class NegatedDocumentMentionTest(unittest.TestCase):
    """BC-014: "语料中没有《…》" denies the document, it does not cite it."""

    def _evidence(self):
        return [EvidenceItem(chunk_id="c1", source_doc="格力电器：2026年三季度报告",
                             pages=[6], content="营业总收入 126,544,452,738.20 元",
                             fiscal_period="q3", report_year=2026)]

    def test_negated_mention_is_not_a_citation(self):
        answer = ("结论：现有语料未披露2026年年度报告数据，无法回答。\n"
                  "- 语料中没有《格力电器：2026年年度报告》，仅有2026年半年度报告与三季度报告。")
        issues = deterministic_issues(answer, self._evidence(), [])
        self.assertFalse([i for i in issues if i.startswith("cited_doc_not_in_evidence")], issues)

    def test_bracketed_hallucination_is_still_caught(self):
        answer = "营业总收入为 9,999 亿元 [《不存在的报告》 p.1]。"
        issues = deterministic_issues(answer, self._evidence(), [])
        self.assertTrue(any(i.startswith("cited_doc_not_in_evidence") for i in issues), issues)

    def test_non_negated_mention_is_still_caught(self):
        answer = "相关口径见《格力电器：2027年年度报告》。"
        issues = deterministic_issues(answer, self._evidence(), [])
        self.assertTrue(any(i.startswith("cited_doc_not_in_evidence") for i in issues), issues)

    def test_negation_far_away_does_not_excuse_the_mention(self):
        answer = "没有疑问，《格力电器：2027年年度报告》披露了该数据。"
        issues = deterministic_issues(answer, self._evidence(), [])
        self.assertTrue(any(i.startswith("cited_doc_not_in_evidence") for i in issues), issues)


class QuarterTableHintTest(unittest.TestCase):
    """BC-015: a single-quarter question must reach the "本报告期" column.

    q14's 长安 sub-query filled every slot with the page-8 cumulative income
    statement; the 362.50 亿元 quarterly figure sits in the page-1 主要会计数据
    table, which the query never described.
    """

    Q14 = "理想汽车和长安汽车2026年第三季度营业收入相差多少亿元？谁更高？"

    def test_single_quarter_question_gets_the_hint(self):
        self.assertTrue(needs_quarter_table_hint(self.Q14))
        query = expand_derived_terms(self.Q14, "长安汽车2026年第三季度营业收入")
        self.assertIn("本报告期", query)
        self.assertIn("主要会计数据", query)

    def test_cross_period_subtraction_is_exempt(self):
        # q29 wants the cumulative tables on purpose; the hint would pull the
        # pre-computed single-quarter column and remove the arithmetic.
        self.assertFalse(needs_quarter_table_hint(Q29))
        self.assertNotIn("本报告期", expand_derived_terms(Q29, "中微公司2026年三季度营业收入"))

    def test_nine_month_question_is_not_a_single_quarter(self):
        q2 = "美的集团2026年前三季度营业收入和归属于上市公司股东的净利润是多少？"
        self.assertFalse(needs_quarter_table_hint(q2))
        self.assertNotIn("本报告期", expand_derived_terms(q2, "美的集团2026年前三季度营业收入"))

    def test_quarter_hint_only_touches_revenue_and_profit_questions(self):
        self.assertFalse(needs_quarter_table_hint("长安汽车2026年第三季度员工人数是多少？"))


if __name__ == "__main__":
    unittest.main()
