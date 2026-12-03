"""Agent MVP tests: calculator sandbox, JSON tolerance and full graph flow.

The graph is exercised with a scripted fake LLM and a stub retriever, so these
tests are hermetic (no API key, no index on disk) and assert *flow*: which
nodes ran, how many times, and whether the critic's retry budget converges.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from src.agent.context_manager import (
    DEFAULT_TOTAL_BUDGET, build_context, trim_text,
)
from src.agent.graph import build_agent_graph, company_vocabulary, run_agent
from src.agent.nodes import (
    coerce_plan, detect_period_type, deterministic_issues, fallback_plan,
    has_real_arithmetic, reconcile_calc_need, wants_calc,
)
from src.agent.state import EvidenceItem, SubQuery
from src.agent.tools import (
    DEFAULT_MAX_TOKENS, ChatClient, LLMFormatError, extract_json, run_python_calc,
    search_financial_docs,
)


def make_hit(*, doc="美的集团：2025年度报告", pages=(25,), text="营业总收入 409,690,000 千元",
             unit="千元", report_year=2025, fiscal_period="annual", company="美的集团",
             chunk_id="c1", parent_id=None, score=0.5):
    return {
        "chunk_id": chunk_id,
        "parent_id": parent_id,
        "chunk_type": "table",
        "doc_id": f"doc:{doc}",
        "text": text,
        "source_pages": list(pages),
        "score": score,
        "metadata": {
            "source_file": f"appliance/filings/{company}/{doc}.pdf",
            "companies": [company],
            "unit": unit,
            "section_path": "主要会计数据",
            "report_year": report_year,
            "fiscal_period": fiscal_period,
        },
        "parent": {"text": f"表名：主要会计数据\n单位：{unit}\n{text}",
                   "unit": unit, "source_pages": list(pages)},
    }


class StubRetriever:
    """Minimal HybridRetriever look-alike, optionally period-aware."""

    def __init__(self, hits=None, by_query=None, companies=("美的集团", "格力电器"),
                 mode="hybrid", fail_modes=()):
        self.hits = list(hits or [])
        self.by_query = by_query or {}
        self.calls = []
        self.mode = mode
        self.fail_modes = set(fail_modes)
        self.chunks = [{"metadata": {"companies": [c]}} for c in companies]

    def search(self, query, top_k=5, filters=None, **kwargs):
        if self.mode in self.fail_modes:
            raise RuntimeError("Error code: 402 - account balance is insufficient")
        self.calls.append({"query": query, "top_k": top_k, "filters": filters})
        if filters and filters.get("report_year"):
            year = filters["report_year"]
            candidates = self.by_query.get(query, self.hits)
            if not any(h["metadata"].get("report_year") == year for h in candidates):
                return []  # fail-closed, exactly like metadata_matches
            return [h for h in candidates if h["metadata"].get("report_year") == year][:top_k]
        return self.by_query.get(query, self.hits)[:top_k]


class ScriptedLLM:
    """Fake LLM: pops queued JSON objects and plain-text replies in call order."""

    available = True
    model = "scripted"

    def __init__(self, json_replies=None, text_replies=None):
        self.json_replies = list(json_replies or [])
        self.text_replies = list(text_replies or [])
        self.json_calls = []
        self.text_calls = []

    def complete_json(self, messages, retries=1, max_tokens=None, temperature=None):
        self.json_calls.append(messages)
        if not self.json_replies:
            raise LLMFormatError("no scripted JSON reply left")
        reply = self.json_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def complete(self, messages, **kwargs):
        self.text_calls.append(messages)
        if not self.text_replies:
            raise LLMFormatError("no scripted text reply left")
        reply = self.text_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class CalcSandboxTest(unittest.TestCase):
    def test_arithmetic_and_unit_conversion(self):
        result = run_python_calc("(12345678 * 1000) / 1e8")
        self.assertIsNone(result.error)
        self.assertAlmostEqual(result.result, 123.45678, places=6)

    def test_named_variables_and_round(self):
        code = ("midea = 409690000 * 1000\n"
                "gree = 190000000 * 1000\n"
                "result = round((midea - gree) / 1e8, 2)")
        result = run_python_calc(code)
        self.assertIsNone(result.error)
        self.assertAlmostEqual(result.result, 2196.9, places=6)
        self.assertIn("midea =", result.stdout)

    def test_whitelisted_functions(self):
        result = run_python_calc("result = sum([10, 20, 30]) + max(1, 2) + abs(-3)")
        self.assertIsNone(result.error)
        self.assertEqual(result.result, 65)

    def test_multiple_named_results_are_preserved(self):
        code = ("midea_rev = 4585\n"
                "gree_rev = 170447058533.57 / 1e8\n"
                "midea_np = 439.5\n"
                "gree_np = 29003103411.66 / 1e8\n"
                "revenue_diff = midea_rev - gree_rev\n"
                "profit_diff = midea_np - gree_np\n"
                "result = revenue_diff")
        result = run_python_calc(code)
        self.assertIsNone(result.error)
        self.assertAlmostEqual(result.values["revenue_diff"], 2880.53, places=2)
        self.assertAlmostEqual(result.values["profit_diff"], 149.47, places=2)
        self.assertAlmostEqual(result.result, 2880.53, places=2)

    def test_rejects_import(self):
        result = run_python_calc("__import__('os').system('dir')")
        self.assertIsNotNone(result.error)
        self.assertIn("allowed", result.error)

    def test_rejects_open(self):
        result = run_python_calc("open('secret.txt').read()")
        self.assertIsNotNone(result.error)

    def test_rejects_attribute_access(self):
        result = run_python_calc("result = ().__class__.__bases__")
        self.assertIsNotNone(result.error)
        self.assertIn("Attribute", result.error)

    def test_rejects_comprehension_and_loop(self):
        for code in ("[x for x in range(3)]", "while True: pass", "for i in [1]: pass"):
            result = run_python_calc(code)
            self.assertIsNotNone(result.error, code)

    def test_rejects_string_literal(self):
        result = run_python_calc("result = 'hello'")
        self.assertIsNotNone(result.error)

    def test_rejects_pow_bomb(self):
        result = run_python_calc("result = 9 ** 999")
        self.assertIsNotNone(result.error)
        self.assertIn("exponent", result.error)

    def test_division_by_zero_is_reported_not_raised(self):
        result = run_python_calc("result = 1 / 0")
        self.assertIsNotNone(result.error)
        self.assertIn("division by zero", result.error)

    def test_syntax_error_is_reported(self):
        result = run_python_calc("result = (1 +")
        self.assertIsNotNone(result.error)


class JsonToleranceTest(unittest.TestCase):
    def test_bare_object(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_block(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_prose_with_embedded_object(self):
        self.assertEqual(extract_json('好的，计划如下：{"a": 1} 完毕'), {"a": 1})

    def test_invalid_raises(self):
        with self.assertRaises(LLMFormatError):
            extract_json("没有 JSON")

    def test_empty_raises(self):
        with self.assertRaises(LLMFormatError):
            extract_json("   ")

    def test_complete_json_repairs_once(self):
        client = ChatClient(api_key="test-key")
        replies = iter(["这不是 JSON", '{"ok": true}'])
        client.complete = lambda *args, **kwargs: next(replies)  # type: ignore[assignment]
        self.assertEqual(client.complete_json([{"role": "user", "content": "hi"}]), {"ok": True})

    def test_complete_json_gives_up_loudly(self):
        client = ChatClient(api_key="test-key")
        client.complete = lambda *args, **kwargs: "依然不是 JSON"  # type: ignore[assignment]
        with self.assertRaises(LLMFormatError):
            client.complete_json([{"role": "user", "content": "hi"}], retries=1)


class PlanTest(unittest.TestCase):
    VOCAB = ["美的集团", "格力电器"]

    def test_coerce_normalises_company_and_period(self):
        plan = coerce_plan({
            "intent": "compare",
            "needs_calc": True,
            "sub_queries": [
                {"query": "美的 2025 营收", "company": "美的", "fiscal_year": "2025",
                 "period_type": "ANNUAL"},
                {"query": "格力 2025 营收", "company": "格力电器", "fiscal_year": 2025},
            ],
        }, "对比美的和格力2025年营收", self.VOCAB)
        self.assertEqual(plan["intent"], "compare")
        self.assertTrue(plan["needs_calc"])
        self.assertEqual(plan["sub_queries"][0]["company"], "美的集团")
        self.assertEqual(plan["sub_queries"][0]["period_type"], "annual")

    def test_coerce_rejects_empty_plan(self):
        with self.assertRaises(LLMFormatError):
            coerce_plan({"intent": "fact", "sub_queries": []}, "问题", self.VOCAB)

    def test_fallback_plan_splits_compare_question(self):
        plan = fallback_plan("对比美的集团和格力电器2025年的营业收入与归母净利润，谁更高？",
                             self.VOCAB)
        self.assertEqual(plan["intent"], "compare")
        self.assertEqual(len(plan["sub_queries"]), 2)
        self.assertEqual({s["company"] for s in plan["sub_queries"]}, {"美的集团", "格力电器"})
        self.assertEqual(plan["sub_queries"][0]["fiscal_year"], 2025)
        self.assertEqual(plan["sub_queries"][0]["period_type"], "annual")

    def test_fallback_plan_detects_quarter(self):
        plan = fallback_plan("美的集团2026年前三季度营业收入是多少？", self.VOCAB)
        self.assertEqual(plan["sub_queries"][0]["period_type"], "q3")
        self.assertEqual(plan["sub_queries"][0]["fiscal_year"], 2026)

    def test_sub_query_filters_drop_period(self):
        sq = SubQuery(query="q", company="美的集团", fiscal_year=2025, period_type="annual")
        self.assertEqual(sq.filters(), {"companies": ["美的集团"], "report_year": 2025,
                                        "fiscal_period": ["annual"]})
        self.assertEqual(sq.filters(drop_period=True), {"companies": ["美的集团"]})


class SearchToolTest(unittest.TestCase):
    def test_normalises_evidence_and_unit(self):
        retriever = StubRetriever(hits=[make_hit()])
        items = search_financial_docs(
            SubQuery(query="美的营收", company="美的集团", fiscal_year=2025,
                     period_type="annual"), retriever, top_k=3)
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item.source_doc, "美的集团：2025年度报告")
        self.assertEqual(item.pages, [25])
        self.assertEqual(item.unit, "千元")
        self.assertEqual(item.report_year, 2025)
        self.assertTrue(item.period_match)

    def test_relaxed_search_flags_period_mismatch(self):
        retriever = StubRetriever(hits=[make_hit(report_year=2026, fiscal_period="q3",
                                                 doc="美的集团：2026年第三季度报告")])
        items = search_financial_docs(
            SubQuery(query="美的2027Q1", company="美的集团", fiscal_year=2027),
            retriever, top_k=3, relax_period=True)
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0].relaxed)
        self.assertFalse(items[0].period_match)


class ChatClientEmptyReplyTest(unittest.TestCase):
    """Reasoning models sometimes burn the whole ``max_tokens`` on CoT."""

    @staticmethod
    def _client(responses):
        client = ChatClient(api_key="test-key", model="deepseek-flash")
        fake = _FakeCompletions(responses)
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
        return client, fake

    @mock.patch("src.agent.tools.time.sleep", lambda *_: None)
    def test_truncated_reasoning_retries_with_bigger_budget(self):
        client, fake = self._client([
            _FakeResponse("", "length", reasoning="思考" * 200),
            _FakeResponse("答案", "stop"),
        ])
        answer = client.complete([{"role": "user", "content": "hi"}], max_tokens=600)
        self.assertEqual(answer, "答案")
        self.assertEqual(fake.kwargs[0]["max_tokens"], 600)
        self.assertGreater(fake.kwargs[1]["max_tokens"], 600)
        self.assertEqual(client.last_meta["finish_reason"], "stop")
        self.assertEqual(client.last_meta["reasoning_tokens"], 80)

    @mock.patch("src.agent.tools.time.sleep", lambda *_: None)
    def test_persistent_empty_reply_reports_diagnostics(self):
        client, fake = self._client([
            _FakeResponse("", "length", reasoning="x" * 50),
            _FakeResponse("", "length", reasoning="x" * 50),
            _FakeResponse("", "length", reasoning="x" * 50),
        ])
        with self.assertRaises(LLMFormatError) as ctx:
            client.complete([{"role": "user", "content": "hi"}], max_tokens=600)
        message = str(ctx.exception)
        for token in ("finish_reason", "length", "reasoning_tokens", "completion_tokens"):
            self.assertIn(token, message)
        self.assertEqual(len(fake.kwargs), 3)
        budgets = [call["max_tokens"] for call in fake.kwargs]
        self.assertEqual(budgets, sorted(budgets))

    @mock.patch("src.agent.tools.time.sleep", lambda *_: None)
    def test_default_budget_is_large_enough_for_reasoning(self):
        client, fake = self._client([_FakeResponse("ok", "stop")])
        client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(fake.kwargs[0]["max_tokens"], DEFAULT_MAX_TOKENS)
        self.assertGreaterEqual(DEFAULT_MAX_TOKENS, 2048)


class ContextBudgetTest(unittest.TestCase):
    @staticmethod
    def _evidence(index, company, text, pages=None):
        return EvidenceItem(chunk_id=f"c{index}", source_doc=f"{company}：2025年度报告",
                            pages=list(pages or [index]), content=text, unit="千元",
                            company=company, evidence_id=f"E{index}")

    def test_total_budget_is_respected(self):
        text = "营业收入 123,456 千元\n" * 150
        evidences = [self._evidence(i, "美的集团", text) for i in range(1, 11)]
        _, stats = build_context(evidences, total_budget=6000)
        self.assertLessEqual(stats["total_chars"], 6000)
        self.assertEqual(stats["evidences"], 10)
        self.assertTrue(stats["truncated"])

    def test_budget_is_balanced_across_companies(self):
        text = "营业收入 123,456 千元\n" * 200
        evidences = []
        for company in ("美的集团", "格力电器"):
            evidences += [self._evidence(i, company, text) for i in range(1, 5)]
        _, stats = build_context(evidences, total_budget=8000)
        midea = stats["groups"]["美的集团"]
        gree = stats["groups"]["格力电器"]
        self.assertGreater(midea, 0)
        self.assertGreater(gree, 0)
        self.assertLessEqual(abs(midea - gree), 120)

    def test_truncation_keeps_number_and_unit_lines(self):
        text = ("单位：千元\n表名：主要会计数据\n项目 | 2025年\n"
                + "本集團持續推動全球化布局與數字化變革。\n" * 40
                + "營業總收入 | 4,585,000,000\n")
        limited = trim_text(text, 260)
        self.assertLessEqual(len(limited), 260)
        self.assertIn("单位：千元", limited)
        self.assertIn("4,585,000,000", limited)

    def test_single_long_paragraph_falls_back_to_head_slice(self):
        limited = trim_text("國" * 500, 120)
        self.assertEqual(len(limited), 120)

    def test_default_budget_constant(self):
        self.assertGreaterEqual(DEFAULT_TOTAL_BUDGET, 16000)


class PeriodMappingTest(unittest.TestCase):
    VOCAB = ["美的集团", "格力电器"]

    def test_chinese_period_phrases(self):
        cases = {
            "2026年前三季度": "q3",
            "2026年三季报": "q3",
            "2026年第三季度报告": "q3",
            "2026年上半年": "semi_annual",
            "2026年中报": "semi_annual",
            "2026年半年度报告": "semi_annual",
            "2026年一季度": "q1",
            "2026年一季报": "q1",
            "2025年年报": "annual",
            "2025年全年": "annual",
            "2025年度": "annual",
            "2026 Q3": "q3",
            "2026 H1": "semi_annual",
        }
        for text, expected in cases.items():
            self.assertEqual(detect_period_type(text), expected, text)

    def test_coerce_fills_missing_period_from_question(self):
        plan = coerce_plan({
            "intent": "fact", "needs_calc": False,
            "sub_queries": [{"query": "美的集团2026年前三季度营业收入",
                             "company": "美的集团", "fiscal_year": 2026,
                             "period_type": None}],
        }, "美的集团2026年前三季度营业收入和归母净利润是多少？", self.VOCAB)
        self.assertEqual(plan["sub_queries"][0]["period_type"], "q3")
        self.assertEqual(plan["sub_queries"][0]["fiscal_year"], 2026)

    def test_coerce_fills_period_from_sub_query_text(self):
        plan = coerce_plan({
            "intent": "fact", "needs_calc": False,
            "sub_queries": [{"query": "美的集团2026年中报营业收入",
                             "company": "美的集团", "period_type": None}],
        }, "美的集团营业收入是多少？", self.VOCAB)
        self.assertEqual(plan["sub_queries"][0]["period_type"], "semi_annual")

    def test_fallback_maps_half_year(self):
        plan = fallback_plan("美的集团2026年中报营业收入是多少？", self.VOCAB)
        self.assertEqual(plan["sub_queries"][0]["period_type"], "semi_annual")


class CalcGateTest(unittest.TestCase):
    def test_line_item_question_does_not_need_calc(self):
        question = "格力电器2025年非经常性损益项目及金额合计是多少？"
        self.assertFalse(wants_calc(question))
        plan = reconcile_calc_need({
            "intent": "fact", "needs_calc": True,
            "sub_queries": [{"query": question, "needs_calc": True}],
        }, question)
        self.assertFalse(plan["needs_calc"])
        self.assertFalse(plan["sub_queries"][0]["needs_calc"])

    def test_compare_question_keeps_calc(self):
        question = "对比美的集团和格力电器2025年的营业收入与归母净利润，谁更高？"
        self.assertTrue(wants_calc(question))
        plan = reconcile_calc_need({
            "intent": "compare", "needs_calc": False,
            "sub_queries": [{"query": "美的", "needs_calc": False},
                            {"query": "格力", "needs_calc": False}],
        }, question)
        self.assertTrue(plan["needs_calc"])
        self.assertTrue(all(item["needs_calc"] for item in plan["sub_queries"]))

    def test_constant_echo_is_not_arithmetic(self):
        self.assertFalse(has_real_arithmetic("result = 1296810974.72"))
        self.assertTrue(has_real_arithmetic("result = 1296810974.72 / 1e8"))


class _FakeUsage:
    def __init__(self, prompt=10, completion=100, reasoning=80):
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.completion_tokens_details = SimpleNamespace(reasoning_tokens=reasoning)


class _FakeMessage:
    def __init__(self, content, reasoning=""):
        self.content = content
        self.reasoning_content = reasoning
        self.refusal = None


class _FakeChoice:
    def __init__(self, message, finish_reason):
        self.message = message
        self.finish_reason = finish_reason


class _FakeResponse:
    def __init__(self, content, finish_reason, reasoning=""):
        self.choices = [_FakeChoice(_FakeMessage(content, reasoning), finish_reason)]
        self.usage = _FakeUsage()


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.kwargs = []

    def create(self, **kwargs):
        self.kwargs.append(kwargs)
        return self._responses.pop(0)


class AgentGraphTest(unittest.TestCase):
    def _graph(self, llm, retriever):
        return build_agent_graph(retriever, llm, top_k=3)

    def test_straight_through_fact_question(self):
        retriever = StubRetriever(hits=[make_hit()])
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "fact", "needs_calc": False,
                 "sub_queries": [{"query": "美的集团2025年营业总收入", "company": "美的集团",
                                  "fiscal_year": 2025, "period_type": "annual"}]},
                {"passed": True, "issues": [], "action": "finish"},
            ],
            text_replies=["美的集团2025年营业总收入为 4,096.9 亿元"
                          " [美的集团：2025年度报告 p.25]。"],
        )
        result = run_agent("美的集团2025年营业总收入是多少？", graph=self._graph(llm, retriever))
        self.assertFalse(result["refused"])
        self.assertTrue(result["loop_status"]["passed"])
        self.assertEqual(len(result["evidences"]), 1)
        self.assertEqual(result["calc_results"], [])
        nodes = [event["node"] for event in result["trace"]]
        self.assertEqual(nodes, ["planner", "retriever", "writer", "critic"])

    def test_calculator_runs_when_planner_requests_math(self):
        midea = make_hit(doc="美的集团：2025年度报告", pages=(25,),
                         text="营业总收入 409,690,000 千元", company="美的集团")
        gree = make_hit(doc="格力电器：2025年年度报告", pages=(7,),
                        text="营业总收入 190,000,000 千元", company="格力电器",
                        chunk_id="c2")
        retriever = StubRetriever(hits=[midea, gree])
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "compare", "needs_calc": True,
                 "sub_queries": [
                     {"query": "美的集团2025年营业总收入", "company": "美的集团",
                      "fiscal_year": 2025, "period_type": "annual", "needs_calc": True},
                     {"query": "格力电器2025年营业总收入", "company": "格力电器",
                      "fiscal_year": 2025, "period_type": "annual", "needs_calc": True},
                 ]},
                {"code": "m = 409690000 * 1000\ng = 190000000 * 1000\n"
                         "result = (m - g) / 1e8", "explain": "换算成元后求差"},
                {"passed": True, "issues": [], "action": "finish"},
            ],
            text_replies=["按同一量级换算后，美的营业总收入比格力高 2,196.9 亿元"
                          " [美的集团：2025年度报告 p.25][格力电器：2025年年度报告 p.7]。"],
        )
        result = run_agent("对比美的集团和格力电器2025年营业收入，美的比格力高多少？",
                           graph=self._graph(llm, retriever))
        self.assertEqual(len(result["calc_results"]), 1)
        # 差额 219,690,000 千元 = 2,196.9 亿元；沙盒保留计算结果，量级由代码显式换算
        self.assertAlmostEqual(result["calc_results"][0]["result"], 2196.9, places=2)
        nodes = [event["node"] for event in result["trace"]]
        self.assertEqual(nodes, ["planner", "retriever", "calculator", "writer", "critic"])
        self.assertTrue(result["loop_status"]["passed"])

    def test_critic_retry_writes_once_then_forces_finish(self):
        retriever = StubRetriever(hits=[make_hit()])
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "fact", "needs_calc": False,
                 "sub_queries": [{"query": "美的集团2025年营业总收入", "company": "美的集团",
                                  "fiscal_year": 2025, "period_type": "annual"}]},
                {"passed": False, "issues": ["数字与证据不一致"], "action": "retry_write"},
            ],
            text_replies=[
                "美的集团2025年营业总收入为 5,000 亿元 [美的集团：2025年度报告 p.25]。",
                "美的集团2025年营业总收入为 4,096.9 亿元 [美的集团：2025年度报告 p.25]。",
            ],
        )
        result = run_agent("美的集团2025年营业总收入是多少？", graph=self._graph(llm, retriever))
        writers = [event for event in result["trace"] if event["node"] == "writer"]
        self.assertEqual(len(writers), 2)
        self.assertEqual(result["loop_status"]["retry_count"], 1)
        self.assertTrue(result["loop_status"]["forced_finish"])
        self.assertIn("4,096.9", result["answer"])

    def test_empty_evidence_refuses_without_calling_writer(self):
        retriever = StubRetriever(hits=[])
        llm = ScriptedLLM(
            json_replies=[{"intent": "fact", "needs_calc": False,
                           "sub_queries": [{"query": "美的集团2027年一季度净利润",
                                            "company": "美的集团", "fiscal_year": 2027,
                                            "period_type": "q1"}]}],
            text_replies=[],
        )
        result = run_agent("美的集团2027年一季度净利润是多少？", graph=self._graph(llm, retriever))
        self.assertTrue(result["refused"])
        self.assertIn("无法回答", result["answer"])
        self.assertEqual(result["evidences"], [])
        self.assertEqual(llm.text_calls, [])
        self.assertTrue(result["loop_status"]["passed"])

    def test_period_mismatch_evidence_is_refused(self):
        retriever = StubRetriever(hits=[
            make_hit(doc="美的集团：2026年第三季度报告", report_year=2026,
                     fiscal_period="q3", pages=(2,), text="营业收入 100,000 千元"),
        ])
        llm = ScriptedLLM(
            json_replies=[{"intent": "fact", "needs_calc": False,
                           "sub_queries": [{"query": "美的集团2027年一季度净利润",
                                            "company": "美的集团", "fiscal_year": 2027,
                                            "period_type": "q1"}]}],
            text_replies=[],
        )
        result = run_agent("美的集团2027年一季度净利润是多少？", graph=self._graph(llm, retriever))
        self.assertTrue(result["refused"])
        self.assertIn("报告期", result["answer"])
        retriever_events = [e for e in result["trace"] if e["node"] == "retriever"]
        self.assertIn("relaxed_period", retriever_events[0]["detail"])

    def test_critic_can_send_run_back_to_retriever(self):
        retriever = StubRetriever(hits=[make_hit()])
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "fact", "needs_calc": False,
                 "sub_queries": [{"query": "美的集团2025年营业总收入", "company": "美的集团",
                                  "fiscal_year": 2025, "period_type": "annual"}]},
            ],
            text_replies=[
                "美的集团2025年营业总收入见《格力电器2024年年度报告》"
                " [美的集团：2025年度报告 p.25]。",
                "美的集团2025年营业总收入为 4,096.9 亿元 [美的集团：2025年度报告 p.25]。",
            ],
        )
        result = run_agent("美的集团2025年营业总收入是多少？", graph=self._graph(llm, retriever))
        self.assertEqual(len(retriever.calls) >= 2, True)
        self.assertEqual(result["loop_status"]["retry_count"], 1)
        verdict = result["critic_verdict"]
        self.assertEqual(verdict["action"], "finish")
        self.assertTrue(result["loop_status"]["forced_finish"])

    def test_planner_null_period_is_filled_and_filtered(self):
        hit = make_hit(doc="美的集团：2026年第三季度报告", report_year=2026,
                       fiscal_period="q3", pages=(2,), text="营业收入 367,364,936 千元")
        retriever = StubRetriever(hits=[hit])
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "fact", "needs_calc": False,
                 "sub_queries": [{"query": "美的集团2026年前三季度营业收入",
                                  "company": "美的集团", "fiscal_year": 2026,
                                  "period_type": None}]},
                {"passed": True, "issues": [], "action": "finish"},
            ],
            text_replies=["美的集团2026年前三季度营业收入为 3,673.6 亿元"
                          " [美的集团：2026年第三季度报告 p.2]。"],
        )
        run_agent("美的集团2026年前三季度营业收入是多少？",
                  graph=self._graph(llm, retriever))
        self.assertEqual(retriever.calls[0]["filters"],
                         {"companies": ["美的集团"], "report_year": 2026,
                          "fiscal_period": ["q3"]})

    def test_calculator_rejects_constant_echo_and_retries(self):
        retriever = StubRetriever(hits=[make_hit()])
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "fact", "needs_calc": False,
                 "sub_queries": [{"query": "格力电器2025年非经常性损益折合多少亿元",
                                  "company": "格力电器", "fiscal_year": 2025,
                                  "period_type": "annual"}]},
                {"code": "result = 1296810974.72", "explain": "抄数"},
                {"code": "result = 1296810974.72 / 1e8", "explain": "换算成亿元"},
                {"passed": True, "issues": [], "action": "finish"},
            ],
            text_replies=["非经常性损益合计折合 12.97 亿元"
                          " [美的集团：2025年度报告 p.25]。"],
        )
        result = run_agent("格力电器2025年非经常性损益折合多少亿元？",
                           graph=self._graph(llm, retriever))
        self.assertEqual(len(result["calc_results"]), 1)
        self.assertIn("/", result["calc_results"][0]["code"])
        calculator = [e for e in result["trace"] if e["node"] == "calculator"]
        self.assertEqual(calculator[0]["action"], "ok")
        self.assertTrue(result["loop_status"]["passed"])

    def test_multi_metric_calc_reaches_writer_with_every_named_result(self):
        midea = make_hit(doc="美的集团：2025年度报告", pages=(15,),
                         text="营业总收入 4,585亿元 归母净利润 439.5亿元",
                         unit="亿元", company="美的集团")
        gree = make_hit(doc="格力电器：2025年年度报告", pages=(7,),
                        text="营业收入 170,447,058,533.57元 净利润 29,003,103,411.66元",
                        unit="元", company="格力电器", chunk_id="c2")
        retriever = StubRetriever(hits=[midea, gree])
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "compare", "needs_calc": True,
                 "sub_queries": [
                     {"query": "美的集团2025年营业收入与归母净利润", "company": "美的集团",
                      "fiscal_year": 2025, "period_type": "annual"},
                     {"query": "格力电器2025年营业收入与归母净利润", "company": "格力电器",
                      "fiscal_year": 2025, "period_type": "annual"},
                 ]},
                {"code": "midea_rev = 4585\n"
                         "gree_rev = 170447058533.57 / 1e8\n"
                         "midea_np = 439.5\n"
                         "gree_np = 29003103411.66 / 1e8\n"
                         "revenue_diff = midea_rev - gree_rev\n"
                         "profit_diff = midea_np - gree_np\n"
                         "result = round(revenue_diff, 2)"},
                {"passed": True, "issues": [], "action": "finish"},
            ],
            text_replies=["美的营收比格力高 2,880.53 亿元，归母净利润高 149.47 亿元"
                          " [美的集团：2025年度报告 p.15][格力电器：2025年年度报告 p.7]。"],
        )
        result = run_agent("对比美的集团和格力电器2025年营业收入与归母净利润，谁更高？",
                           graph=self._graph(llm, retriever))
        values = result["calc_results"][0]["values"]
        self.assertIn("revenue_diff", values)
        self.assertIn("profit_diff", values)
        writer_prompt = llm.text_calls[0][-1]["content"]
        self.assertIn("revenue_diff", writer_prompt)
        self.assertIn("profit_diff", writer_prompt)
        self.assertTrue(result["loop_status"]["passed"])

    def test_company_vocabulary_from_index(self):
        self.assertEqual(set(company_vocabulary(StubRetriever())), {"美的集团", "格力电器"})

    def test_dense_gateway_failure_degrades_to_bm25(self):
        retriever = StubRetriever(hits=[make_hit()], fail_modes={"hybrid"})
        llm = ScriptedLLM(
            json_replies=[
                {"intent": "fact", "needs_calc": False,
                 "sub_queries": [{"query": "美的集团2025年营业总收入", "company": "美的集团",
                                  "fiscal_year": 2025, "period_type": "annual"}]},
                {"passed": True, "issues": [], "action": "finish"},
            ],
            text_replies=["美的集团2025年营业总收入为 4,096.9 亿元"
                          " [美的集团：2025年度报告 p.25]。"],
        )
        result = run_agent("美的集团2025年营业总收入是多少？", graph=self._graph(llm, retriever))
        self.assertEqual(retriever.mode, "bm25")
        self.assertEqual(len(result["evidences"]), 1)
        retriever_events = [e for e in result["trace"] if e["node"] == "retriever"]
        self.assertEqual(retriever_events[0]["action"], "degraded")
        self.assertIn("fell back to bm25", retriever_events[0]["detail"])


class CriticDeterministicTest(unittest.TestCase):
    @staticmethod
    def _evidence(doc, pages, content="营业总收入 409,690,000 千元"):
        return EvidenceItem(chunk_id=f"{doc}:{pages}", source_doc=doc, pages=list(pages),
                            content=content, unit="千元")

    def test_citation_pages_are_unioned_per_document(self):
        evidences = [self._evidence("美的集团：2025年度报告", (25, 26)),
                     self._evidence("美的集团：2025年度报告", (68, 69))]
        issues = deterministic_issues(
            "营业总收入为 4,096.9 亿元 [美的集团：2025年度报告 p.25]。", evidences, [])
        self.assertEqual([i for i in issues if "cited_page" in i], [])

    def test_back_to_back_citations_are_attributed_to_the_nearest_doc(self):
        evidences = [self._evidence("美的集团：2025年度报告", (25,)),
                     self._evidence("格力电器：2025年年度报告", (7,))]
        answer = ("美的为 4,096.9 亿元 [美的集团：2025年度报告 p.25]，"
                  "格力为 1,900 亿元 [格力电器：2025年年度报告 p.7]。")
        issues = deterministic_issues(answer, evidences, [])
        self.assertEqual([i for i in issues if "cited_page" in i], [])

    def test_wrong_page_is_flagged(self):
        evidences = [self._evidence("美的集团：2025年度报告", (25,))]
        issues = deterministic_issues(
            "营收 4,096.9 亿元 [美的集团：2025年度报告 p.99]。", evidences, [])
        self.assertTrue(any("cited_page_not_in_evidence" in i for i in issues))

    def test_untraceable_money_is_flagged(self):
        evidences = [self._evidence("美的集团：2025年度报告", (25,))]
        issues = deterministic_issues(
            "营收 5,000 亿元 [美的集团：2025年度报告 p.25]。", evidences, [])
        self.assertTrue(any("money_not_traceable" in i for i in issues))


if __name__ == "__main__":
    unittest.main()
