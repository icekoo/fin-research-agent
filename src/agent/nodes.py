"""The five agent nodes: Planner → Retriever → Calculator → Writer → Critic.

Design rules kept deliberately boring:

* Every node is a pure-ish function of ``AgentState`` plus injected
  dependencies (``llm``, ``retriever``), so tests can drive the whole graph with
  a scripted fake instead of mocking HTTP.
* The LLM is only asked for *plans, code, prose and a verdict*.  Numbers never
  travel through free text unchecked: the calculator result and the evidence
  set are the only accepted sources of truth, and the critic re-checks citations
  and money figures against them deterministically before the LLM is consulted.
* Both LLM-shaped steps (planner, critic) have an explicit rule-based fallback.
  A malformed reply degrades loudly (trace event ``llm_fallback``) instead of
  becoming an empty plan.
"""
from __future__ import annotations

import ast
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.agent.context_manager import build_context, DEFAULT_TOTAL_BUDGET
from src.agent.state import (
    CriticVerdict, EvidenceItem, SubQuery,
)
from src.agent.tools import (
    ChatClient, LLMError, LLMFormatError, run_python_calc, search_financial_docs,
)

MAX_RETRIES = 1
# Reasoning models spend part of ``max_tokens`` on chain-of-thought, so these
# budgets are deliberately generous: too small a value yields an empty content
# with finish_reason="length" (see ChatClient.complete).
PLANNER_MAX_TOKENS = 1536
CALC_MAX_TOKENS = 2048
WRITER_MAX_TOKENS = 3072
CRITIC_MAX_TOKENS = 2048
CALC_CONTEXT_BUDGET = 12_000
WRITER_CONTEXT_BUDGET = 16_000
CRITIC_CONTEXT_BUDGET = 10_000

_CN_YEAR = re.compile(r"(?<!\d)(20\d{2})\s*(?:年|年度|财年|財政年度)")
# The lookbehind keeps scientific notation out: "1亿元=1e8元" must not be read
# as a claim that something equals "8元" (that false positive failed a correct
# q29 answer in the critic).
_MONEY = re.compile(r"(?<![\d.eE])(\d[\d,]*(?:\.\d+)?)\s*(亿元|万元|千元|百万元|元|亿|万)")
#: A unit *definition* ("1亿元 = 1e8 元") is not a data claim, so it must not be
#: checked against the evidence pool.
_UNIT_DEFINITION = re.compile(
    r"1\s*(?:亿元|万元|千元|百万元|亿|万|千)\s*(?:[=＝]|等于)\s*1\s*[eE]\s*\d+\s*元?")
_SCALE_HINTS = {"亿元": 1e8, "亿": 1e8, "万元": 1e4, "万": 1e4,
                "千元": 1e3, "百万元": 1e6, "元": 1.0}
_COMPARE_HINTS = ("对比", "比较", "谁更", "谁高", "vs", "VS", "相比", "差距")
_SUMMARY_HINTS = ("差异", "区别", "战略", "业务结构", "总结", "概括", "有哪些",
                  "如何", "展望", "业务构成")
_CALC_HINTS = ("相差", "差值", "差额", "差距", "高多少", "低多少", "多多少", "少多少",
               "谁更高", "谁更低", "谁更大", "谁更小", "哪个更高", "哪个更大", "哪个更多",
               "同比", "环比", "增长", "占比", "比例", "换算", "折合", "倍",
               "增长率", "毛利率", "净利率", "比率",
               # Explicit operations: "用三季报累计数减去半年报数据" states the
               # arithmetic in words, so a keyword list without 减去 refuses a
               # question the planner had already retrieved both operands for.
               "减去", "扣除", "加上", "加总", "倒推", "折算", "平均",
               "高出", "低于", "增幅", "同比增量", "环比增量", "单季", "单季度",
               "费用率", "净利率", "资产负债率", "周转率", "每股收益", "roe")

#: Two dated reports in one question ("三季报累计数 … 半年报数据") almost always
#: means the single quarter has to be derived by subtraction, even when the
#: wording carries no explicit arithmetic verb.
_CROSS_PERIOD_HINTS = ("单季", "单季度", "本季度", "当季", "单月",
                       "减去", "扣除", "倒推", "差额")

# Chinese period wording → ``periods.py`` vocabulary.  Order matters: "前三季度"
# must hit q3 before the generic "半年"/"年度" checks, and "半年度" before
# "年度" (a semi-annual report literally contains "年度").
_PERIOD_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("q3", ("前三季度", "前三季", "第三季度", "三季度", "三季报", "三季報",
            "1-9月", "1—9月", "1至9月", "q3")),
    ("semi_annual", ("上半年", "半年度", "半年报", "半年報", "中报", "中報",
                     "中期报告", "中期報告", "1-6月", "1—6月", "1至6月", "h1")),
    ("q1", ("一季度", "第一季度", "一季报", "一季報", "1-3月", "1—3月", "q1")),
    ("q2", ("二季度", "第二季度", "二季报", "二季報", "4-6月", "4—6月", "q2")),
    ("q4", ("四季度", "第四季度", "四季报", "四季報", "10-12月", "q4")),
    ("annual", ("年度", "年报", "年報", "全年", "财年", "財政年度", "12月31日止")),
)
_BARE_YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d)")

#: How users name an industry research report.  These are *not* filings: they
#: carry no fiscal year/period, so a period filter derived from the "2026年" in
#: the question removes all of them (q24 was answered off an annual report).
_RESEARCH_HINTS = ("研报", "研究报告", "行业报告", "行业策略", "深度报告", "周报",
                   "行业研究", "深度分析", "行业专题")
#: …unless the question is really about a filing's own figures ("美的2025年报").
_FILING_HINTS = ("年报", "年報", "季报", "季報", "半年报", "半年報", "中报", "中報",
                 "招股书", "招股書", "业绩公告", "業績公告")
#: "三份/四份研报" — the slot budget has to grow with the document count.
_MULTI_DOC = re.compile(r"([二三四五六两\d])\s*份")
#: Default per-sub-query slots; one distinct document fits in each of them.
DEFAULT_RESEARCH_SLOTS = 5

#: Chinese industry wording → the ``metadata.industry`` bucket used by the
#: index (``auto`` / ``semi`` / ``appliance`` / ``internet``).  Without it a
#: "汽车行业研报" query fills its empty slots with semiconductor weeklies.
_INDUSTRY_HINTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("semi", ("半导体", "晶圆", "刻蚀", "光刻", "封测")),
    ("auto", ("汽车", "车企", "整车", "新能源车", "智能网联")),
    ("appliance", ("家电", "白电", "黑电", "厨电", "空调", "冰洗")),
    ("internet", ("互联网", "电商", "云计算", "平台经济")),
)



# --------------------------------------------------------------------------- util
def _evidence_dicts(evidences: Iterable[EvidenceItem]) -> List[Dict[str, Any]]:
    return [e.model_dump() for e in evidences]


def _as_evidence(items: Sequence[Dict[str, Any]]) -> List[EvidenceItem]:
    return [EvidenceItem.model_validate(item) for item in items or []]


def _event(node: str, action: str, detail: str = "", started: Optional[float] = None) -> Dict[str, Any]:
    return {
        "node": node,
        "action": action,
        "detail": detail,
        "elapsed_ms": None if started is None else round((time.perf_counter() - started) * 1000, 1),
    }


def _detect_companies(text: str, vocab: Sequence[str]) -> List[str]:
    """Longest-match company detection against the index's company vocabulary."""
    found: List[str] = []
    for name in sorted(set(vocab), key=len, reverse=True):
        if name and name in text:
            if not any(name in existing for existing in found):
                found.append(name)
    return found


def _detect_year(text: str) -> Optional[int]:
    match = _CN_YEAR.search(text) or _BARE_YEAR.search(text)
    return int(match.group(1)) if match else None


def detect_period_type(text: str) -> Optional[str]:
    """Map Chinese period wording onto ``periods.py``'s fiscal_period values.

    Deterministic on purpose: the planner LLM regularly returns ``null`` for
    "前三季度", which silently drops the period filter and lets a semi-annual
    report or an industry weekly into the evidence set.
    """
    if not text:
        return None
    lowered = str(text).lower()
    for period, patterns in _PERIOD_PATTERNS:
        if any(pattern in lowered for pattern in patterns):
            return period
    # A bare year ("2025年的营业收入") in this corpus means the annual report;
    # if no annual filing exists the retriever's period filter comes up empty
    # and the run degrades to an explicit refusal instead of mixing in a Q3
    # filing.
    if _BARE_YEAR.search(text):
        return "annual"
    return None


# Backwards-compatible alias (older call sites/tests used the private name).
_detect_period_type = detect_period_type


def _distinct_periods(question: str) -> Tuple[str, ...]:
    """Fiscal periods the question explicitly names (``三季报`` + ``半年报`` …)."""
    found: List[str] = []
    for period, patterns in _PERIOD_PATTERNS:
        text = question
        if period == "annual":
            # "半年报" literally contains "年报"; strip the interim words so an
            # interim question does not also look annual.
            for word in ("半年报", "半年報", "半年度"):
                text = text.replace(word, " ")
        if any(pattern in text for pattern in patterns) and period not in found:
            found.append(period)
    return tuple(found)


def is_research_question(question: str) -> bool:
    """Whether the question targets industry research reports rather than filings.

    Requires a research-report noun **and** the absence of any filing noun: a
    question about "美的2025年年报" is a filing question even when the word
    "报告" shows up in it.
    """
    text = question or ""
    if not any(hint in text for hint in _RESEARCH_HINTS):
        return False
    return not any(hint in text for hint in _FILING_HINTS)


def research_industry(question: str) -> Optional[str]:
    """Industry bucket named by a research question, if any."""
    text = question or ""
    for bucket, hints in _INDUSTRY_HINTS:
        if any(hint in text for hint in hints):
            return bucket
    return None


def research_slots(question: str) -> int:
    """Extra retrieval slots for a research question naming many reports.

    ``diversify_by_doc`` already round-robins the ranking across documents, so
    the default 5 slots hold **5 distinct reports** — measured on q22/q23/q24,
    where 3–4 gold reports all fit at ``top_k=5``.  Raising the budget for those
    would only append duplicates of the same four reports and dilute the
    writer's 16k context.  The bonus therefore starts at a sixth document.
    """
    if not is_research_question(question):
        return 0
    match = _MULTI_DOC.search(question or "")
    if not match:
        return 0
    digit = match.group(1)
    count = {"二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6}.get(digit) or (
        int(digit) if digit.isdigit() else 0)
    return min(max(count - DEFAULT_RESEARCH_SLOTS, 0), 3)


def apply_research_scope(plan: Dict[str, Any], question: str) -> Dict[str, Any]:
    """Route research questions to ``doc_type="research"`` and drop period filters.

    Kept deterministic and independent of the planner LLM: the model faithfully
    reported ``fiscal_year=2026, period_type=annual`` for "2026年行业研报"
    because the question does say 2026 — the mistake is treating a *research
    year* as a *fiscal period*.
    """
    if not is_research_question(question):
        return plan
    plan = dict(plan)
    industry = research_industry(question)
    subs = []
    for item in plan.get("sub_queries") or []:
        item = dict(item)
        item["doc_type"] = "research"
        item["industry"] = industry
        item["fiscal_year"] = None
        item["period_type"] = None
        subs.append(item)
    plan["sub_queries"] = subs
    return plan


def wants_calc(question: str) -> bool:
    """Whether the question really needs arithmetic.

    Kept question-level and deterministic.  Two signals count:

    1. an arithmetic/derived-metric keyword (差值、同比、净利率、减去 …);
    2. **cross-period derivation** — the question names two report periods *and*
       asks for a single-quarter figure, which can only be obtained by
       subtracting one from the other ("用三季报累计数减去半年报数据，求单季
       营业收入").  This is why ``q29`` used to refuse: the planner had both
       operands, but no keyword fired.

    The BC-003 guard is preserved: a single-period fact question
    ("非经常性损益项目及金额合计是多少") still returns ``False``, because it has
    neither a derived metric nor two periods.
    """
    if any(hint in question for hint in _CALC_HINTS):
        return True
    if len(_distinct_periods(question)) >= 2:
        return any(hint in question for hint in _CROSS_PERIOD_HINTS)
    return False


#: Derived metrics and the raw line items that actually appear in a report.
#: A report never prints "净利率" as a table row, so a sub-query built from the
#: metric name alone scores ~0 in BM25 and the income-statement chunk never
#: surfaces (q17: 美的 单季营业收入/净利润 existed on p.2 but was unreachable).
_DERIVED_TERMS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("净利率", ("营业收入", "净利润", "归属于上市公司股东的净利润")),
    ("净利", ("营业收入", "净利润", "归属于上市公司股东的净利润")),
    ("毛利率", ("营业收入", "营业成本", "毛利")),
    ("费用率", ("销售费用", "管理费用", "财务费用", "研发费用")),
    ("占比", ("营业收入", "收入")),
    ("比重", ("营业收入", "收入")),
    ("周转率", ("存货", "应收账款", "营业成本")),
    ("资产负债率", ("资产总计", "负债合计")),
)


def needs_quarter_table_hint(question: str) -> bool:
    """A single-quarter revenue/profit question should reach the front page table.

    A-share Q3 reports put "本报告期" (the quarter alone) *and* "年初至报告期末"
    on page 1, while the income statement on page 8 only carries the cumulative
    column.  q14's 长安 sub-query therefore filled every slot with p.8 and never
    saw the 362.50 亿元 quarterly figure.  Skipped when the question already
    names two periods ("三季报累计数减去半年报"), where the cumulative table is
    exactly what is wanted (q29).
    """
    if not question:
        return False
    single = any(hint in question for hint in ("单季", "第三季度", "本季度", "当季", "第三季"))
    metric = any(hint in question for hint in ("营业收入", "营业总收入", "营收", "净利润"))
    return single and metric and len(_distinct_periods(question)) < 2


def expand_derived_terms(question: str, query: str) -> str:
    """Append the underlying line items a derived metric is computed from."""
    additions: List[str] = []
    for metric, items in _DERIVED_TERMS:
        if metric not in question:
            continue
        for item in items:
            if item not in query and item not in additions:
                additions.append(item)
    if needs_quarter_table_hint(question):
        for hint in ("本报告期", "主要会计数据", "单季"):
            if hint not in query and hint not in additions:
                additions.append(hint)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


def reconcile_calc_need(plan: Dict[str, Any], question: str) -> Dict[str, Any]:
    """Override the model's arithmetic flag with a deterministic decision.

    Also rewrites each sub-query so derived metrics carry their raw line items
    (see :func:`expand_derived_terms`) — retrieval quality, not just the calc
    flag, decides whether a "净利率" question can be answered at all.
    """
    plan = dict(plan)
    subs = [dict(item) for item in plan.get("sub_queries") or []]
    needed = wants_calc(question)
    plan["needs_calc"] = needed
    for item in subs:
        item["needs_calc"] = needed
        text = str(item.get("query") or "")
        if text:
            item["query"] = expand_derived_terms(question, text)
    plan["sub_queries"] = subs
    return plan



def _detect_intent(question: str, companies: Sequence[str]) -> str:
    if len(companies) >= 2 and any(hint in question for hint in _COMPARE_HINTS):
        return "compare"
    if any(hint in question for hint in _SUMMARY_HINTS):
        return "summary"
    return "fact"


def fallback_plan(question: str, company_vocab: Sequence[str] = ()) -> Dict[str, Any]:
    """Rule-based plan used when the LLM is unavailable or returns junk."""
    companies = _detect_companies(question, company_vocab)
    year = _detect_year(question)
    period = _detect_period_type(question)
    intent = _detect_intent(question, companies)
    needs_calc = wants_calc(question)
    sub_queries = []
    for company in companies or [None]:
        query = question if (not company or company in question) else f"{company} {question}"
        sub_queries.append({
            "query": query,
            "company": company,
            "fiscal_year": year,
            "period_type": period,
            "needs_calc": needs_calc,
        })
    return {
        "intent": intent,
        "needs_calc": needs_calc,
        "sub_queries": sub_queries or [{"query": question, "company": None,
                                        "fiscal_year": year, "period_type": period,
                                        "needs_calc": needs_calc}],
    }


# ------------------------------------------------------------------------ planner
PLANNER_SYSTEM = """你是金融研报问答系统的规划器。只输出一个 JSON 对象，不要解释，不要 Markdown。
JSON 结构：
{"intent": "fact" | "compare" | "summary",
 "needs_calc": true | false,
 "sub_queries": [{"query": "...", "company": "公司名或null",
                  "fiscal_year": 2025 或 null,
                  "period_type": "annual|semi_annual|q1|q2|q3|q4|null",
                  "needs_calc": true | false}]}
规则：
1. 对比题（涉及两家及以上公司）必须拆成每个公司一条 sub_query，query 中带上公司名，便于分路召回。
2. fiscal_year 取报告期年份（"2025年年度报告"→2025）；period_type 取下列枚举，无法判断填 null。
3. 中文财期必须按下表映射，不要留 null：
   前三季度 / 前三季 / 三季报 / 第三季度 / Q3 / 1-9月 → q3
   上半年 / 半年度 / 半年报 / 中报 / 中期报告 / H1 / 1-6月 → semi_annual
   一季度 / 一季报 / 第一季度 / Q1 / 1-3月 → q1
   二季度 / 二季报 / Q2 / 4-6月 → q2
   四季度 / 四季报 / Q4 / 10-12月 → q4
   年报 / 全年 / 年度 / 年度报告 → annual
4. needs_calc 仅在必须做算术时才为 true：差值、同比、占比、比率、单位换算后比较。单纯读取数字、读取"合计/小计"行本身为 false。
5. 只做检索规划，不要回答用户问题，不要编造任何数字。"""


def _normalise_company(name: Optional[str], vocab: Sequence[str]) -> Optional[str]:
    if not name:
        return None
    name = str(name).strip()
    for candidate in sorted(set(vocab), key=len, reverse=True):
        if candidate and (candidate == name or candidate in name or name in candidate):
            return candidate
    return name


def coerce_plan(payload: Any, question: str, company_vocab: Sequence[str] = ()) -> Dict[str, Any]:
    """Validate a model plan; raises ``LLMFormatError`` when unusable."""
    if not isinstance(payload, dict):
        raise LLMFormatError("plan is not a JSON object")
    raw_subs = payload.get("sub_queries")
    if not isinstance(raw_subs, list) or not raw_subs:
        raise LLMFormatError("plan has no sub_queries")

    subs: List[SubQuery] = []
    for item in raw_subs:
        if isinstance(item, str):
            item = {"query": item}
        if not isinstance(item, dict):
            raise LLMFormatError(f"sub_query must be an object, got {type(item).__name__}")
        query = str(item.get("query") or "").strip()
        if not query:
            raise LLMFormatError("sub_query.query is empty")
        year = item.get("fiscal_year")
        try:
            year = int(year) if year not in (None, "", "null") else None
        except (TypeError, ValueError):
            year = None
        period = item.get("period_type")
        period = str(period).lower() if period not in (None, "", "null") else None
        # The model often leaves period/year null even when the question states
        # them explicitly ("2026年前三季度").  Fill from the sub-query text first
        # (it usually quotes the question), then from the question itself.
        if period is None:
            period = detect_period_type(query) or detect_period_type(question)
        if year is None:
            year = _detect_year(query) or _detect_year(question)
        subs.append(SubQuery(
            query=query,
            company=_normalise_company(item.get("company"), company_vocab),
            fiscal_year=year,
            period_type=period if period in {"annual", "semi_annual", "q1", "q2", "q3", "q4", "quarter"} else None,
            needs_calc=bool(item.get("needs_calc")),
        ))
    intent = str(payload.get("intent") or "").lower()
    if intent not in {"fact", "compare", "summary"}:
        intent = _detect_intent(question, [s.company for s in subs if s.company])
    needs_calc = bool(payload.get("needs_calc")) or any(s.needs_calc for s in subs)
    return {"intent": intent, "needs_calc": needs_calc,
            "sub_queries": [s.model_dump() for s in subs]}


def make_planner_node(llm: ChatClient, company_vocab: Sequence[str] = ()) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def planner(state: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        question = str(state.get("question") or "").strip()
        plan: Optional[Dict[str, Any]] = None
        action, detail = "ok", ""
        if llm is not None and getattr(llm, "available", False):
            user = f"问题：{question}"
            if company_vocab:
                user += "\n语料中的公司名（用于归一化）：" + "、".join(sorted(company_vocab))
            messages = [{"role": "system", "content": PLANNER_SYSTEM},
                        {"role": "user", "content": user}]
            try:
                payload = llm.complete_json(messages, retries=1, max_tokens=PLANNER_MAX_TOKENS)
                plan = coerce_plan(payload, question, company_vocab)
            except LLMError as exc:
                action = "llm_fallback"
                detail = f"{type(exc).__name__}: {exc}"
        else:
            action, detail = "no_llm_fallback", "LLM unavailable, rule-based plan"
        if plan is None:
            plan = fallback_plan(question, company_vocab)
        plan = reconcile_calc_need(plan, question)
        plan = apply_research_scope(plan, question)
        bonus = research_slots(question)
        detail = detail or (f"intent={plan['intent']} subs={len(plan['sub_queries'])} "
                            f"calc={plan['needs_calc']}")
        if bonus:
            detail += f" research+{bonus}"
        return {
            "intent": plan["intent"],
            "needs_calc": plan["needs_calc"],
            "sub_queries": plan["sub_queries"],
            "top_k_bonus": bonus,
            "trace": [_event("planner", action, detail, started)],
        }

    return planner


# ---------------------------------------------------------------------- retriever
def make_retriever_node(retriever: Any, top_k: int = 5) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def _degrade_to_bm25(exc: BaseException) -> Optional[str]:
        """Dense gateway down? Keep the run alive on BM25 instead of crashing."""
        mode = getattr(retriever, "mode", None)
        if mode not in {"hybrid", "dense"}:
            return None
        try:
            retriever.mode = "bm25"
        except (AttributeError, TypeError):  # pragma: no cover - read-only stubs
            return None
        return f"dense unavailable ({type(exc).__name__}: {exc}); fell back to bm25"

    def _safe_search(sub_query: SubQuery, budget: int, relax: bool):
        try:
            return search_financial_docs(sub_query, retriever, top_k=budget,
                                         relax_period=relax), None
        except Exception as exc:  # noqa: BLE001 - only embedding/rank failures
            note = _degrade_to_bm25(exc)
            if note is None:
                raise
            return search_financial_docs(sub_query, retriever, top_k=budget,
                                         relax_period=relax), note

    def retriever_node(state: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        retry_count = int(state.get("retry_count") or 0)
        # "三份/四份研报" needs more slots, not a wider net: the planner asks for
        # one extra slot per requested document.
        budget = top_k + int(state.get("top_k_bonus") or 0) + 3 * retry_count
        sub_queries = [SubQuery.model_validate(item) for item in state.get("sub_queries") or []]

        evidences: List[EvidenceItem] = []
        seen: Set[str] = set()
        relaxed_hits = 0
        fallback_note: Optional[str] = None
        for sub_query in sub_queries:
            items, note = _safe_search(sub_query, budget, relax=False)
            fallback_note = fallback_note or note
            if not items and sub_query.doc_type:
                # doc_type is a routing guess: if the corpus has nothing under
                # that label, fall back to the unfiltered pool rather than
                # answering "no evidence" for a question that was answerable.
                scoped = sub_query.model_copy(update={"doc_type": None})
                items, note = _safe_search(scoped, budget, relax=False)
                fallback_note = fallback_note or note or f"doc_type={sub_query.doc_type} empty"
            if not items and sub_query.has_period:
                items, note = _safe_search(sub_query, budget, relax=True)
                fallback_note = fallback_note or note
                relaxed_hits += len(items)
            for item in items:
                key = item.parent_id or item.chunk_id
                if key in seen:
                    continue
                seen.add(key)
                evidences.append(item)
        for index, item in enumerate(evidences, start=1):
            item.evidence_id = f"E{index}"

        detail = f"sub_queries={len(sub_queries)} evidences={len(evidences)}"
        if relaxed_hits:
            detail += f" (relaxed_period={relaxed_hits})"
        if fallback_note:
            detail += f" | {fallback_note}"
        action = "degraded" if fallback_note else ("ok" if evidences else "empty")
        return {
            "evidences": _evidence_dicts(evidences),
            "trace": [_event("retriever", action, detail, started)],
        }

    return retriever_node


# --------------------------------------------------------------------- calculator
CALC_SYSTEM = """你是金融计算代码生成器。只输出一个 JSON 对象，不要解释。
结构：{"code": "...", "explain": "一句话说明"}
代码要求：
1. 只允许数字、变量、+ - * / ** 和 round/abs/min/max/sum，必须把最终结果赋给变量 result。
2. 禁止 import、print、字符串、循环、条件、函数定义、属性访问。
3. 代码里必须至少含一个真正的运算符表达式；**禁止 `result = 一个常数` 这种抄数**，抄数不是计算。
4. 先按证据中的单位统一量级再运算：1 亿元 = 1e8 元；1 千元 = 1e3 元。
   例：美的 4,585 亿元、格力 170,447,058,533.57 元，求差额（亿元）：
   midea = 4585\n gree = 170447058533.57 / 1e8\n result = round(midea - gree, 2)
5. 问题每涉及一个指标（营收、净利润、同比…），就为它单独起一个命名变量，全部保留：
   revenue_diff = midea_rev - gree_rev\n profit_diff = midea_profit - gree_profit
   禁止用 min/max/sum 把**不同指标**合并成一个 result —— 那会把净利差当成营收差使用。
6. result 只放主结论对应的那个指标差值；其余指标结果留在各自的命名变量里。
7. 对比题优先把结果换算成"亿元"并保留 2 位小数；比率类保留 4 位小数。
8. 只能用给定证据里的数字，不要引入外部数据。
9. **数据缺失时禁止空转**：若某家公司/某个指标在证据中确实找不到原文数值，不要写
   `x - x`、`x / x` 这种自减自除（结果恒为 0 或 1），也不要拿另一家公司、另一个指标或
   另一个报告期顶替。此时直接输出 `{"code": "", "explain": "缺少<公司><指标>数据"}`，
   由下游如实说明缺数。"""


def _numeric_evidence(evidences: Sequence[EvidenceItem]) -> bool:
    return any(re.search(r"\d", e.content or "") for e in evidences)


def _evidence_digest(evidences: Sequence[EvidenceItem],
                     budget: int = DEFAULT_TOTAL_BUDGET) -> str:
    """Budgets the evidence before it reaches a prompt (see context_manager)."""
    return build_context(evidences, total_budget=budget)[0]


def render_evidence(evidences: Sequence[EvidenceItem],
                    budget: int = WRITER_CONTEXT_BUDGET) -> str:
    """Public alias used by the Plain RAG control so both prompts see the same text."""
    return _evidence_digest(evidences, budget)


def has_real_arithmetic(code: str) -> bool:
    """Reject ``result = 1296810974.72`` — an echo is not a calculation."""
    try:
        tree = ast.parse(code or "", mode="exec")
    except SyntaxError:
        return False
    return any(isinstance(node, ast.BinOp) for node in ast.walk(tree))


def has_self_cancellation(code: str) -> bool:
    """Detect ``x - x`` / ``x / x``: arithmetic that can only yield 0 or 1.

    q17 wrote ``result = round(gree_q3_npm - gree_q3_npm, 4)`` because the Midea
    figures were missing from the evidence — a fake ``0`` that then forced the
    writer to explain the number away instead of reporting the gap.  A no-op is
    worse than no calculation: the writer is told to trust calc records.
    """
    try:
        tree = ast.parse(code or "", mode="exec")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Div)):
            if ast.dump(node.left) == ast.dump(node.right):
                return True
    return False


def make_calculator_node(llm: ChatClient) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def calculator(state: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        evidences = _as_evidence(state.get("evidences") or [])
        if not evidences or not _numeric_evidence(evidences):
            return {"trace": [_event("calculator", "skipped", "no numeric evidence", started)]}

        results: List[Dict[str, Any]] = []
        code_used: Optional[str] = None
        detail = ""
        if llm is None or not getattr(llm, "available", False):
            detail = "LLM unavailable, calculator skipped"
        else:
            messages = [
                {"role": "system", "content": CALC_SYSTEM},
                {"role": "user", "content": f"问题：{state.get('question')}\n\n证据：\n"
                                            f"{_evidence_digest(evidences, CALC_CONTEXT_BUDGET)}"},
            ]
            for attempt in range(2):
                try:
                    payload = llm.complete_json(messages, retries=0,
                                                max_tokens=CALC_MAX_TOKENS)
                except LLMError as exc:
                    detail = f"{type(exc).__name__}: {exc}"
                    break
                code = str((payload or {}).get("code") or "").strip() if isinstance(payload, dict) else ""
                if not code:
                    detail = "LLM returned no code"
                    break
                if not has_real_arithmetic(code):
                    # Constant-only echo: the question asked for a figure, not an
                    # operation.  Ask once for a real expression, then give up
                    # rather than hand the writer a fake "calc record".
                    detail = "rejected constant-only code"
                    messages = messages + [
                        {"role": "assistant", "content": code},
                        {"role": "user", "content": "这段代码只是把常数赋给 result，没有进行任何运算。"
                                                   "请输出包含至少一个 + - * / 的真实表达式"
                                                   "（例如单位换算、差值、比率），重新输出 JSON。"},
                    ]
                    continue
                if has_self_cancellation(code):
                    # ``x - x`` is a disguised "I don't have the other operand".
                    detail = "rejected self-cancelling code"
                    messages = messages + [
                        {"role": "assistant", "content": code},
                        {"role": "user", "content": "这段代码把同一个量自己减/除了自己，结果恒为 0 或 1，"
                                                   "说明缺少必要数据。禁止用自减自除凑数：若关键公司/指标的"
                                                   "原文数值在证据中确实缺失，请输出 "
                                                   '{"code": "", "explain": "缺少<公司><指标>数据"}；'
                                                   "否则请改用证据中的真实数字重新输出 JSON。"},
                    ]
                    continue
                calc = run_python_calc(code)
                results.append(calc.model_dump())
                code_used = code
                if calc.error is None:
                    detail = f"result={calc.result}"
                    break
                detail = f"calc error: {calc.error}"
                messages = messages + [
                    {"role": "assistant", "content": code},
                    {"role": "user", "content": f"这段代码执行失败：{calc.error}。请只修正为允许的算术代码，重新输出 JSON。"},
                ]
        succeeded = any(r.get("error") is None for r in results)
        if succeeded:
            action = "ok"
        elif results:
            action = "failed"
        else:
            action = "skipped"
        return {
            "calc_results": results,
            "calc_code": code_used,
            "trace": [_event("calculator", action, detail, started)],
        }

    return calculator


# -------------------------------------------------------------------------- writer
WRITER_SYSTEM = """你是金融研报问答助手。只能依据给定的证据回答，不得使用外部知识。
硬性约束：
1. 严禁心算或自行推算数字；需要差值/同比/比率/单位换算时，只能引用【计算记录】里的结果。
2. 每个关键数字后必须紧跟真实溯源，格式 `[文档名 p.页码]`，并写明货币与量级单位（元/千元/万元/亿元）。
   **绝对禁止用内部证据编号（`[E1 p.2]`、`[E5 p.12]`）代替文档名** —— 读者和审核都看不到 E 编号，
   页码也无法核对；证据前缀 `E1..En` 只是给你定位用的内部代号，正文一律写文档全名。
   引用【计算记录】的换算值时统一保留 2 位小数，并注明"已换算为亿元"。
3. 证据缺失、未披露或报告期不匹配时，必须明确拒答（例如"现有语料未披露……"），禁止猜测或编造。
4. 对比题若两家公司披露单位不同（如港股"千元" vs A 股"元"），必须引用计算记录中统一到"亿元"的结果，
   并说明"已按 1 亿元 = 1e8 元换算"，不得直接拿不同量级的原始数字比较。
5. 沿用证据中的指标名称：证据写"营业总收入"就不要改写成"营业收入"；确实需要合并口径时用括号说明。
6. 回答用中文，先给结论，再给 2-4 条要点，不要罗列无关证据。"""


def _refusal(reason: str) -> str:
    return f"无法回答：{reason}。为避免编造，我不做推测；如需该数据，请补充对应报告期的报告原文。"


def make_writer_node(llm: ChatClient) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def writer(state: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        evidences = _as_evidence(state.get("evidences") or [])
        calc_results = state.get("calc_results") or []

        if not evidences:
            return {"answer": _refusal("检索到的语料中没有与该问题相关的证据"),
                    "refused": True,
                    "trace": [_event("writer", "refused", "no evidence", started)]}

        mismatched = [e for e in evidences if e.period_match is False]
        if len(mismatched) == len(evidences):
            years = sorted({e.report_year for e in evidences if e.report_year})
            return {
                "answer": _refusal(
                    "召回证据的报告期与问题不一致"
                    + (f"（现有证据仅覆盖 {', '.join(str(y) for y in years)} 年）" if years else "")),
                "refused": True,
                "trace": [_event("writer", "refused", "period mismatch", started)],
            }

        if llm is None or not getattr(llm, "available", False):
            return {
                "answer": _refusal("LLM 未配置，无法基于证据生成答案"),
                "refused": True,
                "error": "writer_no_llm",
                "trace": [_event("writer", "no_llm", "LLM unavailable", started)],
            }

        digest = _evidence_digest(evidences, WRITER_CONTEXT_BUDGET)
        parts = [f"问题：{state.get('question')}", "", "证据：", digest]
        if calc_results:
            parts += ["", "计算记录（唯一可信的算术结果）："]
            for index, calc in enumerate(calc_results, start=1):
                if calc.get("error"):
                    parts.append(f"C{index} 失败：{calc['error']}")
                    continue
                parts.append(f"C{index} result = {calc.get('result')}（代码：{calc.get('code')}）")
                values = calc.get("values") or {}
                if values:
                    rendered = "；".join(f"{name} = {value}" for name, value in values.items())
                    parts.append(f"C{index} 命名结果：{rendered}")
            parts += ["", "每个指标只引用它自己的命名结果（如营收差用 revenue_diff、净利润差用 profit_diff），"
                          "不得把某个指标的差值套用到另一个指标上。"]
        uncertain = [e.evidence_id for e in evidences if e.period_match is None]
        if uncertain:
            parts += ["", f"注意：证据 {', '.join(uncertain)} 的报告期无法核实，引用时必须说明。"]

        feedback = state.get("critic_feedback")
        if feedback:
            parts += ["", f"上一轮审核未通过，必须修正以下问题：{feedback}"]

        messages = [{"role": "system", "content": WRITER_SYSTEM},
                    {"role": "user", "content": "\n".join(parts)}]
        try:
            answer = llm.complete(messages, max_tokens=WRITER_MAX_TOKENS).strip()
        except LLMError as exc:
            return {"answer": _refusal(f"大模型调用失败（{type(exc).__name__}: {str(exc)[:160]}）"),
                    "refused": True,
                    "error": f"writer_llm_error: {type(exc).__name__}",
                    "trace": [_event("writer", "llm_error", str(exc), started)]}
        if not answer:
            return {"answer": _refusal("模型返回空答案"), "refused": True,
                    "trace": [_event("writer", "refused", "empty answer", started)]}
        return {"answer": answer, "refused": False,
                "trace": [_event("writer", "ok",
                                 f"{len(answer)} chars, ctx={len(digest)}/{WRITER_CONTEXT_BUDGET}",
                                 started)]}

    return writer


# -------------------------------------------------------------------------- critic
CITATION_HINT = re.compile(r"[pP]\.?\s*(\d{1,4}(?:\s*[,，、\-–]\s*\d{1,4})*)")
DOC_MENTION = re.compile(r"《([^》]{2,60})》|\[([^\[\]\n]{2,60}?)\s+[pP]\.")
#: Internal evidence ids leaking into the answer ("[E5 p.12]", "【E2 p.1,2】").
#: They resolve against nothing a reader can check, and every other check here
#: keys on document names, so they would slip through as "no citation at all".
EVIDENCE_ID_CITATION = re.compile(r"[\[【(（]\s*E\d{1,3}\s*[pP]\.?")


#: Negation words that turn a 《title》 mention into "this document does not
#: exist" — a refusal stating *what is missing* must not be read as citing it.
_NEGATION_HINTS = ("没有", "沒有", "未见", "未見", "未包含", "未包含", "未收錄", "未收录",
                   "缺少", "不存在", "并无", "並無", "不含", "未提供", "无此", "無此")


def _negated_mention(answer: str, start: int) -> bool:
    """Whether the 《…》 at ``start`` sits in a clause that denies it exists.

    The negation has to be in the *same clause*, so "没有疑问，《…》" still
    counts as a citation: truncating at the nearest punctuation keeps the check
    from excusing an unrelated "没有" two clauses earlier.
    """
    window = (answer or "")[max(0, start - 16):start]
    for separator in ("，", ",", "。", "；", ";", "：", ":", "！", "？", "\n"):
        cut = window.rfind(separator)
        if cut != -1:
            window = window[cut + 1:]
    return any(hint in window for hint in _NEGATION_HINTS)


def _strip_citations(text: str) -> str:
    text = re.sub(r"\[[^\[\]\n]{2,80}?[pP]\.\s*\d{1,4}[^\[\]\n]*\]", " ", text)
    text = re.sub(r"（[^（）\n]{2,80}?[pP]\.\s*\d{1,4}[^（）\n]*）", " ", text)
    return text


def deterministic_issues(answer: str, evidences: Sequence[EvidenceItem],
                         calc_results: Sequence[Dict[str, Any]]) -> List[str]:
    """Cheap, reproducible checks that never depend on an LLM."""
    issues: List[str] = []
    if not evidences:
        return issues
    # One document usually contributes several chunks with different pages, so
    # the citation check needs the *union* of pages per document, not the pages
    # of whichever chunk happened to be last.
    docs: Dict[str, Set[int]] = {}
    for evidence in evidences:
        docs.setdefault(evidence.source_doc, set()).update(evidence.pages)

    # 0) internal evidence ids are not citations: "[E5 p.12]" cannot be verified
    #    by a reader and bypasses every document-name check below.
    leaked = sorted({match.group(0) for match in EVIDENCE_ID_CITATION.finditer(answer)})
    if leaked:
        issues.append("evidence_id_citation: " + ", ".join(leaked[:4])
                      + " （必须改用 [文档名 p.页码]）")

    # 1) page numbers cited next to an evidence document must exist in it.
    for match in CITATION_HINT.finditer(answer):
        context = answer[max(0, match.start() - 45):match.start()]
        # Pick the *closest* preceding document name: a sentence often cites two
        # documents back to back ("[A p.25][B p.7]"), so "first match wins" would
        # attribute B's page number to A.
        doc, best_position = None, -1
        for name in docs:
            if not name:
                continue
            position = context.rfind(name)
            if position > best_position or (position == best_position and doc and len(name) > len(doc)):
                doc, best_position = name, position
        if doc is None or best_position < 0:
            continue
        pages = [int(p) for p in re.findall(r"\d{1,4}", match.group(1))]
        missing = [p for p in pages if p not in docs[doc]]
        if missing:
            issues.append(f"cited_page_not_in_evidence: {doc} p.{','.join(map(str, missing))}")

    # 2) documents mentioned in the answer must come from the evidence set.
    #    A 《…》 mention inside the citation brackets is always checked; a bare
    #    mention is skipped when it is negated ("语料中没有《格力电器：2026年
    #    年度报告》"), because that sentence *denies* the document exists.  q34
    #    was the only WARN in the whole 36-question run for this reason.
    for match in DOC_MENTION.finditer(answer):
        bracketed = match.group(2) is not None
        name = (match.group(1) or match.group(2) or "").strip()
        if not bracketed and _negated_mention(answer, match.start()):
            continue
        if len(name) < 4 or not any(k in name for k in ("报告", "年報", "年报", "季报", "公告", "研报")):
            continue
        if not any(name in doc or doc in name for doc in docs):
            issues.append(f"cited_doc_not_in_evidence: {name}")

    # 3) money figures must be traceable to evidence or the sandbox.
    pool: List[float] = []
    for evidence in evidences:
        for token in re.findall(r"\d[\d,]*(?:\.\d+)?", evidence.content or ""):
            try:
                pool.append(float(token.replace(",", "")))
            except ValueError:
                continue
    for calc in calc_results:
        value = calc.get("result")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            pool.append(float(value))
        # named results are just as legitimate as the primary one
        for named in (calc.get("values") or {}).values():
            if isinstance(named, (int, float)) and not isinstance(named, bool):
                pool.append(float(named))
    scaled: List[float] = []
    for value in pool:
        for factor in (1.0, 1e3, 1e4, 1e6, 1e8, 1e-3, 1e-4, 1e-8):
            scaled.append(abs(value * factor))

    def traceable(value: float) -> bool:
        for candidate in scaled:
            if candidate == 0:
                if value == 0:
                    return True
                continue
            if abs(value - candidate) <= max(abs(candidate) * 0.01, 1e-6):
                return True
        return False

    text = _UNIT_DEFINITION.sub(" ", _strip_citations(answer))
    for match in _MONEY.finditer(text):
        raw = match.group(1).replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        number = value * _SCALE_HINTS.get(match.group(2), 1.0)
        if not traceable(number):
            issues.append(f"money_not_traceable: {match.group(0)}")

    # 4) a money-bearing answer should not leave bare numbers unqualified.
    return issues


CRITIC_SYSTEM = """你是金融答案审核员。只输出一个 JSON 对象，不要解释。
结构：{"passed": true|false, "issues": ["..."], "action": "finish|retry_retrieve|retry_write"}
只审核以下三点，别的都不算问题：
1. 答案中的每个数值与单位是否与证据/计算记录一致（不得出现证据里没有、也算不出来的数字）。
2. 引用 `[文档名 p.页码]` 是否真实存在于证据中。若引用写成 `[E1 p.2]` 这类内部证据编号，
   一律判 false（读者无法核对，且等于没有给出文档名）。
3. 证据不足或报告期不匹配时，答案是否明确拒答而不是编造。
判定纪律：
- 措辞风格、小数位写法、指标名称的细微差别（如"营业总收入"与"营业收入"）、引用格式偏好，只要不改变数值与结论，
  一律不算问题，passed 必须为 true。
- 只有数值错误、单位量级错误、页码/文档不存在、该拒答却作答，才判 false。
- 计算记录里有多个命名结果时，若答案把某个指标的结果（如净利差）安到另一个指标（如营收差）上，属于数值错误。
action 选择：缺证据/引用不存在 → retry_retrieve；数值或单位错误 → retry_write；通过 → finish。"""


def make_critic_node(llm: ChatClient) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def critic(state: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        answer = str(state.get("answer") or "")
        evidences = _as_evidence(state.get("evidences") or [])
        calc_results = state.get("calc_results") or []
        retry_count = int(state.get("retry_count") or 0)
        refused = bool(state.get("refused"))

        if refused:
            verdict = CriticVerdict(passed=True, issues=[])
            return {
                "critic_verdict": verdict.model_dump(),
                "critic_feedback": None,
                "trace": [_event("critic", "passed", "refusal accepted", started)],
            }

        issues = deterministic_issues(answer, evidences, calc_results)
        action = "retry_write"
        if any(issue.startswith("cited_doc_not_in_evidence") for issue in issues):
            action = "retry_retrieve"
        verdict: Optional[CriticVerdict] = None

        if not issues and llm is not None and getattr(llm, "available", False):
            user = (f"问题：{state.get('question')}\n\n答案：\n{answer}\n\n证据：\n"
                    f"{_evidence_digest(evidences, CRITIC_CONTEXT_BUDGET)}\n\n计算记录：{calc_results}")
            try:
                payload = llm.complete_json(
                    [{"role": "system", "content": CRITIC_SYSTEM},
                     {"role": "user", "content": user}], retries=1,
                    max_tokens=CRITIC_MAX_TOKENS)
                verdict = CriticVerdict.model_validate(payload)
            except (LLMError, ValueError) as exc:
                issues = [f"critic_llm_failed: {type(exc).__name__}: {exc}"]
                action = "retry_write"

        if verdict is None:
            verdict = CriticVerdict(passed=not issues, issues=issues,
                                    action="finish" if not issues else action)
        if not verdict.passed and retry_count >= MAX_RETRIES:
            verdict.action = "finish"  # hard stop: never loop twice

        next_retry = retry_count
        if not verdict.passed and verdict.action != "finish":
            next_retry = retry_count + 1

        return {
            "critic_verdict": verdict.model_dump(),
            "critic_feedback": None if verdict.passed else "; ".join(verdict.issues)[:600],
            "retry_count": next_retry,
            "trace": [_event("critic", "passed" if verdict.passed else "failed",
                             verdict.summary(), started)],
        }

    return critic


__all__ = [
    "fallback_plan", "coerce_plan", "deterministic_issues", "make_planner_node",
    "make_retriever_node", "make_calculator_node", "make_writer_node",
    "make_critic_node", "MAX_RETRIES", "detect_period_type", "wants_calc",
    "reconcile_calc_need", "has_real_arithmetic", "has_self_cancellation", "render_evidence",
    "expand_derived_terms", "is_research_question", "apply_research_scope", "research_slots",
    "needs_quarter_table_hint", "research_industry",
    "PLANNER_MAX_TOKENS", "CALC_MAX_TOKENS", "WRITER_MAX_TOKENS", "CRITIC_MAX_TOKENS",
    "WRITER_SYSTEM", "WRITER_CONTEXT_BUDGET",
]
