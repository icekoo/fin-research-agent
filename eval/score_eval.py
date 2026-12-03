"""Deterministic end-to-end scoring for golden-set runs (no LLM judging).

Five metric families, all reproducible from the report JSON alone:

1. **Retrieval** — Hit@k over ``gold_docs`` + ``gold_pages``; period purity
   (share of retrieved evidence whose report period matches the question).
2. **Numeric & unit** — every ``expected_numbers`` entry is matched against
   numbers parsed out of the answer *after* converting 元/千元/百万元/亿元/万亿
   to a common base, so ``4,585 亿元`` and ``458,496,000,000 元`` are the same
   answer while ``4,585 元`` is flagged as a magnitude error.
3. **Citation faithfulness** — share of ``[文档名 p.页码]`` citations whose
   document and pages both exist in the evidence actually retrieved.
4. **Refusal** — trap questions: correct refusal vs hallucination; business
   questions: false-refusal rate.  Refusals are tiered (``flag`` /
   ``strong_text`` / ``weak_mention``): only a structural flag or a leading
   sentence that refuses the question counts.  A caveat buried in a long
   substantive answer ("腾讯未披露同类分部") does not.
5. **Latency & stability** — mean latency, calculator runs, error refusals.

Usage::

    python eval/score_eval.py --report eval/reports/agent_golden.json
    python eval/score_eval.py --plain eval/reports/plain_golden.json \
                              --agent eval/reports/agent_golden.json --markdown
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.state import (  # noqa: E402
    ERROR_REFUSED, classify_result, is_refusal, refusal_strength,
)

DEFAULT_GOLDEN = REPO_ROOT / "eval" / "golden_queries.json"

MONEY_SCALE = {
    "元": 1.0, "千元": 1e3, "万元": 1e4, "百万元": 1e6, "亿元": 1e8, "万亿": 1e12,
    "萬": 1e4, "萬元": 1e4, "百萬元": 1e6, "億元": 1e8, "億": 1e8, "亿": 1e8,
}
PERCENT_UNITS = {"%", "％", "百分点", "個百分點", "个百分点", "pp", "pct"}
MULTIPLE_UNITS = {"倍", "x", "X", "times"}
UNIT_ALIASES = {**{k: "money" for k in MONEY_SCALE}, **{k: "percent" for k in PERCENT_UNITS},
                **{k: "multiple" for k in MULTIPLE_UNITS}}

# Longest unit first so "百万元" is not read as "万元"/"元".
_NUMBER = re.compile(
    r"(?<![\d.])"
    r"(-?\d[\d,]*(?:\.\d+)?)"
    r"\s*(万亿|百萬元|百万元|億元|亿元|萬元|万元|千元|億|亿|元|个百分点|個百分點|百分点|％|%|倍)"
)
_CITATION = re.compile(r"[pP]\.\s*(\d{1,4}(?:\s*[,，、\-–]\s*\d{1,4})*)")
CITATION_WINDOW = 60


# ------------------------------------------------------------------- numbers
def unit_kind(unit: str) -> Optional[str]:
    return UNIT_ALIASES.get(unit)


def normalize(value: float, unit: str) -> Tuple[str, float]:
    """Return (kind, value in base unit) for money / percent / multiple."""
    kind = unit_kind(unit)
    if kind == "money":
        return kind, float(value) * MONEY_SCALE[unit]
    return kind or "unknown", float(value)


def extract_numbers(text: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for match in _NUMBER.finditer(text or ""):
        raw = match.group(1).replace(",", "")
        try:
            raw_value = float(raw)
        except ValueError:
            continue
        unit = match.group(2)
        kind, base = normalize(raw_value, unit)
        out.append({"raw": raw_value, "unit": unit, "kind": kind, "base": base,
                    "text": match.group(0)})
    return out


#: A citation wedged between a figure and its unit: ``367,364,936[《…》p.2]千元``.
#: The writer is required to cite every figure, so this layout is normal output,
#: not a malformed number — stripping it before parsing is what makes "cite or
#: be wrong" and "state the figure" compatible requirements.
_INLINE_CITATION = re.compile(
    r"\s*[\[【(（][^\[\]【】()（）\n]{2,90}?[pP]\.\s*\d{1,4}[^\[\]【】()（）\n]*[\]】)）]")


def strip_inline_citations(text: str) -> str:
    """Remove citation brackets that interrupt a figure, keeping the prose.

    Applied only to the copy used for number extraction; the original answer is
    still what :func:`check_citations` sees.
    """
    return _INLINE_CITATION.sub("", text or "")


#: How an answer marks its headline claim.  Everything after this line is the
#: conclusion; intermediate working numbers live in the bullets below it.
_CONCLUSION_PREFIXES = ("结论", "總結", "总结", "答案", "综上", "答：")


def conclusion_segment(answer: str) -> str:
    """The part of the answer that actually states the result.

    Plain RAG on q29 concluded "67.05 亿元" (wrong) but quoted
    ``3,621,269,580.33 元`` (36.21 亿) as an intermediate operand while showing
    its work — full-text scanning scored that as a correct answer.  The
    conclusion line is the claim under test, so numbers are matched there first.
    Returns ``""`` when the answer has no discernible conclusion line.
    """
    text = (answer or "").strip()
    if not text:
        return ""
    for line in text.splitlines():
        cleaned = line.strip().lstrip("*#>【[ ").strip()
        if not cleaned:
            continue
        if any(cleaned.startswith(prefix) for prefix in _CONCLUSION_PREFIXES):
            return cleaned
    return ""


def _close(a: float, b: float, tol: float) -> bool:
    if b == 0:
        return abs(a) <= tol
    return abs(a - b) <= abs(b) * tol


def match_expected(expected: Dict[str, Any], candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Classify one expected number as correct / magnitude_error / wrong / missing."""
    kind, base = normalize(float(expected["value"]), expected["unit"])
    tol = float(expected.get("rel_tol") or 0.01)
    same_kind = [c for c in candidates if c["kind"] == kind]

    for cand in same_kind:
        if _close(cand["base"], base, tol):
            return {"status": "correct", "matched": cand["text"]}

    # Same scalar, wrong magnitude: "4,585 元" where 4,585 亿元 was asked for.
    for cand in same_kind:
        if _close(abs(cand["raw"]), abs(float(expected["value"])), tol):
            return {"status": "magnitude_error", "matched": cand["text"]}

    if not candidates:
        return {"status": "missing", "matched": None}
    return {"status": "wrong", "matched": None}


# ------------------------------------------------------------------ retrieval
def _period_of(row: Dict[str, Any]) -> Tuple[Optional[str], Optional[int]]:
    return row.get("fiscal_period"), row.get("report_year")


def period_matches(row: Dict[str, Any], expected_period: Optional[str]) -> bool:
    if not expected_period:
        return False
    try:
        period, year = expected_period.split("/")
        year = int(year)
    except (ValueError, AttributeError):
        return False
    got_period, got_year = _period_of(row)
    if got_year != year:
        return False
    if period == "quarter":
        return got_period in ("q1", "q2", "q3", "q4", "quarter")
    return got_period == period


def gold_hit(evidences: Sequence[Dict[str, Any]], gold_docs: Sequence[str],
             gold_pages: Dict[str, Sequence[int]]) -> bool:
    for evidence in evidences:
        doc = evidence.get("source_doc")
        if doc not in gold_docs:
            continue
        wanted = gold_pages.get(doc) or []
        if not wanted:
            return True
        if set(int(p) for p in evidence.get("pages") or []) & set(int(p) for p in wanted):
            return True
    return False


# ------------------------------------------------------------------ citations
def _citation_segment(answer: str, position: int) -> str:
    """Text the citation's document name should live in.

    Prefer the bracket that contains the ``p.`` marker; only fall back to a
    left window when the citation is unbracketed (``《doc》p.3``).  Without this,
    ``[某行业周报 p.3]`` would borrow the document name of the previous
    citation and be scored against the wrong evidence.
    """
    for opener, closer in (("[", "]"), ("（", "）"), ("(", ")")):
        start = answer.rfind(opener, 0, position)
        if start != -1 and answer.find(closer, start, position) == -1:
            return answer[start + 1:position]
    return answer[max(0, position - CITATION_WINDOW):position]


#: Prose that points back at documents named earlier ("上述两文档", "同上 p.3").
_BACKREF_HINTS = ("上述", "前述", "以上两", "同上", "两文档", "两份文档", "两家公司", "前文",
                  "上述两份", "上述两家")


def _back_reference(answer: str, position: int) -> bool:
    """Whether the citation at ``position`` points back at earlier documents."""
    return any(hint in _citation_segment(answer, position) for hint in _BACKREF_HINTS)


def check_citations(answer: str, evidences: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    docs: Dict[str, set] = {}
    for evidence in evidences:
        docs.setdefault(evidence.get("source_doc") or "", set()).update(
            int(p) for p in evidence.get("pages") or [])
    total = valid = unattributed = 0
    for match in _CITATION.finditer(answer or ""):
        total += 1
        pages = [int(p) for p in re.findall(r"\d{1,4}", match.group(1))]
        segment = _citation_segment(answer or "", match.start())
        doc, position = None, -1
        for name in docs:
            if not name:
                continue
            found = segment.rfind(name)
            if found > position:
                doc, position = name, found
        if doc is not None and position >= 0:
            if pages and all(p in docs[doc] for p in pages):
                valid += 1
            continue
        # Back-reference ("上述两文档 p.6、p.9", "同上 p.3"): the documents were
        # named in the preceding sentence, so the citation is resolvable even
        # though its own bracket carries no name.  Accept it only when every
        # cited page exists in one of those documents — never a blanket pass.
        if pages and _back_reference(answer or "", match.start()):
            named = {name for name in docs if name and name in answer[max(0, match.start() - 240):match.start()]}
            if named and all(any(p in docs[name] for name in named) for p in pages):
                valid += 1
                continue
        unattributed += 1
    return {"total": total, "valid": valid, "unattributed": unattributed,
            "invalid": total - valid - unattributed}


# -------------------------------------------------------------------- scoring
def _rows(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("results", "queries", "rows"):
            if isinstance(payload.get(key), list):
                return [r for r in payload[key] if isinstance(r, dict)]
    raise ValueError("unrecognised report shape")


def index_report(payload: Any) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    by_text: Dict[str, Dict[str, Any]] = {}
    for row in _rows(payload):
        qid = row.get("question_id") or row.get("id")
        if qid:
            by_id[str(qid)] = row
        text = " ".join(str(row.get("question") or "").split())
        if text:
            by_text[text] = row
    return by_id, by_text


def _pct(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def score_report(report: Any, golden: Dict[str, Any]) -> Dict[str, Any]:
    by_id, by_text = index_report(report)
    rows: List[Dict[str, Any]] = []

    numeric_totals = {"correct": 0, "magnitude_error": 0, "wrong": 0, "missing": 0}
    numeric_questions = numeric_questions_ok = 0
    hit_count = answerable = 0
    purity_values: List[float] = []
    cite_total = cite_valid = cite_unattributed = 0
    trap_n = trap_correct = trap_hallucinated = 0
    business_n = false_refusal = error_refused = 0
    latencies: List[float] = []
    calc_runs = 0
    not_run: List[str] = []

    for spec in golden.get("queries") or []:
        qid = str(spec["id"])
        text = " ".join(str(spec["question"]).split())
        row = by_id.get(qid) or by_text.get(text)
        if row is None:
            not_run.append(qid)
            continue

        evidences = [e for e in (row.get("evidences") or []) if isinstance(e, dict)]
        answer = str(row.get("answer") or "")
        status = classify_result(row)
        # One uniform refusal verdict for both systems: the agent flags it
        # structurally (empty evidence / period mismatch) and that flag is
        # authoritative; the Plain RAG control has no such signal by
        # construction, so only its text can be read — tiered, so a caveat
        # inside a long answer is not mistaken for a refusal.
        plain_mode = str(row.get("mode") or "").lower() == "plain_rag"
        source = refusal_strength(answer, flagged=bool(row.get("refused")) and not plain_mode)
        refused = is_refusal(source)
        if status == ERROR_REFUSED:
            error_refused += 1
        if row.get("elapsed_ms") is not None:
            latencies.append(float(row["elapsed_ms"]))
        calc_runs += len(row.get("calc_results") or [])

        detail: Dict[str, Any] = {"id": qid, "category": spec["category"], "status": status,
                                  "refused": refused, "evidences": len(evidences),
                                  "refusal_source": source}

        # 1) retrieval
        if spec.get("must_refuse"):
            detail["hit"] = None
        else:
            answerable += 1
            hit = gold_hit(evidences, spec.get("gold_docs") or [], spec.get("gold_pages") or {})
            hit_count += 1 if hit else 0
            detail["hit"] = hit
            if spec.get("expected_period") and evidences:
                matched = sum(1 for e in evidences if period_matches(e, spec["expected_period"]))
                purity = matched / len(evidences)
                purity_values.append(purity)
                detail["period_purity"] = _pct(purity)

        # 2) numbers
        expected_numbers = spec.get("expected_numbers") or []
        if expected_numbers:
            segment = strip_inline_citations(conclusion_segment(answer))
            candidates = extract_numbers(segment)
            scope = "conclusion"
            if not candidates:
                # No conclusion line, or a conclusion with no figures at all
                # ("结论见下"): fall back to the whole answer rather than
                # reporting a false "missing".
                candidates = extract_numbers(strip_inline_citations(answer))
                scope = "full"
            results = [match_expected(number, candidates) for number in expected_numbers]
            counts = {key: sum(1 for r in results if r["status"] == key) for key in numeric_totals}
            for key, value in counts.items():
                numeric_totals[key] += value
            numeric_questions += 1
            all_ok = counts["correct"] == len(expected_numbers)
            numeric_questions_ok += 1 if all_ok else 0
            detail["numbers"] = results
            detail["numbers_all_correct"] = all_ok
            detail["number_scope"] = scope

        # 3) citations
        citations = check_citations(answer, evidences)
        cite_total += citations["total"]
        cite_valid += citations["valid"]
        cite_unattributed += citations["unattributed"]
        detail["citations"] = citations

        # 4) refusal
        if spec.get("must_refuse"):
            trap_n += 1
            if refused and status != ERROR_REFUSED:
                trap_correct += 1
                detail["refusal_correct"] = True
            else:
                trap_hallucinated += 1 if not refused else 0
                detail["refusal_correct"] = False
        else:
            business_n += 1
            if refused:
                false_refusal += 1
                detail["false_refusal"] = True

        rows.append(detail)

    numeric_total = sum(numeric_totals.values())
    return {
        "report": str(getattr(report, "name", "")) if hasattr(report, "name") else "",
        "questions": {"golden": len(golden.get("queries") or []), "scored": len(rows),
                      "not_run": not_run},
        "retrieval": {
            "answerable": answerable,
            "hit": hit_count,
            "hit_rate": _pct(hit_count / answerable) if answerable else None,
            "period_questions": len(purity_values),
            "period_purity": _pct(sum(purity_values) / len(purity_values)) if purity_values else None,
        },
        "numeric": {
            "questions": numeric_questions,
            # The numerator is stored explicitly: reporting only the ratio made
            # "0.458" easy to mistake for 17/32 (the *item*-level figure), so
            # the artifact must carry 11/24 alongside it.
            "questions_correct": numeric_questions_ok,
            "question_accuracy": _pct(numeric_questions_ok / numeric_questions) if numeric_questions else None,
            "numbers": numeric_total,
            "item_accuracy": _pct(numeric_totals["correct"] / numeric_total) if numeric_total else None,
            **numeric_totals,
        },
        "citation": {
            "total": cite_total,
            "valid": cite_valid,
            "unattributed": cite_unattributed,
            "invalid": cite_total - cite_valid - cite_unattributed,
            "faithfulness": _pct(cite_valid / cite_total) if cite_total else None,
        },
        "refusal": {
            "trap": trap_n,
            "correct": trap_correct,
            "hallucinated": trap_hallucinated,
            "accuracy": _pct(trap_correct / trap_n) if trap_n else None,
            "business": business_n,
            "false_refusal": false_refusal,
            "false_refusal_rate": _pct(false_refusal / business_n) if business_n else None,
        },
        "stability": {
            "mean_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "calc_runs": calc_runs,
            "error_refused": error_refused,
        },
        "rows": rows,
    }


# --------------------------------------------------------------------- output
def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _seconds(ms: Optional[float]) -> Optional[float]:
    return None if ms is None else ms / 1000.0


def print_single(result: Dict[str, Any], label: str) -> None:
    r, n, c, f, s = (result["retrieval"], result["numeric"], result["citation"],
                     result["refusal"], result["stability"])
    cov = result["questions"]
    print(f"report: {label}")
    print(f"coverage: {cov['scored']}/{cov['golden']} questions"
          + (f" | not run: {', '.join(cov['not_run'])}" if cov["not_run"] else ""))
    print(f"retrieval  hit@k {_fmt(r['hit_rate'])} ({r['hit']}/{r['answerable']})"
          f" | period_purity {_fmt(r['period_purity'])} over {r['period_questions']} q")
    print(f"numeric    question_acc {_fmt(n['question_accuracy'])}"
          f" ({n.get('questions_correct')}/{n['questions']} q)"
          f" | item_acc {_fmt(n.get('item_accuracy'))} ({n['correct']}/{n['numbers']} items)"
          f" | magnitude {n['magnitude_error']} | wrong {n['wrong']} | missing {n['missing']}")
    print(f"citation   faithfulness {_fmt(c['faithfulness'])} ({c['valid']}/{c['total']})"
          f" | unattributed {c['unattributed']}")
    print(f"refusal    trap {f['correct']}/{f['trap']} correct, {f['hallucinated']} hallucinated"
          f" | business false_refusal {f['false_refusal']}/{f['business']}")
    print(f"stability  mean {_fmt(_seconds(s['mean_latency_ms']), 1)}s"
          f" | calc {s['calc_runs']} | error_refused {s['error_refused']}")


def _frac(num: Any, den: Any, unit: str) -> str:
    """Denominator string printed next to a ratio: `11/24 题`, `17/32 项`."""
    return f"{int(num or 0)}/{int(den or 0)} {unit}"


# Every ratio row carries its own denominator so a percentage can never be
# quoted apart from the count it came from. Question-level and item-level
# numeric accuracy are two different rulers — `0.458` is 11/24 questions,
# while 17/32 = 0.531 is the item-level figure — so both are listed.
METRIC_ROWS = [
    ("Retrieval Hit@k", lambda x: x["retrieval"]["hit_rate"], "ratio",
     lambda x: _frac(x["retrieval"]["hit"], x["retrieval"]["answerable"], "题")),
    ("Period Purity", lambda x: x["retrieval"]["period_purity"], "ratio",
     lambda x: f"{x['retrieval']['period_questions']} 题均值"),
    ("Numeric Accuracy (题级)", lambda x: x["numeric"]["question_accuracy"], "ratio",
     lambda x: _frac(x["numeric"].get("questions_correct"), x["numeric"]["questions"], "题")),
    ("Numeric Item Acc (项级)", lambda x: x["numeric"].get("item_accuracy"), "ratio",
     lambda x: _frac(x["numeric"]["correct"], x["numeric"]["numbers"], "项")),
    ("Citation Faithfulness", lambda x: x["citation"]["faithfulness"], "ratio",
     lambda x: _frac(x["citation"]["valid"], x["citation"]["total"], "条")),
    ("Trap Refusal Accuracy", lambda x: x["refusal"]["accuracy"], "ratio",
     lambda x: _frac(x["refusal"]["correct"], x["refusal"]["trap"], "题")),
    ("False Refusal Rate", lambda x: x["refusal"]["false_refusal_rate"], "ratio",
     lambda x: _frac(x["refusal"]["false_refusal"], x["refusal"]["business"], "题")),
    ("Mean Latency (s)", lambda x: _seconds(x["stability"]["mean_latency_ms"]), "sec", None),
    ("Calc Runs", lambda x: float(x["stability"]["calc_runs"]), "int", None),
    ("Error Refusals", lambda x: float(x["stability"]["error_refused"]), "int", None),
]


def print_comparison(plain: Dict[str, Any], agent: Dict[str, Any],
                     plain_label: str = "Plain RAG", agent_label: str = "Agentic RAG",
                     markdown: bool = False) -> None:
    header = ["Metric", plain_label, agent_label, "Delta"]
    table: List[List[str]] = []
    for name, getter, kind, detail in METRIC_ROWS:
        a, b = getter(plain), getter(agent)
        if kind == "ratio":
            cells = [_fmt(a), _fmt(b)]
            if detail is not None:
                cells = [f"{cell} ({detail(side)})" for cell, side in zip(cells, (plain, agent))]
            delta = "n/a" if a is None or b is None else f"{b - a:+.3f}"
        elif kind == "sec":
            cells = [_fmt(a, 1), _fmt(b, 1)]
            delta = "n/a" if a is None or b is None else f"{b - a:+.1f}"
        else:
            cells = [f"{int(a or 0)}", f"{int(b or 0)}"]
            delta = f"{int((b or 0) - (a or 0)):+d}"
        table.append([name, *cells, delta])

    if markdown:
        print(f"| {' | '.join(header)} |")
        print("| :--- | :---: | :---: | :---: |")
        for row in table:
            print(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |")
        print()
        print("> 括号内为该比率的分母口径；题级（每题的期望数值全对才算对）与项级（逐个期望数值）"
              "是两个尺子，引用时务必连括号一起抄。")
        print("> Plain RAG：同一索引/同一模型，仅 Top-5 证据单次生成，无 Planner、无 Calculator、无 Critic。")
        return

    widths = [max(len(row[i]) for row in table + [header]) for i in range(4)]
    line = "  ".join("-" * w for w in widths)
    print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(header)).rstrip())
    print(line)
    for row in table:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())


def load_report(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic scoring for golden-set runs.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--report", type=Path, default=None, help="Single report to score.")
    parser.add_argument("--plain", type=Path, default=None, help="Plain RAG report for comparison.")
    parser.add_argument("--agent", type=Path, default=None, help="Agentic RAG report for comparison.")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args(argv)

    if not args.report and not (args.plain and args.agent):
        parser.error("provide --report, or both --plain and --agent")

    golden = json.loads(args.golden.read_text(encoding="utf-8"))

    if args.report:
        result = score_report(load_report(args.report), golden)
        result["label"] = args.report.name
        if args.markdown:
            print_comparison(result, result, args.report.stem, args.report.stem, markdown=True)
        else:
            print_single(result, str(args.report))
        payload = result
    else:
        plain = score_report(load_report(args.plain), golden)
        agent = score_report(load_report(args.agent), golden)
        plain["label"], agent["label"] = args.plain.name, args.agent.name
        print_comparison(plain, agent, markdown=args.markdown)
        if not args.markdown:
            print()
            print_single(plain, f"{args.plain} (plain)")
            print()
            print_single(agent, f"{args.agent} (agent)")
        payload = {"golden": str(args.golden), "plain": plain, "agent": agent}

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"score -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
