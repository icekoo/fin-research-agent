"""Diff two run reports so a "looks fine" rerun cannot silently regress.

Two report shapes are understood:

* **agent report** — the JSON written by ``python -m src.agent.graph --json-out``:
  a list of runs with ``question`` / ``answer`` / ``refused`` / ``evidences`` /
  ``loop_status``.
* **retrieval report** — the JSON written by ``eval/eval_rag.py``: a dict with
  ``summary`` (hit@k / recall@k / mrr) and a ``queries`` list carrying
  ``hit`` / ``recall`` / ``first_hit_rank``.

Agent statuses come from :func:`src.agent.state.classify_result`, so a refusal
caused by an LLM/infra error (``error_refused``) is never mistaken for a clean
"the corpus has no answer" refusal (``valid_refused``).

Usage::

    python eval/compare_runs.py --base eval/reports/agent_mvp_run.json \
                                --new  eval/reports/agent_mvp_run_v3.json
    python eval/compare_runs.py --base eval/reports/mvp_bm25_top5.json \
                                --new  eval/reports/mvp_hybrid_top5.json --markdown

Exit code is 1 when any question regressed, 0 otherwise (``--strict`` also fails
on warnings).  Regressions are: worse status bucket, lost retrieval hit, or a
drop in recall / MRR / hit@k.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.state import (  # noqa: E402
    ANSWERED_PASS, ANSWERED_WARN, ERROR_REFUSED, VALID_REFUSED,
    classify_result, status_rank,
)

CITATION = re.compile(r"[pP]\.\s*\d")
STATUS_LABEL = {
    ANSWERED_PASS: "answered_pass",
    ANSWERED_WARN: "answered_warn",
    VALID_REFUSED: "valid_refused",
    ERROR_REFUSED: "error_refused",
}
# Answer length / citation counts are noisy by nature; only flag a real collapse.
SHRINK_RATIO = 0.6


# --------------------------------------------------------------------------- load
def _question_text(row: Dict[str, Any]) -> str:
    return str(row.get("question") or row.get("query") or "").strip()


def _row_key(row: Dict[str, Any], used: Dict[str, int]) -> str:
    qid = row.get("id") or row.get("question_id")
    if qid:
        return str(qid)
    text = " ".join(_question_text(row).split())
    # Unlabelled questions (e.g. the ad-hoc trap question) match by text; a
    # numeric suffix keeps duplicates from silently collapsing into one row.
    if text in used:
        used[text] += 1
        return f"{text} #{used[text]}"
    used[text] = 1
    return text


def _display_name(key: str, width: int = 34) -> str:
    text = key if len(key) <= width else key[: width - 1] + "~"
    return text


def detect_mode(payload: Any) -> str:
    if isinstance(payload, list):
        return "agent"
    if isinstance(payload, dict):
        rows = payload.get("queries")
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "hit" in rows[0]:
            return "retrieval"
        if isinstance(payload.get("results"), list):
            return "agent"
    raise ValueError("unrecognised report shape: expected an agent run list or an eval_rag report")


def load_report(path: Path) -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    mode = detect_mode(payload)
    rows = payload if mode == "agent" else payload["queries"]
    indexed: Dict[str, Dict[str, Any]] = {}
    used: Dict[str, int] = {}
    for row in rows:
        index_row = dict(row)
        index_row["__label"] = _question_text(row)
        indexed[_row_key(row, used)] = index_row
    meta = payload.get("meta") if isinstance(payload, dict) else None
    summary = payload.get("summary") if isinstance(payload, dict) else None
    return mode, indexed, {"meta": meta or {}, "summary": summary or {}}


# ------------------------------------------------------------------------ metrics
def agent_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    answer = str(row.get("answer") or "")
    loop = row.get("loop_status") or {}
    return {
        "status": classify_result(row),
        "evidences": len(row.get("evidences") or []),
        "calc": len(row.get("calc_results") or []),
        "citations": len(CITATION.findall(answer)),
        "chars": len(answer),
        "retry": int(loop.get("retry_count") or 0),
        "error": row.get("error") or loop.get("error") or "",
    }


def retrieval_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    rank = row.get("first_hit_rank")
    return {
        "hit": bool(row.get("hit")),
        "recall": float(row.get("recall") or 0.0),
        "first_rank": int(rank) if isinstance(rank, int) else None,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}" if value % 1 else f"{int(value)}"
    return str(value)


def _delta(before: Any, after: Any) -> str:
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        diff = after - before
        if not diff:
            return ""
        sign = "+" if diff > 0 else ""
        if isinstance(before, float) or isinstance(after, float):
            return f" ({sign}{diff:.4f})"
        return f" ({sign}{diff})"
    return ""


# ------------------------------------------------------------------------- diffing
def diff_agent(base: Dict[str, Any], new: Dict[str, Any]
               ) -> Tuple[List[str], List[str], List[str], str]:
    """Return (regressions, warnings, notes, direction) for one matched question.

    ``warnings`` are quality drops worth a look; ``notes`` are informational
    deltas (a calculation that used to be spurious and is now gone, a retry that
    disappeared) that must not turn a better run into a scary verdict.
    """
    regressions: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []
    b, n = agent_metrics(base), agent_metrics(new)
    if status_rank(n["status"]) < status_rank(b["status"]):
        regressions.append(f"status {STATUS_LABEL[b['status']]} -> {STATUS_LABEL[n['status']]}"
                           + (f" ({n['error']})" if n["error"] else ""))
    if b["status"] == VALID_REFUSED and n["status"] in (ANSWERED_PASS, ANSWERED_WARN):
        # A question that used to be correctly refused suddenly has an answer:
        # either retrieval genuinely improved, or the writer started hallucinating.
        warnings.append("refusal_lost (was valid_refused, now answers — verify against corpus)")
    if b["evidences"] and n["evidences"] < b["evidences"]:
        warnings.append(f"evidences {b['evidences']} -> {n['evidences']}{_delta(b['evidences'], n['evidences'])}")
    if b["citations"] >= 2 and n["citations"] < b["citations"]:
        warnings.append(f"citations {b['citations']} -> {n['citations']}{_delta(b['citations'], n['citations'])}")
    if b["chars"] >= 80 and n["chars"] < b["chars"] * SHRINK_RATIO:
        warnings.append(f"answer_chars {b['chars']} -> {n['chars']} (shrank >{(1 - SHRINK_RATIO):.0%})")
    if b["calc"] != n["calc"]:
        notes.append(f"calc_runs {b['calc']} -> {n['calc']}{_delta(b['calc'], n['calc'])}")
    if n["retry"] > b["retry"]:
        warnings.append(f"retries {b['retry']} -> {n['retry']}{_delta(b['retry'], n['retry'])}")
    elif n["retry"] < b["retry"]:
        notes.append(f"retries {b['retry']} -> {n['retry']}{_delta(b['retry'], n['retry'])}")

    if regressions:
        direction = "REGRESSED"
    elif status_rank(n["status"]) > status_rank(b["status"]):
        direction = "FIXED"
    elif warnings:
        direction = "DRIFT"
    else:
        direction = "SAME"
    return regressions, warnings, notes, direction


def diff_retrieval(base: Dict[str, Any], new: Dict[str, Any]
                   ) -> Tuple[List[str], List[str], List[str], str]:
    regressions: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []
    b, n = retrieval_metrics(base), retrieval_metrics(new)
    if b["hit"] and not n["hit"]:
        regressions.append("hit -> miss")
    if n["recall"] + 1e-9 < b["recall"]:
        regressions.append(f"recall {b['recall']:.4f} -> {n['recall']:.4f}{_delta(b['recall'], n['recall'])}")
    before, after = b["first_rank"], n["first_rank"]
    if before is not None and (after is None or after > before):
        regressions.append(f"first_hit_rank {before} -> {_fmt(after)}")
    elif before != after:
        notes.append(f"first_hit_rank {before} -> {_fmt(after)}")

    if regressions:
        direction = "REGRESSED"
    elif n["recall"] > b["recall"] + 1e-9 or (before is not None and after is not None and after < before):
        direction = "FIXED"
    else:
        direction = "SAME"
    return regressions, warnings, notes, direction


def compare(base_path: Path, new_path: Path) -> Dict[str, Any]:
    base_mode, base_rows, base_info = load_report(base_path)
    new_mode, new_rows, new_info = load_report(new_path)
    if base_mode != new_mode:
        raise ValueError(f"cannot compare {base_mode} report with {new_mode} report")

    diff = diff_agent if base_mode == "agent" else diff_retrieval
    rows: List[Dict[str, Any]] = []
    for key in sorted(set(base_rows) | set(new_rows),
                      key=lambda k: (k not in new_rows, k not in base_rows, k)):
        base_row, new_row = base_rows.get(key), new_rows.get(key)
        if new_row is None:
            rows.append({"key": key, "label": _display_name(key), "direction": "REMOVED",
                         "regressions": [], "warnings": ["question missing from new report"],
                         "notes": []})
            continue
        if base_row is None:
            rows.append({"key": key, "label": _display_name(key), "direction": "ADDED",
                         "regressions": [], "warnings": ["question did not exist in base report"],
                         "notes": []})
            continue
        regressions, warnings, notes, direction = diff(base_row, new_row)
        before = base_row.get("__label") or ""
        after = new_row.get("__label") or ""
        if before != after:
            warnings.append(f"question text changed: {after!r}")
        rows.append({"key": key, "label": _display_name(key), "direction": direction,
                     "regressions": regressions, "warnings": warnings, "notes": notes})

    summary = {
        "mode": base_mode,
        "questions": len(rows),
        "fixed": sum(1 for r in rows if r["direction"] == "FIXED"),
        "regressed": sum(1 for r in rows if r["direction"] == "REGRESSED"),
        "drift": sum(1 for r in rows if r["direction"] == "DRIFT"),
        "same": sum(1 for r in rows if r["direction"] == "SAME"),
        "added": sum(1 for r in rows if r["direction"] == "ADDED"),
        "removed": sum(1 for r in rows if r["direction"] == "REMOVED"),
        "warnings": sum(len(r["warnings"]) for r in rows),
        "notes": sum(len(r.get("notes") or []) for r in rows),
    }
    return {"base": str(base_path), "new": str(new_path), "base_info": base_info,
            "new_info": new_info, "summary": summary, "rows": rows}


# -------------------------------------------------------------------------- report
def print_report(result: Dict[str, Any]) -> None:
    summary = result["summary"]
    mode = summary["mode"]
    base_info, new_info = result["base_info"], result["new_info"]

    print(f"base: {result['base']}")
    print(f"new : {result['new']}")
    for label, info in (("base", base_info), ("new", new_info)):
        meta = info.get("meta") or {}
        bits = [f"mode={mode}", f"questions={summary['questions']}"]
        if meta.get("retriever", {}).get("mode"):
            bits.append(f"retriever={meta['retriever']['mode']}")
        if meta.get("generated_at"):
            bits.append(f"at={meta['generated_at'][:19]}")
        print(f"  {label} {' | '.join(bits)}")

    if mode == "agent":
        print()
        print("status transitions:")
        shown = 0
        for row in result["rows"]:
            if row["direction"] not in ("FIXED", "REGRESSED", "DRIFT", "ADDED", "REMOVED"):
                continue
            print(f"  {row['direction']:9s} {row['label']}")
            shown += 1
        if not shown:
            print("  (no status changes)")

    regressed = [r for r in result["rows"] if r["regressions"]]
    warned = [r for r in result["rows"] if r["warnings"] and not r["regressions"]]
    noted = [r for r in result["rows"] if r.get("notes")]
    print()
    print(f"regressions ({len(regressed)}):")
    if not regressed:
        print("  none")
    for row in regressed:
        print(f"  {row['label']}")
        for line in row["regressions"]:
            print(f"    x {line}")
    print(f"warnings ({len(warned)}):")
    if not warned:
        print("  none")
    for row in warned:
        print(f"  {row['label']}")
        for line in row["warnings"]:
            print(f"    ! {line}")
    if noted:
        print(f"notes ({len(noted)}):")
        for row in noted:
            for line in row["notes"]:
                print(f"  {row['label']:34s} {line}")

    print()
    print("summary: "
          f"fixed={summary['fixed']} regressed={summary['regressed']} drift={summary['drift']} "
          f"same={summary['same']} added={summary['added']} removed={summary['removed']}")
    verdict = "REGRESSION" if summary["regressed"] else ("DRIFT" if summary["warnings"] else "OK")
    print(f"verdict: {verdict}")


def print_markdown(result: Dict[str, Any]) -> None:
    summary = result["summary"]
    print("| 问题 | 结论 | 备注 |")
    print("| :--- | :--- | :--- |")
    for row in result["rows"]:
        notes = "; ".join(row["regressions"] + row["warnings"] + (row.get("notes") or [])) or "-"
        print(f"| `{row['label']}` | {row['direction']} | {notes} |")
    print()
    print(f"fixed={summary['fixed']} / regressed={summary['regressed']} / "
          f"drift={summary['drift']} / same={summary['same']} / "
          f"added={summary['added']} / removed={summary['removed']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two agent or retrieval run reports.")
    parser.add_argument("--base", type=Path, required=True, help="Reference report (the known-good one).")
    parser.add_argument("--new", type=Path, required=True, help="Candidate report (the rerun).")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown", action="store_true", help="Emit a markdown table for dev_log.")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failures too.")
    args = parser.parse_args(argv)

    for path in (args.base, args.new):
        if not path.exists():
            parser.error(f"report not found: {path}")

    result = compare(args.base, args.new)
    if args.markdown:
        print_markdown(result)
    else:
        print_report(result)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"diff -> {args.json_out}")

    summary = result["summary"]
    if summary["regressed"]:
        return 1
    return 1 if args.strict and summary["warnings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
