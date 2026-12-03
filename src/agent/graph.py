"""LangGraph wiring for the financial RAG agent.

The graph is a deterministic state machine with exactly one controlled loop::

    START → planner → retriever → (calculator?) → writer → critic
                          ↑                                  │
                          └──────── retry_retrieve ──────────┤
                                     retry_write → writer ───┘

``critic`` may send the run back at most :data:`~src.agent.nodes.MAX_RETRIES`
times (1); after that the verdict is forced to ``finish`` so a bad answer can
never spin forever.  ``calculator`` is bypassed unless the planner asked for
arithmetic *and* numeric evidence was actually retrieved.

Use :func:`run_agent` for a single question::

    python -m src.agent.graph --question "美的集团2025年营业总收入是多少？"
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence

from langgraph.graph import END, START, StateGraph

from src.agent.batch import RunLedger, question_key
from src.agent.nodes import (
    MAX_RETRIES, make_calculator_node, make_critic_node, make_planner_node,
    make_retriever_node, make_writer_node,
)
from src.agent.state import (
    ANSWERED_PASS, ANSWERED_WARN, ERROR_REFUSED, RESULT_STATUSES, VALID_REFUSED,
    AgentState, classify_result,
)
from src.agent.tools import ChatClient, get_llm_client
from src.retrieval.hybrid_retriever import HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = REPO_ROOT / "data" / "index"
DEFAULT_QUERIES = REPO_ROOT / "eval" / "mvp_queries.json"

STATUS_MARK = {
    ANSWERED_PASS: "PASS",
    ANSWERED_WARN: "WARN",
    VALID_REFUSED: "REFUSED",
    ERROR_REFUSED: "ERROR",
}

__all__ = ["build_agent_graph", "run_agent", "company_vocabulary", "summarize", "main"]


def company_vocabulary(retriever: Any) -> List[str]:
    """Collect the company names present in the index (for planner normalisation)."""
    names: set = set()
    for chunk in getattr(retriever, "chunks", []) or []:
        meta = chunk.get("metadata") or {}
        for name in meta.get("companies") or []:
            if name:
                names.add(str(name))
        if meta.get("company"):
            names.add(str(meta["company"]))
    return sorted(names, key=lambda name: (-len(name), name))


def _route_after_retriever(state: Dict[str, Any]) -> str:
    if state.get("needs_calc") and state.get("evidences"):
        return "calculator"
    return "writer"


def _route_after_critic(state: Dict[str, Any]) -> str:
    verdict = state.get("critic_verdict") or {}
    if verdict.get("passed") or verdict.get("action") == "finish":
        return END
    return "retriever" if verdict.get("action") == "retry_retrieve" else "writer"


def build_agent_graph(retriever: Any, llm: Optional[ChatClient] = None,
                      top_k: int = 5, company_vocab: Optional[Sequence[str]] = None):
    """Compile the 5-node graph with injected dependencies."""
    vocab = list(company_vocab) if company_vocab is not None else company_vocabulary(retriever)
    graph = StateGraph(AgentState)
    graph.add_node("planner", make_planner_node(llm, vocab))
    graph.add_node("retriever", make_retriever_node(retriever, top_k=top_k))
    graph.add_node("calculator", make_calculator_node(llm))
    graph.add_node("writer", make_writer_node(llm))
    graph.add_node("critic", make_critic_node(llm))

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "retriever")
    graph.add_conditional_edges("retriever", _route_after_retriever,
                                {"calculator": "calculator", "writer": "writer"})
    graph.add_edge("calculator", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges("critic", _route_after_critic,
                                {"retriever": "retriever", "writer": "writer", END: END})
    return graph.compile()


def run_agent(question: str, index_dir: Optional[str] = None, mode: str = "hybrid",
              top_k: int = 5, retriever: Any = None,
              llm: Optional[ChatClient] = None, graph: Any = None) -> Dict[str, Any]:
    """Answer one question and return answer, trace, evidence, calc and verdict."""
    started = time.perf_counter()
    if graph is None:
        if retriever is None:
            index_path = Path(index_dir) if index_dir else DEFAULT_INDEX
            retriever = HybridRetriever(index_dir=index_path, mode=mode)
        if llm is None:
            llm = get_llm_client()
        graph = build_agent_graph(retriever, llm, top_k=top_k)

    initial: Dict[str, Any] = {
        "question": question,
        "sub_queries": [],
        "evidences": [],
        "calc_results": [],
        "trace": [],
        "retry_count": 0,
    }
    final = graph.invoke(initial, {"recursion_limit": 12})
    final["answer"] = str(final.get("answer") or "")
    final["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    final["loop_status"] = _loop_status(final)
    return final


def _loop_status(state: Dict[str, Any]) -> Dict[str, Any]:
    verdict = state.get("critic_verdict") or {}
    return {
        "passed": bool(verdict.get("passed")),
        "action": verdict.get("action"),
        "issues": verdict.get("issues") or [],
        "retry_count": int(state.get("retry_count") or 0),
        "max_retries": MAX_RETRIES,
        "forced_finish": (not verdict.get("passed")) and verdict.get("action") == "finish",
        "error": state.get("error"),
    }


# ---------------------------------------------------------------------------- cli
def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Count runs by status so refusals can never hide inside a "passed" total."""
    counts = {status: 0 for status in RESULT_STATUSES}
    for result in results:
        status = classify_result(result)
        counts[status] = counts.get(status, 0) + 1
    return counts


def _print_result(index: int, total: int, result: Dict[str, Any], verbose: bool = True) -> None:
    status = result.get("loop_status") or {}
    mark = STATUS_MARK.get(classify_result(result), "WARN")
    head = f"[{index}/{total}] {mark}"
    if result.get("question_id"):
        head += f" {result['question_id']}"
    print(head)
    print(f"Q: {result['question']}")
    print(f"A: {result['answer']}")
    evidences = result.get("evidences") or []
    print(f"planner: intent={result.get('intent')} sub_queries={len(result.get('sub_queries') or [])} "
          f"needs_calc={result.get('needs_calc')} | evidences={len(evidences)} "
          f"| calc={len(result.get('calc_results') or [])} "
          f"| retry={status.get('retry_count')} action={status.get('action')} "
          f"| {result.get('elapsed_ms')} ms")
    if status.get("issues"):
        print("critic: " + "; ".join(status["issues"])[:300])
    if status.get("error"):
        print(f"error: {status['error']}")
    if verbose:
        for event in result.get("trace") or []:
            print(f"  - {event['node']:11s} {event['action']:11s} {event.get('detail', '')[:110]}")
        for evidence in evidences[:5]:
            print(f"  · {evidence.get('evidence_id')} {evidence.get('source_doc')} "
                  f"p.{evidence.get('pages')} unit={evidence.get('unit')} "
                  f"score={evidence.get('score')}")
        for calc in result.get("calc_results") or []:
            print(f"  · calc {calc.get('code')!r} -> {calc.get('result')}"
                  f"{' ERROR: ' + calc['error'] if calc.get('error') else ''}")
    print("-" * 100)


def _error_result(row: Dict[str, Any], exc: Exception) -> Dict[str, Any]:
    """Turn one crashed question into a report row instead of killing the batch."""
    return {
        "question_id": row.get("id"),
        "question": row["question"],
        "answer": "",
        "refused": True,
        "evidences": [],
        "calc_results": [],
        "error": f"run_error: {type(exc).__name__}: {str(exc)[:200]}",
        "loop_status": {"passed": False, "retry_count": 0, "action": "error",
                        "issues": [], "error": f"run_error: {type(exc).__name__}"},
        "trace": [],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the LangGraph financial RAG agent.")
    parser.add_argument("--question", action="append", default=[],
                        help="Question to answer; repeat for several questions.")
    parser.add_argument("--queries", type=Path, default=None,
                        help="JSON file with {'queries': [{'id','question'}, ...]}")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--mode", choices=["auto", "bm25", "hybrid", "dense"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true", help="Hide trace/evidence details.")
    parser.add_argument("--ids", type=str, default=None,
                        help="Comma-separated question ids to run (sampling without burning the whole set).")
    parser.add_argument("--limit", type=int, default=None, help="Run at most N questions.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel questions (1 = sequential). 3 is a safe default for API quotas.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore <report>.partial.jsonl and rerun every question.")
    args = parser.parse_args(argv)

    questions: List[Dict[str, Any]] = []
    for text in args.question:
        questions.append({"question": text})
    if args.queries:
        payload = json.loads(args.queries.read_text(encoding="utf-8"))
        rows = payload["queries"] if isinstance(payload, dict) else payload
        for row in rows:
            questions.append(row)
    if args.ids:
        wanted = {part.strip() for part in args.ids.split(",") if part.strip()}
        questions = [row for row in questions if str(row.get("id")) in wanted]
    if args.limit:
        questions = questions[: max(args.limit, 0)]
    if not questions:
        parser.error("provide --question and/or --queries")

    retriever = HybridRetriever(index_dir=args.index_dir, mode=args.mode)
    llm = get_llm_client()
    print(f"index: {args.index_dir} | chunks={len(retriever.chunks)} | mode={retriever.mode} "
          f"| dense={len(retriever.dense_ids)} | llm={llm.model if llm.available else 'unavailable'}")

    graph = build_agent_graph(retriever, llm, top_k=args.top_k)
    ledger = RunLedger(args.json_out, resume=not args.no_resume) if args.json_out else None
    keys = [question_key(row) for row in questions]
    pending = [row for row, key in zip(questions, keys) if not (ledger and key in ledger)]
    if ledger and len(pending) < len(questions):
        print(f"resume: {len(questions) - len(pending)} question(s) already in {ledger.partial_path.name}, "
              f"{len(pending)} to go")

    lock = Lock()
    done = {"n": 0}
    collected: Dict[str, Dict[str, Any]] = {}

    def work(row: Dict[str, Any]) -> Dict[str, Any]:
        try:
            result = run_agent(row["question"], retriever=retriever, llm=llm, graph=graph)
            result["question_id"] = row.get("id")
        except Exception as exc:  # noqa: BLE001 - one bad question must not kill the batch
            result = _error_result(row, exc)
        if ledger:
            ledger.add(result)
        with lock:
            collected[question_key(row)] = result
            done["n"] += 1
            index = done["n"]
        _print_result(index, len(questions), result, verbose=not args.quiet)
        return result

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, row) for row in pending]
            for future in as_completed(futures):
                future.result()  # already handled inside work()
    else:
        for row in pending:
            work(row)

    results = ledger.collect(keys) if ledger else [collected[key] for key in keys if key in collected]

    counts = summarize(results)
    total = len(results)
    print(f"summary: {total} questions | "
          f"{counts[ANSWERED_PASS]} answered_pass | {counts[ANSWERED_WARN]} answered_warn | "
          f"{counts[VALID_REFUSED]} valid_refused | {counts[ERROR_REFUSED]} error_refused | "
          f"{sum(len(r.get('evidences') or []) for r in results)} evidences | "
          f"{sum(len(r.get('calc_results') or []) for r in results)} calc runs")
    failed = counts[ANSWERED_WARN] + counts[ERROR_REFUSED]
    if failed:
        print(f"status: FAIL ({failed} question(s) need attention)")
    else:
        print("status: OK (every question was answered, or validly refused)")
    if args.json_out:
        if ledger:
            ledger.finalize(results)
        else:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"report -> {args.json_out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
