"""Plain RAG control group: retrieve Top-k, answer once, no agent scaffolding.

What is deliberately *removed* compared with ``src/agent/graph.py``:

* no Planner — the raw question goes to the retriever, so no entity/period
  filters and no per-company sub-query split;
* no Calculator — the model must do any arithmetic itself (that is exactly the
  capability the ablation is meant to price);
* no Critic — one generation, no retry loop.

What is deliberately *kept identical*: the same index, the same retriever mode,
the same ``ChatClient``/model, the same evidence rendering and context budget,
and the same citation requirement, so the only difference is the agent layer.

Output is row-for-row compatible with ``python -m src.agent.graph --json-out``:
``eval/compare_runs.py`` and ``eval/score_eval.py`` can read either.

Usage::

    python eval/run_plain_rag.py --queries eval/golden_queries.json \
        --json-out eval/reports/plain_golden.json --workers 3
    python eval/run_plain_rag.py --queries eval/golden_queries.json --ids q1,q4
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.batch import RunLedger, question_key  # noqa: E402
from src.agent.nodes import (  # noqa: E402
    WRITER_CONTEXT_BUDGET, WRITER_MAX_TOKENS, render_evidence,
)
from src.agent.state import (  # noqa: E402
    REFUSAL_HINTS, SubQuery, is_refusal, looks_like_refusal, refusal_strength,
)
from src.agent.tools import ChatClient, LLMError, get_llm_client, search_financial_docs  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402

DEFAULT_INDEX = REPO_ROOT / "data" / "index"
DEFAULT_QUERIES = REPO_ROOT / "eval" / "golden_queries.json"

PLAIN_SYSTEM = """你是金融研报问答助手。只能依据给定的证据回答，不得使用外部知识。
硬性约束：
1. 每个关键数字后必须紧跟真实溯源，格式 `[文档名 p.页码]`，并写明货币与量级单位（元/千元/万元/亿元）。
2. 需要换算、差值、比率时，请自己计算，并在答案中写出关键算式（例如 170,447,058,533.57 元 ÷ 1e8 = 1,704.47 亿元）。
3. 不同公司/不同报表的单位可能不同（元 / 千元 / 百万元 / 亿元），比较前必须统一量级。
4. 证据缺失、未披露或报告期不匹配时，必须明确拒答（例如"现有语料未披露……"），禁止猜测或编造。
5. 回答用中文，先给结论，再给 2-4 条要点，不要罗列无关证据。"""

__all__ = ["looks_like_refusal", "refusal_strength", "is_refusal", "REFUSAL_HINTS",
           "run_one", "load_questions", "main"]


def load_questions(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload["queries"] if isinstance(payload, dict) else payload
    return [{"id": row.get("id"), "question": row["question"]} for row in rows]


def run_one(question: str, retriever: HybridRetriever, llm: ChatClient,
            top_k: int = 5) -> Dict[str, Any]:
    """Retrieve Top-k for the raw question, then generate exactly one answer."""
    started = time.perf_counter()
    evidences: List[Any] = []
    error: Optional[str] = None
    trace: List[Dict[str, Any]] = []

    # No SubQuery filters: this is the "no planner" half of the ablation.
    try:
        evidences = search_financial_docs(SubQuery(query=question), retriever, top_k=top_k)
    except Exception as exc:  # noqa: BLE001 - retriever failure must not kill the batch
        error = f"retriever_error: {type(exc).__name__}"
        trace.append({"node": "retriever", "action": "error", "detail": str(exc)[:200]})

    digest = render_evidence(evidences, WRITER_CONTEXT_BUDGET) if evidences else ""
    answer = ""
    refused = False

    if not evidences:
        answer = ("无法回答：检索到的语料中没有与该问题相关的证据。"
                  "为避免编造，我不做推测；如需该数据，请补充对应报告期的报告原文。")
        refused = True
        trace.append({"node": "writer", "action": "refused", "detail": "no evidence"})
    elif llm is None or not getattr(llm, "available", False):
        answer = "无法回答：LLM 未配置，无法基于证据生成答案。"
        refused = True
        error = "writer_no_llm"
        trace.append({"node": "writer", "action": "no_llm", "detail": "LLM unavailable"})
    else:
        messages = [{"role": "system", "content": PLAIN_SYSTEM},
                    {"role": "user", "content": f"问题：{question}\n\n证据：\n{digest}"}]
        try:
            answer = llm.complete(messages, max_tokens=WRITER_MAX_TOKENS).strip()
        except LLMError as exc:
            answer = f"无法回答：大模型调用失败（{type(exc).__name__}）。"
            refused = True
            error = f"writer_llm_error: {type(exc).__name__}"
            trace.append({"node": "writer", "action": "llm_error", "detail": str(exc)[:200]})
        if not refused:
            # Text is the only signal this control has; use the same tiered
            # verdict as the scorer so a trailing caveat is not a refusal.
            refused = is_refusal(refusal_strength(answer))
            trace.append({"node": "writer", "action": "refused" if refused else "ok",
                          "detail": f"{len(answer)} chars, ctx={len(digest)}"})

    return {
        "question_id": None,
        "question": question,
        "answer": answer,
        "refused": refused,
        "evidences": [e.model_dump() for e in evidences],
        "calc_results": [],
        "sub_queries": [],
        "intent": None,
        "needs_calc": None,
        "error": error,
        "loop_status": {"passed": (not refused) and error is None,
                        "action": "finish", "issues": [], "retry_count": 0,
                        "critic": "not_run", "error": error},
        "trace": trace,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "mode": "plain_rag",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plain RAG baseline over the golden set.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--mode", choices=["auto", "bm25", "hybrid", "dense"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--ids", type=str, default=None, help="Comma-separated ids to run.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    questions = load_questions(args.queries)
    if args.ids:
        wanted = {part.strip() for part in args.ids.split(",") if part.strip()}
        questions = [row for row in questions if str(row.get("id")) in wanted]
    if args.limit:
        questions = questions[: max(args.limit, 0)]
    if not questions:
        parser.error("no questions selected")

    retriever = HybridRetriever(index_dir=args.index_dir, mode=args.mode)
    llm = get_llm_client()
    print(f"plain-rag | index: {args.index_dir} | chunks={len(retriever.chunks)} "
          f"| mode={retriever.mode} | llm={llm.model if llm.available else 'unavailable'} "
          f"| questions={len(questions)}")

    ledger = RunLedger(args.json_out, resume=not args.no_resume) if args.json_out else None
    keys = [question_key(row) for row in questions]
    pending = [row for row, key in zip(questions, keys) if not (ledger and key in ledger)]
    if ledger and len(pending) < len(questions):
        print(f"resume: {len(questions) - len(pending)} done, {len(pending)} to go")

    lock = Lock()
    done = {"n": 0}
    collected: Dict[str, Dict[str, Any]] = {}

    def work(row: Dict[str, Any]) -> Dict[str, Any]:
        try:
            result = run_one(row["question"], retriever, llm, top_k=args.top_k)
            result["question_id"] = row.get("id")
        except Exception as exc:  # noqa: BLE001
            result = {
                "question_id": row.get("id"), "question": row["question"], "answer": "",
                "refused": True, "evidences": [], "calc_results": [], "sub_queries": [],
                "error": f"run_error: {type(exc).__name__}: {str(exc)[:200]}",
                "loop_status": {"passed": False, "action": "error", "issues": [],
                                "retry_count": 0, "error": f"run_error: {type(exc).__name__}"},
                "trace": [], "elapsed_ms": None, "mode": "plain_rag",
            }
        if ledger:
            ledger.add(result)
        with lock:
            collected[question_key(row)] = result
            done["n"] += 1
            index = done["n"]
            mark = "REFUSED" if result.get("refused") else ("ERROR" if result.get("error") else "PASS")
            print(f"[{index}/{len(questions)}] {mark} {row.get('id') or ''} "
                  f"| ev={len(result.get('evidences') or [])} "
                  f"| {result.get('elapsed_ms')} ms")
            if not args.quiet:
                print(f"    Q: {row['question']}")
                print(f"    A: {str(result.get('answer'))[:240]}")
        return result

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, row) for row in pending]
            for future in as_completed(futures):
                future.result()
    else:
        for row in pending:
            work(row)

    results = ledger.collect(keys) if ledger else [collected[key] for key in keys if key in collected]
    answered = sum(1 for r in results if not r.get("refused"))
    print(f"summary: {len(results)} questions | answered {answered} | "
          f"refused {len(results) - answered} | "
          f"errors {sum(1 for r in results if r.get('error'))} | "
          f"{sum(len(r.get('evidences') or []) for r in results)} evidences")

    if args.json_out:
        if ledger:
            ledger.finalize(results)
        else:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
