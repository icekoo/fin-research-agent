"""Agent tools: LLM client, retrieval adapter and a whitelisted calculator.

Three things live here so that ``nodes.py`` stays about *flow* and not about
plumbing:

1. :class:`ChatClient` — a thin OpenAI-compatible wrapper with tolerant JSON
   parsing.  A malformed planner/critic reply raises :class:`LLMFormatError`
   instead of silently becoming ``{}``; callers decide whether to fall back.
2. :func:`search_financial_docs` — turns a :class:`SubQuery` into
   ``HybridRetriever`` filters and normalises hits into ``EvidenceItem``.  It
   never re-ranks: BM25/Dense/RRF and the fail-closed period filter stay the
   single source of truth in ``src/retrieval``.
3. :func:`run_python_calc` — an AST-whitelisted sandbox for unit conversion and
  差值/比率 arithmetic, so the writer never does mental math.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.agent.state import CalcResult, EvidenceItem, SubQuery
from src.retrieval.periods import parse_periods, resolve_period
from src.retrieval.tokenization import source_basename

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"

__all__ = [
    "LLMError", "LLMUnavailable", "LLMFormatError", "ChatClient", "get_llm_client",
    "extract_json", "search_financial_docs", "run_python_calc", "load_env",
]


# --------------------------------------------------------------------------- env
def load_env(path: Optional[Path] = None) -> None:
    """Load ``.env`` once. Real environment variables keep precedence."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a declared dependency
        return
    load_dotenv(path or ENV_PATH, override=False)


# --------------------------------------------------------------------------- llm
class LLMError(RuntimeError):
    """Base class for LLM failures surfaced to the graph."""


class LLMUnavailable(LLMError):
    """No API key / SDK, so the node must use its deterministic fallback."""


class LLMFormatError(LLMError):
    """The model replied, but the reply is not the JSON we asked for."""


_JSON_DECODER = json.JSONDecoder()
_FENCE = re.compile(r"^```(?:json|JSON)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> Any:
    """Parse a JSON payload out of a model reply.

    Handles the three shapes models actually produce: a bare object, a fenced
    ```json block, and prose with an embedded object.  Raises
    :class:`LLMFormatError` — never returns ``None`` — so the caller can decide
    between retrying and falling back to a rule-based plan.
    """
    if not text or not text.strip():
        raise LLMFormatError("empty model reply")
    cleaned = _FENCE.sub("", text.strip()).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for index, char in enumerate(cleaned):
        if char not in "{[":
            continue
        try:
            value, _ = _JSON_DECODER.raw_decode(cleaned[index:])
            return value
        except json.JSONDecodeError:
            continue
    raise LLMFormatError(f"no JSON payload found in reply: {cleaned[:180]!r}")


DEFAULT_MAX_TOKENS = 2048
#: Upper bound for the empty-reply escalation.  8k was not enough for a
#: three-report comparison: the writer's first attempt (3k) and the doubled one
#: (6k→8k) both ended with ``finish_reason="length"`` and zero content, because
#: deepseek-flash bills its chain of thought against the same budget.  The
#: ceiling is a cost guard, not a correctness target, so it has to leave room
#: for a genuinely long answer plus its reasoning.
MAX_TOKENS_CEILING = 12288
EMPTY_RESPONSE_RETRIES = 2
EMPTY_BACKOFF_SECONDS = 0.8


def _message_field(message: Any, name: str) -> Any:
    """Read a field that may live on the model or in ``model_extra``."""
    value = getattr(message, name, None)
    if value is None:
        extra = getattr(message, "model_extra", None) or {}
        value = extra.get(name)
    return value


def _reasoning_tokens(usage: Any) -> Optional[int]:
    details = getattr(usage, "completion_tokens_details", None)
    return getattr(details, "reasoning_tokens", None)


class ChatClient:
    """Minimal OpenAI-compatible chat client.

    ``available`` is False when no API key is configured; nodes then use their
    rule-based fallback instead of failing the whole run.

    Reasoning models (e.g. ``deepseek-flash``) bill chain-of-thought tokens
    against ``max_tokens``; when the budget runs out the reply carries
    ``finish_reason="length"`` and an **empty** ``content``.  ``complete``
    therefore inspects ``finish_reason`` / ``usage`` / ``reasoning_content`` and
    retries with a larger budget instead of failing the node outright.
    """

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: Optional[str] = None, timeout: float = 60.0,
                 temperature: float = 0.0, max_retries: int = 2):
        load_env()
        self.api_key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
        self.model = model or os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"
        self.timeout = timeout
        self.temperature = temperature
        self.max_retries = max_retries
        self.available = bool(self.api_key)
        self.calls = 0
        # Diagnostics for the last call: finish_reason, usage, reasoning length.
        self.last_meta: Dict[str, Any] = {}
        self._client = None
        if self.available:
            from openai import OpenAI  # imported lazily so tests need no key
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url,
                                  timeout=timeout, max_retries=max_retries)

    @classmethod
    def from_env(cls, **kwargs: Any) -> "ChatClient":
        return cls(**kwargs)

    def describe(self) -> Dict[str, Any]:
        return {"model": self.model, "base_url": self.base_url,
                "available": self.available, "calls": self.calls}

    @staticmethod
    def _read_response(response: Any, budget: int) -> Tuple[str, Dict[str, Any]]:
        """Extract text plus the diagnostics that explain an empty reply."""
        try:
            choice = response.choices[0]
            message = choice.message
        except (AttributeError, IndexError) as exc:
            raise LLMError(f"malformed chat response: {response!r}") from exc
        content = _message_field(message, "content") or ""
        reasoning = _message_field(message, "reasoning_content") or ""
        usage = getattr(response, "usage", None)
        meta = {
            "max_tokens": budget,
            "finish_reason": getattr(choice, "finish_reason", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "reasoning_tokens": _reasoning_tokens(usage),
            "has_reasoning_content": bool(reasoning),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "refusal": _message_field(message, "refusal"),
        }
        return str(content), meta

    def complete(self, messages: Sequence[Mapping[str, str]],
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None) -> str:
        if not self.available:
            raise LLMUnavailable("DEEPSEEK_API_KEY is not configured")
        budget = int(max_tokens or DEFAULT_MAX_TOKENS)
        last_meta: Dict[str, Any] = {}
        for attempt in range(EMPTY_RESPONSE_RETRIES + 1):
            self.calls += 1
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=list(messages),
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=budget,
                )
            except Exception as exc:  # noqa: BLE001 - normalise SDK errors
                raise LLMError(f"chat completion failed: {type(exc).__name__}: {exc}") from exc
            content, meta = self._read_response(response, budget)
            meta["attempt"] = attempt + 1
            self.last_meta = meta
            if content.strip():
                return content
            last_meta = meta
            if attempt >= EMPTY_RESPONSE_RETRIES:
                break
            # A truncated reasoning block is the common cause: give the model
            # more room before asking again.  For other empty replies a short
            # backoff is enough (upstream transient).
            if meta.get("finish_reason") == "length":
                budget = min(max(budget * 2, DEFAULT_MAX_TOKENS), MAX_TOKENS_CEILING)
            time.sleep(EMPTY_BACKOFF_SECONDS * (attempt + 1))
        raise LLMFormatError(
            "model returned an empty message: "
            + json.dumps(last_meta, ensure_ascii=False, sort_keys=True))

    def complete_json(self, messages: Sequence[Mapping[str, str]],
                      retries: int = 1,
                      max_tokens: Optional[int] = None,
                      temperature: Optional[float] = None) -> Any:
        """Ask for JSON, repairing once on a parse failure.

        The repair round appends the parse error and asks for JSON only; after
        ``retries`` attempts the :class:`LLMFormatError` is re-raised so the
        caller can fall back explicitly (no silent empty dicts).
        """
        conversation = list(messages)
        last_error: Optional[LLMFormatError] = None
        for attempt in range(retries + 1):
            reply = self.complete(conversation, temperature=temperature,
                                  max_tokens=max_tokens)
            try:
                return extract_json(reply)
            except LLMFormatError as exc:
                last_error = exc
                conversation = list(messages) + [
                    {"role": "assistant", "content": reply},
                    {"role": "user",
                     "content": f"上面的输出不是合法 JSON（{exc}）。"
                                "请只输出一个 JSON 对象，不要解释、不要 Markdown 代码块。"},
                ]
        raise LLMFormatError(f"still not valid JSON after {retries + 1} attempts: {last_error}")


def get_llm_client(**kwargs: Any) -> ChatClient:
    return ChatClient.from_env(**kwargs)


# ---------------------------------------------------------------------- retrieval
_MAX_EVIDENCE_CHARS = 1600


def _truncate(text: str, limit: int = _MAX_EVIDENCE_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…（下文截断）"


def _period_match(sub_query: SubQuery, evidence: EvidenceItem) -> Optional[bool]:
    """Whether the evidence satisfies the sub-query's dated constraints.

    ``None`` means "cannot verify" (the chunk has no period metadata), which the
    writer must treat as inconclusive rather than as a match.
    """
    checks: List[bool] = []
    if sub_query.fiscal_year:
        if evidence.report_year is None:
            return None
        checks.append(evidence.report_year == sub_query.fiscal_year)
    if sub_query.period_type:
        if evidence.fiscal_period is None:
            return None if not checks else checks[-1]
        if evidence.fiscal_period == sub_query.period_type:
            checks.append(True)
        else:
            # Dual-period announcements carry one primary label but disclose
            # both; compare against every period the document covers before
            # declaring a mismatch.
            covered = parse_periods(evidence.source_doc)
            checks.append(sub_query.period_type in covered)
    if not checks:
        return None
    return all(checks)


def search_financial_docs(sub_query: SubQuery | Mapping[str, Any],
                          retriever: Any, top_k: int = 5,
                          relax_period: bool = False,
                          max_chars: int = _MAX_EVIDENCE_CHARS) -> List[EvidenceItem]:
    """Retrieve evidence for one sub-query and normalise it.

    ``relax_period`` drops the fiscal-period filter for a second pass; the
    returned items are flagged ``relaxed=True`` so downstream code cannot
    mistake them for period-matched evidence.
    """
    sq = sub_query if isinstance(sub_query, SubQuery) else SubQuery.model_validate(sub_query)
    filters = sq.filters(drop_period=relax_period) or None
    hits = retriever.search(sq.query, top_k=top_k, filters=filters) or []

    evidences: List[EvidenceItem] = []
    seen: set = set()
    for hit in hits:
        meta: Dict[str, Any] = hit.get("metadata") or {}
        parent: Dict[str, Any] = hit.get("parent") or {}
        parent_id = hit.get("parent_id")
        key = parent_id or hit.get("chunk_id")
        if key in seen:
            continue
        seen.add(key)

        content = parent.get("text") or hit.get("text") or ""
        if not content.strip():
            continue
        info = resolve_period({"metadata": meta})
        companies = meta.get("companies") or ([meta["company"]] if meta.get("company") else [])
        evidence = EvidenceItem(
            chunk_id=hit.get("chunk_id") or "",
            parent_id=parent_id,
            source_doc=source_basename({"metadata": meta}),
            pages=[int(p) for p in (hit.get("source_pages") or parent.get("source_pages") or [])
                   if str(p).isdigit()],
            content=_truncate(str(content), max_chars),
            unit=meta.get("unit") or parent.get("unit"),
            unit_source=meta.get("unit_source") or meta.get("unit_inheritance"),
            score=hit.get("score"),
            chunk_type=hit.get("chunk_type"),
            section_path=meta.get("section_path"),
            company=(companies[0] if companies else None),
            report_year=info.report_year,
            fiscal_period=info.fiscal_period,
            relaxed=relax_period,
        )
        evidence.period_match = _period_match(sq, evidence)
        evidences.append(evidence)
    return evidences


# --------------------------------------------------------------------- calculator
_ALLOWED_FUNCS: Dict[str, Any] = {
    "round": round, "abs": abs, "min": min, "max": max, "sum": sum,
    "int": int, "float": float, "pow": pow,
}
_ALLOWED_NODES: Tuple[type, ...] = (
    ast.Module, ast.Expr, ast.Assign, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Name, ast.Load, ast.Store, ast.Call, ast.List, ast.Tuple,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub,
)
_MAX_NODES = 240
_MAX_SOURCE_CHARS = 4000
_MAX_POW_EXPONENT = 64
_FORBIDDEN_NAMES = {"__builtins__", "__import__", "eval", "exec", "compile",
                    "globals", "locals", "vars", "getattr", "setattr", "open"}


class CalcError(ValueError):
    """Raised for a rejected or failed calculation (wrapped into CalcResult)."""


def _validate_calc_tree(tree: ast.AST) -> None:
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > _MAX_NODES:
            raise CalcError(f"expression too complex (> {_MAX_NODES} AST nodes)")
        if not isinstance(node, _ALLOWED_NODES):
            raise CalcError(f"syntax not allowed: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FORBIDDEN_NAMES:
                raise CalcError(f"name not allowed: {node.id}")
        if isinstance(node, ast.Constant):
            # bool is an int subclass but reads as a string-ish literal; reject it
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CalcError(f"only numeric literals are allowed, got {node.value!r}")
            if isinstance(node.value, (int, float)) and not math.isfinite(node.value):
                raise CalcError("non-finite literal")
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise CalcError("only simple `name = expression` assignments are allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise CalcError("only direct calls to whitelisted functions are allowed")
            if node.func.id.startswith("__") or node.func.id in _FORBIDDEN_NAMES:
                raise CalcError(f"name not allowed: {node.func.id}")
            if node.func.id not in _ALLOWED_FUNCS:
                raise CalcError("only round/abs/min/max/sum/int/float/pow may be called")
            if node.keywords:
                raise CalcError("keyword arguments are not allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant):
                base, exponent = node.left.value, node.right.value
                if abs(exponent) > _MAX_POW_EXPONENT and abs(base) > 1:
                    raise CalcError("exponent too large")


def _fmt_number(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        text = f"{value:,.6f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


def run_python_calc(source: str) -> CalcResult:
    """Evaluate a tiny arithmetic snippet with no imports, attributes or I/O.

    The sandbox allows numeric literals, ``+ - * / // % **``, unary signs,
    ``name = expr`` assignments, numeric lists/tuples and a fixed function
    whitelist (``round/abs/min/max/sum/int/float/pow``).  Everything else —
    imports, attribute access, comprehensions, loops, string literals, file or
    network access — is rejected before execution, and ``exec`` runs with an
    empty ``__builtins__`` as a second line of defence.
    """
    raw = (source or "").strip()
    if not raw:
        return CalcResult(code=source, error="empty code")
    if len(raw) > _MAX_SOURCE_CHARS:
        return CalcResult(code=source, error="code too long")
    try:
        tree = ast.parse(raw, mode="exec")
    except SyntaxError as exc:
        return CalcResult(code=source, error=f"syntax error: {exc.msg}")

    try:
        _validate_calc_tree(tree)
    except CalcError as exc:
        return CalcResult(code=source, error=str(exc))

    env: Dict[str, Any] = dict(_ALLOWED_FUNCS)
    sandbox_globals = {"__builtins__": {}}
    values: Dict[str, float] = {}
    try:
        body = tree.body
        if len(body) == 1 and isinstance(body[0], ast.Expr):
            value = eval(compile(ast.Expression(body=body[0].value), "<calc>", "eval"),
                         sandbox_globals, env)
            stdout = f"= {_fmt_number(value)}"
        else:
            exec(compile(tree, "<calc>", "exec"), sandbox_globals, env)
            assigned = {k: v for k, v in env.items() if k not in _ALLOWED_FUNCS}
            values = {k: float(v) for k, v in assigned.items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool)
                      and math.isfinite(float(v))}
            if "result" in assigned:
                value = assigned["result"]
            elif assigned:
                value = list(assigned.values())[-1]
            else:
                value = None
            stdout = "\n".join(f"{k} = {_fmt_number(v)}" for k, v in assigned.items())
    except ZeroDivisionError as exc:
        return CalcResult(code=source, error=f"division by zero: {exc}")
    except (NameError, TypeError, ValueError, OverflowError, MemoryError) as exc:
        return CalcResult(code=source, error=f"{type(exc).__name__}: {exc}")

    if isinstance(value, float) and not math.isfinite(value):
        return CalcResult(code=source, error="result is not a finite number")
    if isinstance(value, bool):
        return CalcResult(code=source, error="result is a boolean, not a number")
    if value is not None and not isinstance(value, (int, float)):
        return CalcResult(code=source, error=f"result is not numeric: {type(value).__name__}")
    return CalcResult(code=source, stdout=stdout, result=value, values=values)
