"""Append-only run ledger for batch evaluations.

A 36-question run costs real API money, so the runner must survive Ctrl-C: every
completed question is appended to ``<report>.partial.jsonl`` and flushed before
the next one starts.  On restart the ledger is replayed and finished questions
are skipped; on success the partial file is folded into the final report.

Keys are ``question_id`` when the query file provides one, otherwise the
normalised question text (which is how the ad-hoc trap question is matched).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def question_key(row: Dict[str, Any]) -> str:
    qid = row.get("id") or row.get("question_id")
    if qid:
        return str(qid)
    return " ".join(str(row.get("question") or "").split())


class RunLedger:
    """JSONL checkpoint next to the final report."""

    def __init__(self, report_path: Path, resume: bool = True):
        self.report_path = Path(report_path)
        self.partial_path = self.report_path.with_name(self.report_path.stem + ".partial.jsonl")
        self._rows: Dict[str, Dict[str, Any]] = {}
        if resume and self.partial_path.exists():
            self._load()

    def _load(self) -> None:
        with self.partial_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a torn last line from a hard kill
                self._rows[question_key(row)] = row

    def __contains__(self, key: str) -> bool:
        return key in self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._rows.get(key)

    def add(self, row: Dict[str, Any]) -> None:
        key = question_key(row)
        self._rows[key] = row
        self.partial_path.parent.mkdir(parents=True, exist_ok=True)
        with self.partial_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def collect(self, keys: Iterable[str]) -> List[Dict[str, Any]]:
        return [self._rows[key] for key in keys if key in self._rows]

    def finalize(self, rows: List[Dict[str, Any]]) -> None:
        """Write the ordered final report and drop the checkpoint."""
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.partial_path.exists():
            self.partial_path.unlink()


__all__ = ["RunLedger", "question_key"]
