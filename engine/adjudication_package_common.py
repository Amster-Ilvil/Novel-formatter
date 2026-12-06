"""Protocol-neutral helpers shared by V4 and V5; no decision or schema policy here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence
from engine import ai_repair_epub as repair

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(str(text or "").encode("utf-8"))


def _json_bytes(value: Any, *, pretty: bool = True) -> bytes:
    if pretty:
        return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False).encode("utf-8")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=False).encode("utf-8")


def _safe_name(value: str, default: str = "AI修复包") -> str:
    return repair._safe_publication_filename(value, default=default)


def _item_id(item: dict, index: int = 0) -> str:
    value = str(item.get("row_id") or item.get("item_id") or "").strip()
    return value or f"item-{index + 1:06d}"


def _candidate_model(candidate: dict, index: int) -> str:
    return str(
        candidate.get("model_label")
        or candidate.get("model")
        or candidate.get("source_engine")
        or f"model_{index + 1}"
    ).strip()


def _candidate_text(candidate: dict) -> str:
    return str(candidate.get("raw_text", candidate.get("text", "")) or "")


def _lexical_without_punctuation(text: str) -> str:
    import unicodedata
    value = str(text or "")
    return "".join(
        char for char in value
        if not char.isspace() and unicodedata.category(char)[:1] not in {"P", "S"}
    )


def _context_window(items: Sequence[dict], index: int, radius: int = 2) -> list[dict]:
    output: list[dict] = []
    for cursor in range(max(0, index - radius), min(len(items), index + radius + 1)):
        if cursor == index:
            continue
        item = items[cursor]
        text = str(item.get("edited_text", item.get("original_fused_text", "")) or "").strip()
        if not text:
            continue
        output.append({
            "relative": cursor - index,
            "item_id": _item_id(item, cursor),
            "page": int(item.get("page", 0) or 0),
            "text": text[:320],
        })
    return output


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
