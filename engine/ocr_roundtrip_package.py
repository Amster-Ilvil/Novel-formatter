#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lossless external-AI round-trip packages for OCR documents.

The package deliberately separates immutable structure from editable text:

* pages, cover/illustration assets, block order, coordinates, anchors, TOC,
  column IDs and sentence lineage live in ``structure_document``;
* an external model edits only ``edited_text`` fields;
* import validates unique stable IDs and complete coverage, then writes text by
  ID.  It never performs global string replacement, so repeated sentences do
  not create duplicate replacements.

JSON is the canonical representation.  Markdown embeds the same canonical JSON
manifest in a compressed HTML comment and exposes only human-readable editable
sections.  Both formats therefore use exactly the same validator and importer.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
import time
import uuid
import zlib
from pathlib import Path
from typing import Iterable, Sequence

from models.document import Block, BlockType, UnifiedDocument
from core.multi_ocr_roles import MULTI_OCR_ROLE_SCHEMA, SUPPORTED_MULTI_OCR_ROLE_SCHEMAS

try:
    import orjson as _orjson
except Exception:  # optional fast JSON clone path
    _orjson = None

SCHEMA = "novel_formatter.ocr_roundtrip.v2"
LEGACY_SCHEMAS = frozenset({"novel_formatter.ocr_roundtrip.v1"})
SUPPORTED_SCHEMAS = frozenset({SCHEMA, *LEGACY_SCHEMAS})
MODE_SINGLE = "single_ocr"
MODE_MULTI = "multi_model_fusion"
_TEXT_TYPES = {
    BlockType.PARAGRAPH,
    BlockType.DIALOGUE,
    BlockType.CHAPTER,
    BlockType.SECTION,
    BlockType.RUBY,
    BlockType.FOOTNOTE,
    BlockType.TOC_ENTRY,
}
_MD_MANIFEST_RE = re.compile(
    r"<!--\s*NFRT_MANIFEST_ZLIB_BASE64:([A-Za-z0-9+/=\r\n]+?)\s*-->",
    re.DOTALL,
)
_MD_EDIT_RE = re.compile(
    r"<!--\s*NFRT_EDIT_BEGIN\s+([^\s>]+)\s*-->\r?\n"
    r"(.*?)\r?\n<!--\s*NFRT_EDIT_END\s+\1\s*-->",
    re.DOTALL,
)
_MD_DELETE_MARKER = "<!-- NFRT_DELETE_INTENTIONALLY -->"


class RoundtripPackageError(ValueError):
    """A package is incomplete, duplicated, malformed, or structurally unsafe."""


def _explicit_bool(value, *, field: str = "布尔字段") -> bool:
    """Parse only explicit JSON-like booleans.

    Python treats every non-empty string as true, so an externally edited
    ``"false"`` used to become an intentional deletion.  Accept the common
    structured-output spellings but reject ambiguous values instead of silently
    changing the book.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, float) and value in (0.0, 1.0):
        return bool(int(value))
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"true", "1", "yes"}:
            return True
        if token in {"false", "0", "no", ""}:
            return False
    raise RoundtripPackageError(f"{field} 必须是明确的 true/false 或 0/1。")


def _json_bytes(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value) -> str:
    data = value if isinstance(value, (bytes, bytearray)) else _json_bytes(value)
    return hashlib.sha256(data).hexdigest()


def _json_detached(value):
    """Return a detached JSON-shaped value without Python object-graph deepcopy."""
    try:
        if _orjson is not None:
            return _orjson.loads(_orjson.dumps(value))
        return json.loads(json.dumps(value, ensure_ascii=False))
    except Exception:
        # Package/document payloads are normally JSON-safe.  Preserve support for
        # temporary third-party extension objects instead of failing hard.
        return copy.deepcopy(value)


def _safe_metadata(value) -> dict:
    return copy.deepcopy(value) if isinstance(value, dict) else {}


def _finite_float(value, default=0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _bbox_dict(block: Block | None):
    bbox = getattr(block, "bbox", None) if block is not None else None
    if bbox is None:
        return None
    return {
        "x": _finite_float(getattr(bbox, "x", 0.0)),
        "y": _finite_float(getattr(bbox, "y", 0.0)),
        "w": _finite_float(getattr(bbox, "w", 0.0)),
        "h": _finite_float(getattr(bbox, "h", 0.0)),
    }


def _column_geometry_snapshot(doc: UnifiedDocument) -> dict[str, dict]:
    """Return deterministic per-column geometry for independent order checks.

    Column OCR deliberately keeps the sentence/column :class:`Block` free of a
    synthetic ``bbox`` and stores the authoritative source geometry in
    ``ocr_review_regions`` instead.  The V5 adjudication package needs that
    geometry to generate evidence crops, so prefer the per-column review region
    and only fall back to ``Block.bbox`` for older/non-column documents.
    """
    raw: list[tuple[int, str, dict, str]] = []
    for block in doc.blocks:
        if block.type not in _TEXT_TYPES:
            continue
        metadata = block.metadata if isinstance(block.metadata, dict) else {}
        values = metadata.get("source_column_ids") or metadata.get("multi_ocr_column_ids") or metadata.get("column_id") or []
        if isinstance(values, str):
            values = [values]
        elif not isinstance(values, (list, tuple, set)):
            values = []
        ids = [str(value) for value in values if str(value)]
        if not ids:
            continue

        region_by_column: dict[str, tuple[int, dict]] = {}
        regions = metadata.get("ocr_review_regions") or []
        if isinstance(regions, dict):
            regions = [regions]
        if isinstance(regions, (list, tuple)):
            for region in regions:
                if not isinstance(region, dict):
                    continue
                column_id = str(region.get("column_id", "") or "")
                bbox_values = region.get("bbox") or []
                if not column_id or not isinstance(bbox_values, (list, tuple)) or len(bbox_values) < 4:
                    continue
                try:
                    x, y, w, h = (_finite_float(value) for value in bbox_values[:4])
                except Exception:
                    continue
                if w <= 0.0 or h <= 0.0:
                    continue
                region_page = _finite_float(region.get("page"), 0)
                region_by_column[column_id] = (
                    int(region_page) if region_page > 0 else 0,
                    {"x": x, "y": y, "w": w, "h": h},
                )

        fallback_bbox = _bbox_dict(block)
        for column_id in ids:
            region_page, bbox = region_by_column.get(column_id, (0, fallback_bbox))
            if bbox is None:
                continue
            raw.append((region_page or int(getattr(block, "page", 0) or 0), column_id, bbox, str(getattr(block, "id", "") or "")))
    by_page: dict[int, list[tuple[int, str, dict, str]]] = {}
    for entry in raw:
        by_page.setdefault(entry[0], []).append(entry)
    result: dict[str, dict] = {}
    vertical = str(getattr(getattr(doc, "metadata", None), "writing_direction", "") or "vertical-rl").startswith("vertical")
    for page, entries in by_page.items():
        entries = sorted(
            entries,
            key=(lambda entry: (-float(entry[2]["x"] + entry[2]["w"] / 2.0), float(entry[2]["y"])))
            if vertical else (lambda entry: (float(entry[2]["y"]), float(entry[2]["x"]))),
        )
        for rank, (_page, column_id, bbox, block_id) in enumerate(entries):
            result.setdefault(column_id, {
                "column_id": column_id,
                "page": page,
                "bbox": [bbox["x"], bbox["y"], bbox["w"], bbox["h"]],
                "center_x": bbox["x"] + bbox["w"] / 2.0,
                "center_y": bbox["y"] + bbox["h"] / 2.0,
                "reading_rank": rank,
                "source_block_id": block_id,
                "geometry_source": "ocr_block_bbox",
            })
    return result


def _structure_document_dict(doc: UnifiedDocument) -> dict:
    """Return a complete detached skeleton while keeping text as fallback."""
    return _json_detached(doc.to_dict())


def _structure_projection(document_dict: dict) -> dict:
    value = _json_detached(document_dict if isinstance(document_dict, dict) else {})
    value.pop("processing_log", None)
    metadata = value.get("metadata")
    if isinstance(metadata, dict):
        # Processing reports and mutable text-authority flags are not layout.
        for key in list(metadata):
            if key.endswith("_report") or key in {
                "replacement_source_hash",
                "replacement_output_hash",
                "replacement_source_chars",
                "replacement_output_chars",
                "replacement_missing_chars",
                "replacement_extra_chars",
            }:
                metadata.pop(key, None)
    metadata = value.get("metadata")
    if isinstance(metadata, dict):
        records = metadata.get("column_ocr_input_records")
        if isinstance(records, dict):
            for record in records.values():
                if isinstance(record, dict):
                    record.pop("hayai_rejected_segments", None)
    for block in value.get("blocks", []) if isinstance(value.get("blocks"), list) else []:
        if not isinstance(block, dict):
            continue
        block["text"] = ""
        block.pop("ocr_raw", None)
        block.pop("modified_by", None)
        # Candidate texts are editable OCR evidence, not geometry.  IDs, regions,
        # page lineage and image paths remain in the projection.
        meta = block.get("metadata")
        if isinstance(meta, dict):
            for key in list(meta):
                if key in {
                    "source_column_texts",
                    "last_column_text",
                    "candidate_texts",
                    "column_ocr_candidates",
                    "column_hayai_rejected_segments",
                    "multi_ocr_candidates",
                }:
                    meta.pop(key, None)
    return value


def structure_hash(doc_or_dict: UnifiedDocument | dict) -> str:
    data = doc_or_dict.to_dict() if isinstance(doc_or_dict, UnifiedDocument) else doc_or_dict
    return _sha256(_structure_projection(data))


def _layout_projection(doc_or_dict: UnifiedDocument | dict) -> dict:
    data = doc_or_dict.to_dict() if isinstance(doc_or_dict, UnifiedDocument) else doc_or_dict
    value = _structure_projection(data)
    # Book metadata (title, processing mode, audit reports) may legitimately
    # change while the physical OCR layout stays identical.
    value["metadata"] = {}
    # Asset files may be moved while the same book is reopened.  Geometry,
    # IDs, page types, anchors, dimensions and ordering remain authoritative;
    # absolute paths are excluded only from the current-book compatibility hash.
    for page in value.get("pages", []) if isinstance(value.get("pages"), list) else []:
        if isinstance(page, dict):
            page["image_path"] = ""
    for block in value.get("blocks", []) if isinstance(value.get("blocks"), list) else []:
        if not isinstance(block, dict):
            continue
        block["image_path"] = ""
        meta = block.get("metadata")
        if isinstance(meta, dict):
            structural_keys = {
                "column_id", "source_column_ids", "multi_ocr_column_ids",
                "ocr_review_regions", "source_pages", "page_type",
                "placement_required", "column_count", "ocr_review_column_count",
                "atomic_ocr_sentence", "column_sentence_reflow",
                "chapter_title_atomic", "ocr_review_layout",
                "ocr_review_lineage_missing", "ocr_review_lineage_approximate",
            }
            block["metadata"] = {
                key: ("" if "path" in key.lower() else copy.deepcopy(value))
                for key, value in meta.items()
                if key in structural_keys
            }
    return value


def layout_hash(doc_or_dict: UnifiedDocument | dict) -> str:
    return _sha256(_layout_projection(doc_or_dict))


def _asset_manifest(doc: UnifiedDocument) -> list[dict]:
    assets: list[dict] = []
    for page in doc.pages:
        if not str(getattr(page, "image_path", "") or ""):
            continue
        page_type = getattr(getattr(page, "page_type", None), "value", str(getattr(page, "page_type", "")))
        assets.append({
            "kind": "page",
            "page_no": int(getattr(page, "page_no", 0) or 0),
            "page_type": page_type,
            "is_cover": page_type == BlockType.COVER.value,
            "image_path": str(getattr(page, "image_path", "") or ""),
            "width": int(getattr(page, "width", 0) or 0),
            "height": int(getattr(page, "height", 0) or 0),
            "bbox_normalized": [0.0, 0.0, 1.0, 1.0],
        })
    for order, block in enumerate(doc.blocks):
        if block.type != BlockType.IMAGE_REF and not str(getattr(block, "image_path", "") or ""):
            continue
        if not str(getattr(block, "image_path", "") or ""):
            continue
        assets.append({
            "kind": "block",
            "block_id": str(block.id or ""),
            "block_order": order,
            "page": int(getattr(block, "page", 0) or 0),
            "block_type": block.type.value,
            "image_path": str(block.image_path or ""),
            "image_anchor": str(block.image_anchor or ""),
            "bbox": _bbox_dict(block),
            "metadata": _safe_metadata(block.metadata),
        })
    return assets


def _format_manifest(doc: UnifiedDocument) -> dict:
    return {
        "page_order": [
            {
                "page_no": int(getattr(page, "page_no", 0) or 0),
                "page_type": getattr(getattr(page, "page_type", None), "value", str(getattr(page, "page_type", ""))),
                "image_path": str(getattr(page, "image_path", "") or ""),
                "width": int(getattr(page, "width", 0) or 0),
                "height": int(getattr(page, "height", 0) or 0),
                "bbox_normalized": [0.0, 0.0, 1.0, 1.0],
            }
            for page in doc.pages
        ],
        "block_order": [
            {
                "order": index,
                "block_id": str(block.id or ""),
                "block_type": block.type.value,
                "page": int(getattr(block, "page", 0) or 0),
                "bbox": _bbox_dict(block),
                "reading_order": int(getattr(block, "reading_order", 0) or 0),
                "chapter_index": int(getattr(block, "chapter_index", 0) or 0),
                "image_path": str(getattr(block, "image_path", "") or ""),
                "image_anchor": str(getattr(block, "image_anchor", "") or ""),
                "column_ids": _metadata_list(block.metadata, "source_column_ids"),
            }
            for index, block in enumerate(doc.blocks)
        ],
        "toc": [entry.to_dict() for entry in doc.toc],
    }


def _book_summary(doc: UnifiedDocument) -> dict:
    return {
        "title": str(getattr(doc.metadata, "title", "") or ""),
        "author": str(getattr(doc.metadata, "author", "") or ""),
        "language": str(getattr(doc.metadata, "language", "") or ""),
        "source_engine": str(getattr(doc.metadata, "source_engine", "") or ""),
        "page_count": len(doc.pages),
        "block_count": len(doc.blocks),
        "text_block_count": sum(1 for block in doc.blocks if block.type in _TEXT_TYPES),
        "asset_count": len(_asset_manifest(doc)),
        "structure_sha256": structure_hash(doc),
        "layout_sha256": layout_hash(doc),
    }


def _base_package(doc: UnifiedDocument, mode: str) -> dict:
    return {
        "schema": SCHEMA,
        "mode": mode,
        "package_id": uuid.uuid4().hex,
        "created_at_unix": int(time.time()),
        "book": _book_summary(doc),
        "instructions": {
            "editable_field": "edited_text",
            "do_not_change": [
                "schema",
                "mode",
                "package_id",
                "structure_document",
                "structure_sha256",
                "immutable_manifest_sha256",
                "item_id / row_id",
                "block_id",
                "page / bbox / coordinates",
                "assets / cover / illustration paths and anchors",
                "column_ids",
                "physical_column_candidates",
            ],
            "strict_import": (
                "每个 editable_items 条目必须保留且 ID 唯一；只修改 edited_text。"
                "原文非空而需要删除时，必须同时设置 delete_intentionally=true。"
            ),
        },
        "structure_sha256": structure_hash(doc),
        "layout_sha256": layout_hash(doc),
        "structure_document": _structure_document_dict(doc),
        "format_manifest": _format_manifest(doc),
        "assets": _asset_manifest(doc),
    }


def _editable_structure_hash(items: Sequence[dict]) -> str:
    # Hash only the immutable projection.  Do not deepcopy the complete
    # (potentially tens-of-megabytes) package rows just to drop two fields:
    # _sha256 serializes immediately and never mutates nested values.
    immutable = [
        {
            key: value
            for key, value in (raw.items() if isinstance(raw, dict) else ())
            if key not in {"edited_text", "delete_intentionally"}
        }
        for raw in items
    ]
    return _sha256(immutable)


def _immutable_manifest_hash(package: dict) -> str:
    """Protect every non-editable package field without blocking text edits."""
    source = package if isinstance(package, dict) else {}
    # Build a filtered top-level view rather than recursively copying the whole
    # package.  Nested values are serialization inputs only and are never mutated.
    value = {
        key: item
        for key, item in source.items()
        if key != "immutable_manifest_sha256"
    }
    items = source.get("editable_items")
    if isinstance(items, list):
        value["editable_items"] = [
            {
                key: item
                for key, item in (raw.items() if isinstance(raw, dict) else ())
                if key not in {"edited_text", "delete_intentionally"}
            }
            for raw in items
        ]
    return _sha256(value)


def _seal_package(package: dict) -> dict:
    package["immutable_manifest_sha256"] = _immutable_manifest_hash(package)
    return package


def export_single_package(doc: UnifiedDocument) -> dict:
    package = _base_package(doc, MODE_SINGLE)
    items: list[dict] = []
    for block_order, block in enumerate(doc.blocks):
        if block.type not in _TEXT_TYPES or (block.metadata or {}).get("consumed"):
            continue
        block_id = str(block.id or "")
        if not block_id:
            raise RoundtripPackageError(f"第 {block_order + 1} 个正文块没有稳定 block ID，无法安全导出。")
        item_id = f"block:{block_id}"
        text = str(block.text or "")
        items.append({
            "item_id": item_id,
            "block_id": block_id,
            "block_order": block_order,
            "block_type": block.type.value,
            "page": int(getattr(block, "page", 0) or 0),
            "page_index": getattr(block, "page_index", None),
            "page_number": getattr(block, "page_number", None),
            "reading_order": int(getattr(block, "reading_order", 0) or 0),
            "order_in_page": getattr(block, "order_in_page", None),
            "chapter_index": int(getattr(block, "chapter_index", 0) or 0),
            "bbox": _bbox_dict(block),
            "source_column_ids": _metadata_list(block.metadata, "source_column_ids"),
            "original_text": text,
            "original_text_sha256": _sha256(text.encode("utf-8")),
            "edited_text": text,
            "delete_intentionally": False,
        })
    ids = [item["item_id"] for item in items]
    if len(ids) != len(set(ids)):
        raise RoundtripPackageError("正文 block ID 存在重复，无法生成无歧义校对包。")
    package["editable_items"] = items
    package["editable_count"] = len(items)
    package["editable_structure_sha256"] = _editable_structure_hash(items)
    return _seal_package(package)


def _metadata_list(metadata, key: str) -> list[str]:
    if not isinstance(metadata, dict):
        return []
    value = metadata.get(key) or []
    if isinstance(value, str):
        value = [value]
    elif not isinstance(value, (list, tuple, set)):
        return []
    return [str(item) for item in value if str(item)]


def _document_role_metadata(document, model_index: int, label: str) -> dict:
    metadata = getattr(document, "metadata", None)
    raw = getattr(metadata, "__dict__", {}) if metadata is not None else {}
    if not isinstance(raw, dict):
        raw = {}
    role = str(raw.get("multi_ocr_role", "") or "").strip()
    source_engine = str(
        raw.get("source_engine", "")
        or getattr(metadata, "source_engine", "")
        or ""
    ).strip()
    try:
        from core.multi_ocr_roles import ROLE_LABELS
        role_label = str(ROLE_LABELS.get(role, role) or role)
    except Exception:
        role_label = role
    granularity = {
        "column": "column",
        "page": "page",
        "page2": "page",
        "page3": "page",
        "sentence": "column",
        "review1": "column_review",
        "review2": "column_review",
        "review3": "column_review",
    }.get(role, "")
    return {
        "model_index": int(model_index),
        "model_label": str(label or f"模型{model_index + 1}"),
        "role": role,
        "role_label": role_label,
        "source_engine": source_engine,
        "input_granularity": granularity,
        "role_schema": int(raw.get("multi_ocr_role_schema", 0) or 0),
    }


def _row_payload(row, labels: Sequence[str], row_index: int, model_meta: Sequence[dict] | None = None) -> dict:
    texts = [str(value or "") for value in list(getattr(row, "texts", []) or [])]
    # Row IDs are structural. Repair/audit fields stay outside this lineage,
    # so rebuilding or repairing alignment never changes stable row IDs.
    lineage = {
        "primary_unit_index": getattr(row, "primary_unit_index", None),
        "primary_block_index": getattr(row, "primary_block_index", None),
        "primary_block_indices": list(getattr(row, "primary_block_indices", ()) or ()),
        "primary_block_id": str(getattr(row, "primary_block_id", "") or ""),
        "primary_segment_index": int(getattr(row, "primary_segment_index", 0) or 0),
        "insert_before_block_index": getattr(row, "insert_before_block_index", None),
        "column_ids": [str(value) for value in (getattr(row, "column_ids", ()) or ())],
        "atomic": bool(getattr(row, "atomic", False)),
    }
    stable_source = {
        "row_index": row_index,
        "lineage": lineage,
        "block_type": str(getattr(row, "block_type", BlockType.PARAGRAPH.value) or BlockType.PARAGRAPH.value),
        "page": int(getattr(row, "page", 0) or 0),
    }
    row_id = f"row:{row_index:06d}:{_sha256(stable_source)[:16]}"
    chosen = int(getattr(row, "chosen_index", 0) or 0)
    output_property = getattr(row, "output_text", "")
    original_fused = str(output_property() if callable(output_property) else output_property or "")
    if not original_fused:
        original_fused = texts[chosen] if 0 <= chosen < len(texts) else next((text for text in texts if text), "")
    candidates = []
    model_confidences = list(getattr(row, "model_confidences", ()) or ())
    seeded_models = {
        int(value) for value in (getattr(row, "consensus_seeded_models", ()) or ())
        if isinstance(value, (int, float)) or str(value).isdigit()
    }
    model_meta = list(model_meta or [])
    for model_index, text in enumerate(texts):
        confidence = 0.0
        if model_index < len(model_confidences):
            try:
                confidence = float(model_confidences[model_index] or 0.0)
            except (TypeError, ValueError, OverflowError):
                confidence = 0.0
        meta = model_meta[model_index] if model_index < len(model_meta) and isinstance(model_meta[model_index], dict) else {}
        seeded_reuse = model_index in seeded_models
        candidates.append({
            "model_index": model_index,
            "model_label": labels[model_index] if model_index < len(labels) else f"模型{model_index + 1}",
            "model_role": str(meta.get("role", "") or ""),
            "model_role_label": str(meta.get("role_label", "") or ""),
            "source_engine": str(meta.get("source_engine", "") or ""),
            "input_granularity": str(meta.get("input_granularity", "") or ""),
            "text": text,
            "confidence": confidence,
            "text_sha256": _sha256(text.encode("utf-8")),
            "seeded_reuse": seeded_reuse,
            "independently_executed": not seeded_reuse,
        })
    return {
        "row_id": row_id,
        "row_index": row_index,
        "block_type": stable_source["block_type"],
        "page": stable_source["page"],
        **lineage,
        "recommended_model_index": chosen,
        "model_confidences": [float(value or 0.0) for value in model_confidences],
        "confidence": float(getattr(row, "confidence", 0.0) or 0.0),
        "reason": str(getattr(row, "reason", "") or ""),
        "warnings": [str(value) for value in (getattr(row, "warnings", ()) or ())],
        "alignment_repaired": bool(getattr(row, "alignment_repaired", False)),
        "alignment_notes": [str(value) for value in (getattr(row, "alignment_notes", ()) or ())],
        "alignment_status": str(getattr(row, "alignment_status", "unreviewed") or "unreviewed"),
        "sentence_group_id": str(getattr(row, "sentence_group_id", "") or ""),
        "repair_reason": str(getattr(row, "repair_reason", "") or ""),
        "consensus_seeded_models": [
            int(value) for value in (getattr(row, "consensus_seeded_models", ()) or ())
        ],
        "review_classification": str(getattr(row, "review_classification", "") or ""),
        "character_fused_text": str(getattr(row, "character_fused_text", "") or ""),
        "character_fusion_confidence": float(getattr(row, "character_fusion_confidence", 0.0) or 0.0),
        "character_fusion_reason": str(getattr(row, "character_fusion_reason", "") or ""),
        "character_fusion_warnings": [str(value) for value in (getattr(row, "character_fusion_warnings", ()) or ())],
        "character_fusion_auto_selected": bool(getattr(row, "character_fusion_auto_selected", False)),
        "local_reocr_recommended": bool(getattr(row, "local_reocr_recommended", False)),
        "character_fusion_evidence": copy.deepcopy(getattr(row, "character_fusion_evidence", {}) or {}),
        "consensus_entropy_scores": [float(value) for value in (getattr(row, "consensus_entropy_scores", ()) or ())],
        "consensus_entropy_best_index": int(getattr(row, "consensus_entropy_best_index", -1)),
        "consensus_entropy_min": float(getattr(row, "consensus_entropy_min", 1.0) or 0.0),
        "consensus_entropy_mean": float(getattr(row, "consensus_entropy_mean", 1.0) or 0.0),
        "consensus_entropy_max": float(getattr(row, "consensus_entropy_max", 1.0) or 0.0),
        "consensus_entropy_difficulty": str(getattr(row, "consensus_entropy_difficulty", "insufficient") or "insufficient"),
        "consensus_entropy_review_required": bool(getattr(row, "consensus_entropy_review_required", True)),
        "comparison_equivalence_only": bool(getattr(row, "comparison_equivalence_only", False)),
        "candidates": candidates,
        "original_fused_text": original_fused,
        "edited_text": original_fused,
        "delete_intentionally": False,
    }


def _comparison_payload(comparison) -> dict:
    return {
        "labels": list(getattr(comparison, "labels", []) or []),
        "alignment_mode": str(getattr(comparison, "alignment_mode", "text_many_to_many") or "text_many_to_many"),
        **({"native_geometry_audit": comparison.native_geometry_audit} if getattr(comparison, "native_geometry_audit", None) else {}),
        "exact_rows": int(getattr(comparison, "exact_rows", 0) or 0),
        "provisional_consensus_rows": int(getattr(comparison, "provisional_consensus_rows", 0) or 0),
        "conflict_rows": int(getattr(comparison, "conflict_rows", 0) or 0),
        "low_confidence_rows": int(getattr(comparison, "low_confidence_rows", 0) or 0),
        "insertion_rows": int(getattr(comparison, "insertion_rows", 0) or 0),
        "column_anchored_rows": int(getattr(comparison, "column_anchored_rows", 0) or 0),
        "chapter_atomic_rows": int(getattr(comparison, "chapter_atomic_rows", 0) or 0),
        "alignment_shift_repairs": int(getattr(comparison, "alignment_shift_repairs", 0) or 0),
        "unresolved_empty_cells": int(getattr(comparison, "unresolved_empty_cells", 0) or 0),
        "alignment_revision": int(getattr(comparison, "alignment_revision", 2) or 2),
        "physical_column_source": str(
            getattr(comparison, "physical_column_source", "source_column_primary_texts")
            or "source_column_primary_texts"
        ),
        "true_empty_rows": int(getattr(comparison, "true_empty_rows", 0) or 0),
        "single_model_only_rows": int(getattr(comparison, "single_model_only_rows", 0) or 0),
        "character_fused_rows": int(getattr(comparison, "character_fused_rows", 0) or 0),
        "character_auto_selected_rows": int(getattr(comparison, "character_auto_selected_rows", 0) or 0),
        "local_reocr_rows": int(getattr(comparison, "local_reocr_rows", 0) or 0),
        "high_entropy_rows": int(getattr(comparison, "high_entropy_rows", 0) or 0),
        "unicode_equivalence_rows": int(getattr(comparison, "unicode_equivalence_rows", 0) or 0),
    }


def export_multi_package(
    documents: Sequence[UnifiedDocument],
    labels: Sequence[str],
    comparison,
    *,
    result_lines: Sequence[str] | None = None,
    delete_flags: Sequence[bool] | None = None,
    ruby_overlay_source: UnifiedDocument | dict | None = None,
    glyph_review_evidence: dict | None = None,
) -> dict:
    docs = list(documents or [])
    if len(docs) < 2:
        raise RoundtripPackageError("多模型校对包至少需要两份 OCR 文档。")
    rows = list(getattr(comparison, "rows", []) or [])
    package = _base_package(docs[0], MODE_MULTI)
    safe_labels = [str(value) for value in list(labels or [])[:len(docs)]]
    while len(safe_labels) < len(docs):
        safe_labels.append(f"模型{len(safe_labels) + 1}")
    model_role_metadata = [
        _document_role_metadata(doc, index, safe_labels[index])
        for index, doc in enumerate(docs)
    ]
    allowed_roles = {"column", "page", "sentence", "review1", "review2", "review3", "page2", "page3"}
    roles = [str(item.get("role", "") or "") for item in model_role_metadata]
    if any(int(item.get("role_schema", 0) or 0) not in SUPPORTED_MULTI_OCR_ROLE_SCHEMAS for item in model_role_metadata):
        supported = "/".join(str(value) for value in sorted(SUPPORTED_MULTI_OCR_ROLE_SCHEMAS))
        raise RoundtripPackageError(f"当前多模型校对包要求显式 role_schema={supported}；不兼容旧无角色会话。")
    if any(role not in allowed_roles for role in roles) or len(set(roles)) != len(roles):
        raise RoundtripPackageError("当前多模型校对包要求唯一且有效的六角色模型槽位。")
    if any(not str(item.get("source_engine", "") or "") for item in model_role_metadata):
        raise RoundtripPackageError("当前多模型校对包缺少 source_engine。")
    if any(not str(item.get("input_granularity", "") or "") for item in model_role_metadata):
        raise RoundtripPackageError("当前多模型校对包缺少 input_granularity。")
    items = [_row_payload(row, safe_labels, index, model_role_metadata) for index, row in enumerate(rows)]
    package["multi_ocr_role_schema"] = max([int(item.get("role_schema", 0) or 0) for item in model_role_metadata] or [0])
    package["multi_ocr_model_roles"] = copy.deepcopy(model_role_metadata)
    package["multi_ocr_roles_executed"] = [
        str(item.get("role", "") or "") for item in model_role_metadata if str(item.get("role", "") or "")
    ]
    package["multi_ocr_engines_executed"] = [
        str(item.get("source_engine", "") or "") for item in model_role_metadata
    ]
    from engine.multi_ocr_compare import physical_column_text_snapshot
    physical_snapshots: list[tuple[dict[str, str], str]] = [
        physical_column_text_snapshot(doc, primary=docs[0] if getattr(comparison, "native_geometry_audit", {}).get("shared_column_geometry") else None) for doc in docs
    ]
    geometry_snapshots: list[dict[str, dict]] = [_column_geometry_snapshot(doc) for doc in docs]
    # Per-source evidence stays separate from accepted text and geometry.
    rejected_snapshots = [
        getattr(getattr(doc, "metadata", None), "column_ocr_input_records", {}) or {}
        for doc in docs
    ]
    for item in items:
        column_ids = [str(value) for value in (item.get("column_ids") or [])]
        item["physical_column_candidates"] = []
        for model_index, ((snapshot, source), label) in enumerate(
            zip(physical_snapshots, safe_labels)
        ):
            fragments = [str(snapshot.get(column_id, "") or "") for column_id in column_ids]
            geometry = [copy.deepcopy(geometry_snapshots[model_index].get(column_id)) for column_id in column_ids]
            geometry = [value for value in geometry if isinstance(value, dict)]
            meta = model_role_metadata[model_index] if model_index < len(model_role_metadata) else {}
            item["physical_column_candidates"].append({
                "model_index": model_index,
                "model_label": label,
                "model_role": str(meta.get("role", "") or ""),
                "model_role_label": str(meta.get("role_label", "") or ""),
                "source_engine": str(meta.get("source_engine", "") or ""),
                "input_granularity": str(meta.get("input_granularity", "") or ""),
                "source": source,
                "column_texts": fragments,
                "column_text_sha256": _sha256(fragments),
                "column_geometry": geometry,
                "rejected_ocr_segments": [
                    {"column_id": column_id, "segments": copy.deepcopy(
                        (rejected_snapshots[model_index].get(column_id) or {}).get("hayai_rejected_segments")
                    )}
                    for column_id in column_ids
                    if isinstance(rejected_snapshots[model_index], dict)
                    and isinstance(rejected_snapshots[model_index].get(column_id), dict)
                    and (rejected_snapshots[model_index][column_id].get("hayai_rejected_segments") or [])
                ],
            })
        item["column_geometry"] = copy.deepcopy(
            [geometry_snapshots[0].get(column_id) for column_id in column_ids if geometry_snapshots and geometry_snapshots[0].get(column_id)]
        )
        # V5 visual evidence crops consume one row-level bbox.  Preserve the
        # exact union of the primary model's physical-column review regions so
        # a sentence spanning one or more columns can always be mapped back to
        # its source page even when the sentence Block itself has no bbox.
        geometry_boxes = [
            value.get("bbox") for value in item["column_geometry"]
            if isinstance(value, dict) and isinstance(value.get("bbox"), (list, tuple)) and len(value.get("bbox")) >= 4
        ]
        if geometry_boxes and len({value["page"] for value in item["column_geometry"]}) == 1:
            left = min(float(box[0]) for box in geometry_boxes)
            top = min(float(box[1]) for box in geometry_boxes)
            right = max(float(box[0]) + float(box[2]) for box in geometry_boxes)
            bottom = max(float(box[1]) + float(box[3]) for box in geometry_boxes)
            if right > left and bottom > top:
                item["source_bbox"] = [left, top, right - left, bottom - top]
    if result_lines is None and delete_flags is not None:
        raise RoundtripPackageError("delete_flags 只能与 result_lines 一起导出。")
    if result_lines is not None:
        values = list(result_lines)
        if len(values) != len(items):
            raise RoundtripPackageError(
                f"融合文本必须与对齐结果同为 {len(items)} 句，当前为 {len(values)} 句。"
            )
        raw_flags = list(delete_flags) if delete_flags is not None else [False] * len(items)
        if len(raw_flags) != len(items):
            raise RoundtripPackageError(
                f"有意删除标记必须与对齐结果同为 {len(items)} 项，当前为 {len(raw_flags)} 项。"
            )
        flags = [
            _explicit_bool(value, field=f"第 {index + 1} 行的 delete_intentionally")
            for index, value in enumerate(raw_flags)
        ]
        for item, text, delete_intentionally in zip(items, values, flags):
            item["original_fused_text"] = str(text or "")
            item["edited_text"] = str(text or "")
            item["delete_intentionally"] = delete_intentionally
    row_ids = [item["row_id"] for item in items]
    if len(row_ids) != len(set(row_ids)):
        raise RoundtripPackageError("多模型对齐行 ID 重复，无法安全导出。")
    model_sources = []
    for index, (doc, label) in enumerate(zip(docs, safe_labels)):
        snapshot, source = physical_snapshots[index]
        ordered_text = "\n".join(
            str(item["candidates"][index]["text"] or "")
            for item in items
            if index < len(item.get("candidates") or [])
        )
        model_sources.append({
            "model_index": index,
            "model_label": label,
            "source_engine": str(getattr(doc.metadata, "source_engine", "") or ""),
            "metadata": copy.deepcopy(doc.metadata.to_dict()),
            "page_count": len(doc.pages),
            "block_count": len(doc.blocks),
            "aligned_sentence_count": len(items),
            "aligned_text_sha256": _sha256(ordered_text.encode("utf-8")),
            "layout_sha256": layout_hash(doc),
            "physical_column_source": source,
            "physical_column_count": len(snapshot),
            "physical_column_text_count": sum(
                1 for value in snapshot.values() if str(value or "").strip()
            ),
        })
    if ruby_overlay_source is not None:
        from adapters.findtext_centernet_ruby import extract_ruby_overlay
        ruby_overlay = extract_ruby_overlay(ruby_overlay_source)
        if ruby_overlay.get("blocks"):
            package["ruby_overlay"] = ruby_overlay
            package["instructions"]["do_not_change"].append("ruby_overlay")
    package.update({
        "model_labels": safe_labels,
        # Every model's complete aligned text is already present in each row's
        # candidates.  Keep model metadata/sums here instead of duplicating
        # three full 300-page documents and making the AI package enormous.
        "model_sources": model_sources,
        "comparison": _comparison_payload(comparison),
        "editable_items": items,
        "editable_count": len(items),
    })
    package["editable_structure_sha256"] = _editable_structure_hash(items)
    if glyph_review_evidence is not None:
        from engine.glyph_adjudication_evidence import SCHEMA as GLYPH_SCHEMA
        if glyph_review_evidence.get("schema") != GLYPH_SCHEMA:
            raise RoundtripPackageError("字形证据库格式不兼容。")
        package["glyph_review_evidence"] = copy.deepcopy(glyph_review_evidence)
    return _seal_package(package)


def _validate_common(
    package: dict,
    expected_mode: str | None = None,
    *,
    validate_editable_structure: bool = True,
    validate_immutable_manifest: bool = True,
) -> None:
    if not isinstance(package, dict):
        raise RoundtripPackageError("校对包根节点必须是 JSON 对象。")
    schema = str(package.get("schema", "") or "")
    if schema not in SUPPORTED_SCHEMAS:
        raise RoundtripPackageError(f"不支持的校对包 schema：{package.get('schema')!r}")
    mode = str(package.get("mode", "") or "")
    if expected_mode and mode != expected_mode:
        raise RoundtripPackageError(f"需要 {expected_mode} 校对包，实际为 {mode or '未知'}。")
    if mode == MODE_MULTI:
        if schema == SCHEMA:
            _validate_current_multi_contract(package)
        else:
            _validate_legacy_multi_contract(package)
    structure = package.get("structure_document")
    if not isinstance(structure, dict):
        raise RoundtripPackageError("校对包缺少 structure_document，无法保留原始版式。")
    expected_hash = str(package.get("structure_sha256", "") or "")
    actual_hash = structure_hash(structure)
    if not expected_hash or actual_hash != expected_hash:
        raise RoundtripPackageError("原始结构、坐标、封面或插图信息已被改动；为避免错版，已拒绝导入。")
    expected_layout_hash = str(package.get("layout_sha256", "") or "")
    if not expected_layout_hash or layout_hash(structure) != expected_layout_hash:
        raise RoundtripPackageError("原始页面/块几何指纹不匹配；为避免错位，已拒绝导入。")
    items = package.get("editable_items")
    if not isinstance(items, list):
        raise RoundtripPackageError("校对包缺少 editable_items。")
    expected_count = int(package.get("editable_count", len(items)) or 0)
    if expected_count != len(items):
        raise RoundtripPackageError(
            f"校对条目不完整：应有 {expected_count} 条，当前只有 {len(items)} 条。"
        )
    if validate_editable_structure:
        _validate_editable_structure(package)
    if validate_immutable_manifest:
        _validate_immutable_manifest(package)



def _validate_legacy_multi_contract(package: dict) -> None:
    """Safely import sealed v1 multi-model packages without inventing role metadata.

    v1 predates explicit role schemas, but it already seals model order, labels,
    candidate text hashes, the structure document and the immutable manifest.
    Accept it only when those original invariants are intact.  New exports remain
    v2; this is read/import compatibility for existing user projects.
    """
    labels = package.get("model_labels")
    if not isinstance(labels, list) or len(labels) < 2:
        raise RoundtripPackageError("旧版多模型校对包缺少有效 model_labels。")
    labels = [str(value or "") for value in labels]
    if any(not value for value in labels):
        raise RoundtripPackageError("旧版多模型校对包包含空模型标签。")

    sources = package.get("model_sources")
    if sources is not None:
        if not isinstance(sources, list) or len(sources) != len(labels):
            raise RoundtripPackageError("旧版多模型校对包的 model_sources 与模型标签数量不一致。")
        for expected_index, source in enumerate(sources):
            if not isinstance(source, dict):
                raise RoundtripPackageError("旧版多模型校对包包含无效 model_source。")
            if int(source.get("model_index", -1)) != expected_index:
                raise RoundtripPackageError("旧版多模型校对包的 model_source 顺序已改变。")
            source_label = str(source.get("model_label", "") or "")
            if source_label and source_label != labels[expected_index]:
                raise RoundtripPackageError("旧版多模型校对包的 model_source 标签已改变。")

    items = package.get("editable_items") or []
    if not isinstance(items, list):
        raise RoundtripPackageError("旧版多模型校对包缺少 editable_items。")
    for item in items:
        if not isinstance(item, dict):
            raise RoundtripPackageError("旧版多模型校对包存在非对象校对行。")
        row_id = str(item.get("row_id", "") or "")
        if not row_id:
            raise RoundtripPackageError("旧版多模型校对包存在缺少 row_id 的校对行。")
        candidates = item.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != len(labels):
            raise RoundtripPackageError(f"旧版多模型校对包行 {row_id} 的候选数与模型数不一致。")
        for expected_index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict) or int(candidate.get("model_index", -1)) != expected_index:
                raise RoundtripPackageError(f"旧版多模型校对包行 {row_id} 的候选模型顺序已改变。")
            candidate_label = str(candidate.get("model_label", "") or "")
            if candidate_label and candidate_label != labels[expected_index]:
                raise RoundtripPackageError(f"旧版多模型校对包行 {row_id} 的候选模型标签已改变。")
            text = str(candidate.get("text", "") or "")
            expected_text_hash = str(candidate.get("text_sha256", "") or "")
            if expected_text_hash and _sha256(text) != expected_text_hash:
                # Legacy v1 stored SHA-256 of UTF-8 text bytes, not JSON encoding.
                if hashlib.sha256(text.encode("utf-8")).hexdigest() != expected_text_hash:
                    raise RoundtripPackageError(f"旧版多模型校对包行 {row_id} 的候选文本已改变。")

def _validate_current_multi_contract(package: dict) -> None:
    if int(package.get("multi_ocr_role_schema", 0) or 0) not in SUPPORTED_MULTI_OCR_ROLE_SCHEMAS:
        supported = "/".join(str(value) for value in sorted(SUPPORTED_MULTI_OCR_ROLE_SCHEMAS))
        raise RoundtripPackageError(f"当前多模型校对包要求显式 multi_ocr_role_schema={supported}；不兼容旧无角色格式。")
    roles = package.get("multi_ocr_model_roles")
    if not isinstance(roles, list) or not roles:
        raise RoundtripPackageError("当前多模型校对包缺少 multi_ocr_model_roles。")
    allowed = {"column", "page", "sentence", "review1", "review2", "review3", "page2", "page3"}
    seen: set[str] = set()
    for expected_index, meta in enumerate(roles):
        if not isinstance(meta, dict):
            raise RoundtripPackageError("multi_ocr_model_roles 中存在非对象条目。")
        if int(meta.get("model_index", -1)) != expected_index:
            raise RoundtripPackageError("multi_ocr_model_roles 的 model_index 不连续。")
        role = str(meta.get("role", "") or "")
        if role not in allowed or role in seen:
            raise RoundtripPackageError("当前多模型校对包要求唯一且有效的模型角色。")
        if int(meta.get("role_schema", 0) or 0) not in SUPPORTED_MULTI_OCR_ROLE_SCHEMAS:
            supported = "/".join(str(value) for value in sorted(SUPPORTED_MULTI_OCR_ROLE_SCHEMAS))
            raise RoundtripPackageError(f"当前多模型校对包模型 role_schema 必须为 {supported}。")
        if not str(meta.get("source_engine", "") or ""):
            raise RoundtripPackageError("当前多模型校对包模型缺少 source_engine。")
        if not str(meta.get("input_granularity", "") or ""):
            raise RoundtripPackageError("当前多模型校对包模型缺少 input_granularity。")
        seen.add(role)
    items = package.get("editable_items") or []
    for item in items:
        if not isinstance(item, dict):
            raise RoundtripPackageError("当前多模型校对包存在非对象校对行。")
        row_id = str(item.get("row_id", "") or "")
        if not str(item.get("sentence_group_id", "") or ""):
            raise RoundtripPackageError(f"当前多模型校对包行 {row_id or '<unknown>'} 缺少 sentence_group_id。")
        candidates = item.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != len(roles):
            raise RoundtripPackageError(f"当前多模型校对包行 {row_id or '<unknown>'} 的候选数与角色数不一致。")
        for expected_index, (candidate, meta) in enumerate(zip(candidates, roles)):
            if not isinstance(candidate, dict) or int(candidate.get("model_index", -1)) != expected_index:
                raise RoundtripPackageError(f"当前多模型校对包行 {row_id or '<unknown>'} 的候选模型顺序已改变。")
            if str(candidate.get("model_role", "") or "") != str(meta.get("role", "") or ""):
                raise RoundtripPackageError(f"当前多模型校对包行 {row_id or '<unknown>'} 的候选角色不匹配。")
            if str(candidate.get("source_engine", "") or "") != str(meta.get("source_engine", "") or ""):
                raise RoundtripPackageError(f"当前多模型校对包行 {row_id or '<unknown>'} 的候选引擎不匹配。")
            if str(candidate.get("input_granularity", "") or "") != str(meta.get("input_granularity", "") or ""):
                raise RoundtripPackageError(f"当前多模型校对包行 {row_id or '<unknown>'} 的候选输入粒度不匹配。")


def _validate_editable_structure(package: dict) -> None:
    items = package.get("editable_items")
    if not isinstance(items, list):
        raise RoundtripPackageError("校对包缺少 editable_items。")
    expected_editable_hash = str(package.get("editable_structure_sha256", "") or "")
    if not expected_editable_hash or _editable_structure_hash(items) != expected_editable_hash:
        raise RoundtripPackageError(
            "校对条目的 ID、顺序、原文、模型候选或坐标映射已被改动；只允许修改 edited_text。"
        )


def _validate_immutable_manifest(package: dict) -> None:
    expected_hash = str(package.get("immutable_manifest_sha256", "") or "")
    if not expected_hash or _immutable_manifest_hash(package) != expected_hash:
        raise RoundtripPackageError(
            "校对包的模型标签、候选清单、格式清单或其他不可编辑信息已被改动；只允许修改 edited_text。"
        )


def _strict_item_map(items: Iterable[dict], id_key: str) -> dict[str, dict]:
    mapping: dict[str, dict] = {}
    for position, raw in enumerate(items):
        if not isinstance(raw, dict):
            raise RoundtripPackageError(f"第 {position + 1} 个校对条目不是对象。")
        item_id = str(raw.get(id_key, "") or "")
        if not item_id:
            raise RoundtripPackageError(f"第 {position + 1} 个校对条目缺少 {id_key}。")
        if item_id in mapping:
            raise RoundtripPackageError(f"检测到重复 {id_key}：{item_id}。已拒绝重复替换。")
        if "edited_text" not in raw or not isinstance(raw.get("edited_text"), str):
            raise RoundtripPackageError(f"条目 {item_id} 缺少字符串 edited_text。")
        original = str(raw.get("original_text", raw.get("original_fused_text", "")) or "")
        edited = str(raw.get("edited_text", "") or "")
        delete_intentionally = _explicit_bool(
            raw.get("delete_intentionally", False),
            field=f"条目 {item_id} 的 delete_intentionally",
        )
        if original.strip() and not edited.strip() and not delete_intentionally:
            raise RoundtripPackageError(
                f"条目 {item_id} 的 edited_text 为空。若确实要删除，请设置 delete_intentionally=true。"
            )
        mapping[item_id] = raw
    return mapping


def _document_from_dict_lossless(data: dict) -> UnifiedDocument:
    """Restore an isolated document from canonical JSON package data.

    ``structure_document`` is JSON by contract.  A generic ``deepcopy`` of a
    multi-megabyte OCR package recursively visits hundreds of thousands of
    tiny Python containers before ``UnifiedDocument.from_dict`` immediately
    walks them again.  Clone through the JSON representation instead: orjson is
    substantially faster when installed, while stdlib json is a safe fallback.
    Current ``UnifiedDocument.from_dict`` already preserves dynamic Metadata
    fields, so the historical second per-field deepcopy is no longer needed.
    """
    payload = data if isinstance(data, dict) else {}
    try:
        if _orjson is not None:
            detached = _orjson.loads(_orjson.dumps(payload))
        else:
            detached = json.loads(json.dumps(payload, ensure_ascii=False))
    except Exception:
        # Defensive compatibility for callers that bypass the package validator
        # and attach a temporary non-JSON object. Canonical packages never need
        # this slower path.
        detached = copy.deepcopy(payload)
    return UnifiedDocument.from_dict(detached)


def _rebind_assets(base: UnifiedDocument, current: UnifiedDocument | None) -> UnifiedDocument:
    """Prefer currently valid image paths without changing package geometry."""
    if current is None:
        return base
    page_by_no = {int(getattr(page, "page_no", 0) or 0): page for page in current.pages}
    for page in base.pages:
        candidate = page_by_no.get(int(getattr(page, "page_no", 0) or 0))
        if candidate is None:
            continue
        current_path = str(getattr(candidate, "image_path", "") or "")
        base_path = str(getattr(page, "image_path", "") or "")
        if current_path and (Path(current_path).exists() or not base_path or not Path(base_path).exists()):
            page.image_path = current_path
            page.width = int(getattr(candidate, "width", 0) or page.width)
            page.height = int(getattr(candidate, "height", 0) or page.height)

    current_by_id = {str(block.id): block for block in current.blocks if str(getattr(block, "id", "") or "")}
    current_images_by_page: dict[int, list[Block]] = {}
    for block in current.blocks:
        if block.type == BlockType.IMAGE_REF and str(block.image_path or ""):
            current_images_by_page.setdefault(int(getattr(block, "page", 0) or 0), []).append(block)
    for block in base.blocks:
        if block.type != BlockType.IMAGE_REF:
            continue
        candidate = current_by_id.get(str(block.id or ""))
        if candidate is None:
            candidates = current_images_by_page.get(int(getattr(block, "page", 0) or 0), [])
            candidate = next(
                (
                    value for value in candidates
                    if Path(str(value.image_path or "")).name == Path(str(block.image_path or "")).name
                ),
                candidates[0] if len(candidates) == 1 else None,
            )
        if candidate is None:
            continue
        current_path = str(candidate.image_path or "")
        base_path = str(block.image_path or "")
        if current_path and (Path(current_path).exists() or not base_path or not Path(base_path).exists()):
            block.image_path = current_path
    return base


def _validate_required_epub_assets(doc: UnifiedDocument) -> None:
    """Refuse silent cover/illustration loss when rebuilding the EPUB."""
    required: list[tuple[str, str]] = []
    for page in doc.pages:
        page_type = getattr(getattr(page, "page_type", None), "value", str(getattr(page, "page_type", "")))
        if page_type == BlockType.COVER.value:
            required.append(("封面", str(getattr(page, "image_path", "") or "")))
    for block in doc.blocks:
        if block.type in {BlockType.COVER, BlockType.IMAGE_REF, BlockType.ILLUSTRATION}:
            label = "封面" if block.type == BlockType.COVER else "插图"
            required.append((f"{label}块 {block.id}", str(getattr(block, "image_path", "") or "")))
    missing = []
    for label, path in required:
        if not path or not Path(path).is_file():
            missing.append(f"{label}: {path or '路径为空'}")
    if missing:
        preview = "；".join(missing[:3])
        suffix = f"（另有 {len(missing) - 3} 项）" if len(missing) > 3 else ""
        raise RoundtripPackageError(
            f"封面/插图资源文件不可用，已拒绝导入以避免 EPUB 漏图：{preview}{suffix}"
        )


def _sync_toc(doc: UnifiedDocument) -> None:
    """Update titles/indices without rebuilding or dropping special TOC rows."""
    if not doc.toc:
        return
    chapters_by_index: dict[int, list[tuple[int, Block]]] = {}
    for block_index, block in enumerate(doc.blocks):
        if block.type not in {BlockType.CHAPTER, BlockType.SECTION}:
            continue
        chapter_index = int(getattr(block, "chapter_index", 0) or 0)
        chapters_by_index.setdefault(chapter_index, []).append((block_index, block))
    for entry in doc.toc:
        resolved_index = int(getattr(entry, "block_index", -1) or -1)
        block = doc.blocks[resolved_index] if 0 <= resolved_index < len(doc.blocks) else None
        if block is None or block.type not in {BlockType.CHAPTER, BlockType.SECTION}:
            candidates = chapters_by_index.get(int(getattr(entry, "chapter_index", 0) or 0), [])
            if candidates:
                resolved_index, block = candidates[0]
        if block is not None:
            entry.block_index = resolved_index
            entry.title = str(block.text or entry.title)
            if int(getattr(block, "chapter_index", 0) or 0):
                entry.chapter_index = int(block.chapter_index)


def import_single_package(package: dict, *, current_document: UnifiedDocument | None = None) -> UnifiedDocument:
    _validate_common(
        package, MODE_SINGLE,
        validate_editable_structure=False,
        validate_immutable_manifest=False,
    )
    if current_document is not None and layout_hash(current_document) != str(package.get("layout_sha256", "") or ""):
        raise RoundtripPackageError("当前书与校对包的页面、块 ID 或坐标不一致，不能交叉导入。")
    structure = _document_from_dict_lossless(package["structure_document"])
    result = _rebind_assets(structure, current_document)
    item_map = _strict_item_map(package["editable_items"], "item_id")
    expected_ids: list[str] = []
    for block in result.blocks:
        if block.type not in _TEXT_TYPES or (block.metadata or {}).get("consumed"):
            continue
        item_id = f"block:{block.id}"
        expected_ids.append(item_id)
        item = item_map.get(item_id)
        if item is None:
            raise RoundtripPackageError(f"校对包缺少正文条目 {item_id}，为避免漏段已拒绝导入。")
        if str(item.get("block_id", "") or "") != str(block.id or ""):
            raise RoundtripPackageError(f"条目 {item_id} 的 block_id 不匹配。")
        block.text = str(item.get("edited_text", ""))
        if not block.ocr_raw:
            block.ocr_raw = str(item.get("original_text", "") or "")
        if block.text != str(item.get("original_text", "") or ""):
            block.modified_by = "external_ai_roundtrip"
            block.metadata = {
                **_safe_metadata(block.metadata),
                "external_ai_roundtrip": True,
                "external_ai_package_id": str(package.get("package_id", "") or ""),
            }
    extras = sorted(set(item_map) - set(expected_ids))
    if extras:
        raise RoundtripPackageError(f"校对包包含 {len(extras)} 个未知正文 ID；首个为 {extras[0]}。")
    if len(expected_ids) != len(item_map):
        raise RoundtripPackageError("正文条目数量与原始结构不一致。")
    _validate_editable_structure(package)
    _validate_immutable_manifest(package)
    _validate_required_epub_assets(result)
    _sync_toc(result)
    try:
        from adapters.findtext_centernet_ruby import refresh_preserved_ruby, strip_ruby_overlay
        if bool(getattr(getattr(result, "metadata", None), "ruby_preservation_enabled", False)):
            refresh_preserved_ruby(result)
        else:
            strip_ruby_overlay(result, strip_candidate_geometry=False, strip_logs=False)
    except Exception as exc:
        raise RoundtripPackageError(f"Ruby 侧通道恢复失败：{exc}") from exc
    result.metadata.source_engine = f"{result.metadata.source_engine or 'ocr'}+external_ai_roundtrip"
    result.add_log("external_ai_roundtrip", f"严格导入单 OCR 校对包，共 {len(expected_ids)} 个正文块", len(expected_ids))
    return result


def _comparison_from_package(package: dict):
    from engine.multi_ocr_compare import (
        MultiOcrComparison,
        MultiOcrRow,
        _finalize_comparison,
    )

    comp_data = package.get("comparison") or {}
    labels = [str(value) for value in (package.get("model_labels") or comp_data.get("labels") or [])]
    items = list(package.get("editable_items") or [])
    rows: list[MultiOcrRow] = []
    for item in items:
        candidates = item.get("candidates") or []
        if not isinstance(candidates, list):
            raise RoundtripPackageError(f"行 {item.get('row_id')} 的 candidates 不是数组。")
        texts = [str(candidate.get("text", "") or "") for candidate in candidates if isinstance(candidate, dict)]
        raw_model_confidences = item.get("model_confidences") or [
            candidate.get("confidence", 0.0)
            for candidate in candidates if isinstance(candidate, dict)
        ]
        model_confidences = []
        for value in raw_model_confidences if isinstance(raw_model_confidences, (list, tuple)) else []:
            try:
                model_confidences.append(float(value or 0.0))
            except (TypeError, ValueError, OverflowError):
                model_confidences.append(0.0)
        rows.append(MultiOcrRow(
            index=int(item.get("row_index", len(rows)) or 0),
            texts=texts,
            model_confidences=tuple(model_confidences),
            chosen_index=int(item.get("recommended_model_index", 0) or 0),
            confidence=float(item.get("confidence", 0.0) or 0.0),
            reason=str(item.get("reason", "") or ""),
            warnings=tuple(str(value) for value in (item.get("warnings") or [])),
            primary_unit_index=item.get("primary_unit_index"),
            primary_block_index=item.get("primary_block_index"),
            primary_block_indices=tuple(int(value) for value in (item.get("primary_block_indices") or [])),
            primary_block_id=str(item.get("primary_block_id", "") or ""),
            primary_segment_index=int(item.get("primary_segment_index", 0) or 0),
            block_type=str(item.get("block_type", BlockType.PARAGRAPH.value) or BlockType.PARAGRAPH.value),
            page=int(item.get("page", 0) or 0),
            insert_before_block_index=item.get("insert_before_block_index"),
            column_ids=tuple(str(value) for value in (item.get("column_ids") or [])),
            atomic=bool(item.get("atomic", False)),
            alignment_repaired=bool(item.get("alignment_repaired", False)),
            alignment_notes=tuple(str(value) for value in (item.get("alignment_notes") or [])),
            alignment_status=str(item.get("alignment_status", "unreviewed") or "unreviewed"),
            sentence_group_id=str(item.get("sentence_group_id", "") or ""),
            repair_reason=str(item.get("repair_reason", "") or ""),
            consensus_seeded_models=tuple(
                int(value) for value in (item.get("consensus_seeded_models") or [])
            ),
            character_fused_text=str(item.get("character_fused_text", "") or ""),
            character_fusion_confidence=float(item.get("character_fusion_confidence", 0.0) or 0.0),
            character_fusion_reason=str(item.get("character_fusion_reason", "") or ""),
            character_fusion_warnings=tuple(str(value) for value in (item.get("character_fusion_warnings") or [])),
            character_fusion_auto_selected=bool(item.get("character_fusion_auto_selected", False)),
            local_reocr_recommended=bool(item.get("local_reocr_recommended", False)),
            character_fusion_evidence=copy.deepcopy(item.get("character_fusion_evidence") or {}),
            consensus_entropy_scores=tuple(float(value) for value in (item.get("consensus_entropy_scores") or [])),
            consensus_entropy_best_index=int(item.get("consensus_entropy_best_index", -1) if item.get("consensus_entropy_best_index", -1) is not None else -1),
            consensus_entropy_min=float(item.get("consensus_entropy_min", 1.0) or 0.0),
            consensus_entropy_mean=float(item.get("consensus_entropy_mean", 1.0) or 0.0),
            consensus_entropy_max=float(item.get("consensus_entropy_max", 1.0) or 0.0),
            consensus_entropy_difficulty=str(item.get("consensus_entropy_difficulty", "insufficient") or "insufficient"),
            consensus_entropy_review_required=bool(item.get("consensus_entropy_review_required", True)),
            comparison_equivalence_only=bool(item.get("comparison_equivalence_only", False)),
        ))
    comparison = MultiOcrComparison(
        labels=labels,
        rows=rows,
        exact_rows=int(comp_data.get("exact_rows", 0) or 0),
        provisional_consensus_rows=int(comp_data.get("provisional_consensus_rows", 0) or 0),
        conflict_rows=int(comp_data.get("conflict_rows", 0) or 0),
        low_confidence_rows=int(comp_data.get("low_confidence_rows", 0) or 0),
        insertion_rows=int(comp_data.get("insertion_rows", 0) or 0),
        alignment_mode=str(comp_data.get("alignment_mode", "text_many_to_many") or "text_many_to_many"),
        native_geometry_audit=dict(comp_data.get("native_geometry_audit") or {}),
        column_anchored_rows=int(comp_data.get("column_anchored_rows", 0) or 0),
        chapter_atomic_rows=int(comp_data.get("chapter_atomic_rows", 0) or 0),
        alignment_shift_repairs=int(comp_data.get("alignment_shift_repairs", 0) or 0),
        unresolved_empty_cells=int(comp_data.get("unresolved_empty_cells", 0) or 0),
        alignment_revision=int(comp_data.get("alignment_revision", 1) or 1),
        physical_column_source=str(
            comp_data.get("physical_column_source", "source_column_texts")
            or "source_column_texts"
        ),
        true_empty_rows=int(comp_data.get("true_empty_rows", 0) or 0),
        single_model_only_rows=int(comp_data.get("single_model_only_rows", 0) or 0),
        character_fused_rows=int(comp_data.get("character_fused_rows", 0) or 0),
        character_auto_selected_rows=int(comp_data.get("character_auto_selected_rows", 0) or 0),
        local_reocr_rows=int(comp_data.get("local_reocr_rows", 0) or 0),
        high_entropy_rows=int(comp_data.get("high_entropy_rows", 0) or 0),
        unicode_equivalence_rows=int(comp_data.get("unicode_equivalence_rows", 0) or 0),
    )
    _finalize_comparison(comparison)
    return comparison


def import_multi_package(
    package: dict,
    *,
    current_primary: UnifiedDocument | None = None,
) -> tuple[UnifiedDocument, object, list[str]]:
    _validate_common(
        package, MODE_MULTI,
        validate_editable_structure=False,
        validate_immutable_manifest=False,
    )
    if current_primary is not None and layout_hash(current_primary) != str(package.get("layout_sha256", "") or ""):
        raise RoundtripPackageError("当前多模型结构底稿与校对包不一致，不能交叉导入。")
    item_map = _strict_item_map(package["editable_items"], "row_id")
    items = list(package["editable_items"])
    expected_ids = [str(item.get("row_id", "") or "") for item in items]
    if len(expected_ids) != len(item_map):
        raise RoundtripPackageError("多模型行 ID 不唯一。")
    for expected_index, item in enumerate(items):
        if int(item.get("row_index", -1)) != expected_index:
            raise RoundtripPackageError(
                f"第 {expected_index + 1} 行的 row_index 被改变；为避免顺序错乱已拒绝导入。"
            )
    _validate_editable_structure(package)
    _validate_immutable_manifest(package)
    primary = _document_from_dict_lossless(package["structure_document"])
    primary = _rebind_assets(primary, current_primary)
    _validate_required_epub_assets(primary)
    comparison = _comparison_from_package(package)
    if len(comparison.rows) != len(items):
        raise RoundtripPackageError("比较行数与 editable_items 不一致。")
    result_lines: list[str] = []
    delete_flags: list[bool] = []
    for row, row_id in zip(comparison.rows, expected_ids):
        item = item_map[row_id]
        edited = str(item.get("edited_text", ""))
        original = str(item.get("original_fused_text", ""))
        delete_intentionally = _explicit_bool(
            item.get("delete_intentionally", False),
            field=f"条目 {row_id} 的 delete_intentionally",
        )
        # A current session may mark a row alignment_repaired before export.
        # Preserve that repaired candidate only when the external editor left
        # the row untouched; explicit external edits always win.
        if row.alignment_repaired and edited == original and not delete_intentionally:
            result_lines.append(str(row.output_text or ""))
        else:
            result_lines.append(edited)
        delete_flags.append(delete_intentionally)
    from engine.multi_ocr_compare import build_fused_document
    result = build_fused_document(
        primary,
        comparison,
        result_lines,
        delete_flags=delete_flags,
        ruby_overlay_source=package.get("ruby_overlay"),
    )
    result.metadata.source_engine = f"{primary.metadata.source_engine or 'ocr'}+external_ai_multi_fusion"
    result.add_log("external_ai_multi_fusion", f"严格导入多模型融合包，共 {len(items)} 句", len(items))
    return result, comparison, result_lines


def package_to_json(package: dict, *, indent: int = 2) -> str:
    return json.dumps(package, ensure_ascii=False, indent=indent) + "\n"


def _markdown_fence(text: str) -> str:
    longest = max((len(match.group(0)) for match in re.finditer(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def package_to_markdown(package: dict) -> str:
    _validate_common(package)
    # The human-readable sections below are authoritative for edited_text.
    # Keeping edited text in the manifest too makes an untouched MD round-trip
    # exact and allows recovery if a tool strips only the prose around it.
    # _json_bytes is read-only, so copying the full package here only wastes time/memory.
    packed = base64.b64encode(zlib.compress(_json_bytes(package), level=9)).decode("ascii")
    title = str((package.get("book") or {}).get("title", "") or "OCR 校对包")
    mode_text = "多模型 OCR 对比融合" if package.get("mode") == MODE_MULTI else "单 OCR 原格式校对"
    lines = [
        f"# {title} · {mode_text}",
        "",
        "> 只修改每个 `NFRT_EDIT_BEGIN / NFRT_EDIT_END` 之间的文字。",
        "> 确实要删除整条非空正文时，将编辑区内容改为 `<!-- NFRT_DELETE_INTENTIONALLY -->`。",
        "> 不要删除、复制、重排标记，也不要修改 ID、坐标、封面、插图或结构清单。",
        "",
        f"<!-- NFRT_MANIFEST_ZLIB_BASE64:{packed} -->",
        "",
    ]
    for item in package.get("editable_items", []):
        item_id = str(item.get("row_id") or item.get("item_id") or "")
        if package.get("mode") == MODE_MULTI:
            lines.extend([
                f"## 句 {int(item.get('row_index', 0)) + 1} · `{item_id}`",
                f"- 页码：{int(item.get('page', 0) or 0)}",
                f"- 类型：{item.get('block_type', '')}",
                f"- 列 ID：{', '.join(item.get('column_ids') or []) or '无'}",
            ])
            for candidate in item.get("candidates", []):
                text = str(candidate.get("text", "") or "")
                fence = _markdown_fence(text)
                lines.extend([
                    f"### {candidate.get('model_label', '模型候选')}",
                    fence + "text",
                    text,
                    fence,
                ])
        else:
            lines.extend([
                f"## 块 {int(item.get('block_order', 0)) + 1} · `{item_id}`",
                f"- 页码：{int(item.get('page', 0) or 0)}",
                f"- 类型：{item.get('block_type', '')}",
                f"- 坐标：`{json.dumps(item.get('bbox'), ensure_ascii=False)}`",
                f"- 列 ID：{', '.join(item.get('source_column_ids') or []) or '无'}",
            ])
            original = str(item.get("original_text", "") or "")
            fence = _markdown_fence(original)
            lines.extend(["### 原始 OCR", fence + "text", original, fence])
        edited_value = str(item.get("edited_text", "") or "")
        if _explicit_bool(
            item.get("delete_intentionally", False),
            field=f"条目 {item_id} 的 delete_intentionally",
        ) and not edited_value:
            edited_value = _MD_DELETE_MARKER
        lines.extend([
            "### 大模型校对结果（只改这里）",
            f"<!-- NFRT_EDIT_BEGIN {item_id} -->",
            edited_value,
            f"<!-- NFRT_EDIT_END {item_id} -->",
            "",
        ])
    return "\n".join(lines).rstrip() + "\n"


def _loose_json(text: str) -> dict:
    raw = str(text or "").lstrip("\ufeff").strip()
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    if fenced:
        value = json.loads(fenced.group(1))
        if isinstance(value, dict):
            return value
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            value, _end = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and str(value.get("schema", "") or "") in SUPPORTED_SCHEMAS:
            return value
    raise RoundtripPackageError("没有找到有效的 Novel Formatter OCR 校对包 JSON。")


def package_from_markdown(text: str) -> dict:
    match = _MD_MANIFEST_RE.search(str(text or ""))
    if not match:
        raise RoundtripPackageError("Markdown 缺少 NFRT 结构清单，无法安全恢复封面和坐标。")
    try:
        encoded = re.sub(r"\s+", "", match.group(1))
        manifest = json.loads(zlib.decompress(base64.b64decode(encoded)).decode("utf-8"))
    except Exception as exc:
        raise RoundtripPackageError(f"Markdown 结构清单损坏：{exc}") from exc
    _validate_common(manifest)
    edits: dict[str, str] = {}
    for item_id, value in _MD_EDIT_RE.findall(str(text or "")):
        key = str(item_id or "")
        if key in edits:
            raise RoundtripPackageError(f"Markdown 中重复出现校对 ID：{key}")
        edits[key] = value
    id_key = "row_id" if manifest.get("mode") == MODE_MULTI else "item_id"
    expected = [str(item.get(id_key, "") or "") for item in manifest.get("editable_items", [])]
    missing = [item_id for item_id in expected if item_id not in edits]
    extras = [item_id for item_id in edits if item_id not in set(expected)]
    if missing:
        raise RoundtripPackageError(f"Markdown 缺少 {len(missing)} 个校对段；首个为 {missing[0]}。")
    if extras:
        raise RoundtripPackageError(f"Markdown 包含未知校对段：{extras[0]}。")
    for item in manifest.get("editable_items", []):
        value = edits[str(item.get(id_key, "") or "")]
        if value.strip() == _MD_DELETE_MARKER:
            item["edited_text"] = ""
            item["delete_intentionally"] = True
        else:
            item["edited_text"] = value
            item["delete_intentionally"] = False
    return manifest


def load_package(path: str | Path) -> dict:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"文件不存在：{source}")
    text = source.read_text(encoding="utf-8-sig", errors="strict")
    if source.suffix.lower() in {".md", ".markdown"}:
        return package_from_markdown(text)
    data = _loose_json(text)
    from engine.ocr_adjudication_checkpoint import CHECKPOINT_SCHEMA, restore_checkpoint
    if data.get("schema") == CHECKPOINT_SCHEMA:
        return restore_checkpoint(data, source.parent)
    return data


def save_package(package: dict, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() in {".md", ".markdown"}:
        text = package_to_markdown(package)
    else:
        if target.suffix.lower() != ".json":
            target = target.with_suffix(".json")
        text = package_to_json(package)
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target
