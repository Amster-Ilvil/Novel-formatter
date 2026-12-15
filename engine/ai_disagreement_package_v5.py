#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AI repair package v5: adjudicate only genuine multi-model disagreements.

The v5 package deliberately separates three responsibilities:

* OCR engines provide immutable raw candidates.
* deterministic code classifies consensus/disagreement and freezes consensus text.
* an external model may return decisions only for explicitly unlocked item IDs.

EPUB structure is never delegated to the model.  A row-addressable skeleton EPUB
is exported and the bundled standalone tool applies validated decisions by
``data-item-id`` before removing all AI work metadata.
"""
from __future__ import annotations

import copy
import hashlib
import html
import json
import os
import re
import shutil
import stat
import textwrap
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from utils.atomic_io import atomic_output_path
from typing import Any, Iterable, Sequence

from engine import ai_repair_epub as repair
from engine.adjudication_package_common import (
    _sha256_bytes,
    _sha256_text,
    _json_bytes,
    _safe_name,
    _item_id,
    _candidate_model,
    _candidate_text,
    _lexical_without_punctuation,
    _context_window,
    _write_jsonl,
)
from engine.ocr_unicode_standardizer import (
    japanese_ocr_comparison_key,
    normalize_japanese_ocr_text,
)
from engine.consensus_entropy import calculate_consensus_entropy
from engine.adaptive_ocr_ensemble import (
    ModelReliability, decide_ensemble, estimate_model_reliability, model_family,
)
from engine.ocr_adjudication_quality_risks import (
    candidate_contrasts, consensus_scan_reasons, independently_executed, sensitive_contrast,
)
from models.document import UnifiedDocument
from core.multi_ocr_roles import MULTI_OCR_ROLE_SCHEMA, SUPPORTED_MULTI_OCR_ROLE_SCHEMAS

PACKAGE_SCHEMA = "novel_formatter.ai_disagreement_package.v5"
DECISIONS_SCHEMA = "novel_formatter.ai_disagreement_decisions.v3"
SUMMARY_SCHEMA = "novel_formatter.ai_disagreement_summary.v2"
ITEM_INDEX_SCHEMA = "novel_formatter.ai_disagreement_item_index.v2"
CONFLICT_SCHEMA = "novel_formatter.ai_disagreement_conflict_item.v2"
TERMS_SCHEMA = "novel_formatter.ai_disagreement_terms.v2"

PLACEHOLDERS = {"□", "■", "�", "\x00"}
STATUS_TOKENS = ("レベル", "LEVEL", "LV", "技能", "スキル", "装備", "称号", "HP", "MP", "職業")
JAPANESE_RE = re.compile(r"[ぁ-ゟ゠-ヿ一-龯々〆ヵヶ]", re.UNICODE)
JAPANESE_OR_PUNCT_RE = re.compile(r"[ぁ-ゟ゠-ヿ一-龯々〆ヵヶ、。！？：；（）「」『』【】〈〉《》]", re.UNICODE)
JAPANESE_SPACE_RE = re.compile(
    r"(?<=[ぁ-ゟ゠-ヿ一-龯々〆ヵヶ、。！？：；（）「」『』【】〈〉《》])"
    r"[ \t\u3000]+"
    r"(?=[ぁ-ゟ゠-ヿ一-龯々〆ヵヶ、。！？：；（）「」『』【】〈〉《》])"
)
ASCII_JP_PUNCT = str.maketrans({
    "?": "？", "!": "！", ":": "：", ";": "；",
    "(": "（", ")": "）", "[": "［", "]": "］", "{": "｛", "}": "｝",
})
TERM_RE = re.compile(
    r"(?:[ァ-ヶー・]{3,32}|[一-龯々〆ヵヶ]{2,10}(?:・[一-龯々〆ヵヶ]{1,10})?|"
    r"[A-Za-z][A-Za-z0-9_./:+-]{1,30}|(?:レベル|Lv\.?|LEVEL)\s*[0-9０-９]+)",
    re.I,
)
SENSITIVE_NUMBER_RE = re.compile(r"[0-9０-９]+(?:[.,．，][0-9０-９]+)?")


def _is_placeholder(text: str) -> bool:
    value = str(text or "")
    stripped = re.sub(r"\s+", "", value)
    return bool(stripped) and all(char in PLACEHOLDERS for char in stripped)


def _usable_text(text: str) -> bool:
    value = str(text or "").strip()
    return bool(value) and not _is_placeholder(value)


def canonicalize_standard_japanese(text: str) -> tuple[str, list[str]]:
    """Return a conservative standard-Japanese copy plus event labels.

    Raw model output is never overwritten.  This function only composes Unicode
    Japanese characters, normalises line endings, removes layout-only spaces
    between Japanese glyphs, and converts ASCII punctuation when it appears in
    Japanese prose.  Ideographs, kana choice, digits, dashes and vocabulary are
    never rewritten.
    """
    source = str(text or "")
    value, report = normalize_japanese_ocr_text(source)
    events = list(report.counts)
    newline = value.replace("\r\n", "\n").replace("\r", "\n")
    if newline != value:
        events.append("line_endings")
        value = newline
    if JAPANESE_RE.search(value):
        converted = value.translate(ASCII_JP_PUNCT)
        if converted != value:
            events.append("ascii_japanese_punctuation")
            value = converted
        compact = JAPANESE_SPACE_RE.sub("", value)
        if compact != value:
            events.append("layout_space_between_japanese")
            value = compact
    return value, sorted(set(events))


def comparison_key_standard_japanese(text: str) -> str:
    canonical, _events = canonicalize_standard_japanese(text)
    key, _report = japanese_ocr_comparison_key(canonical)
    # Whitespace is layout evidence, not textual disagreement, in physical
    # Japanese columns.  It remains preserved in raw/canonical text.
    return re.sub(r"\s+", "", key)


def _risk_flags(texts: Sequence[str]) -> list[str]:
    joined = "\n".join(str(value or "") for value in texts)
    flags: list[str] = []
    if SENSITIVE_NUMBER_RE.search(joined):
        flags.append("numeric_or_level_content")
    if any(token.casefold() in joined.casefold() for token in STATUS_TOKENS):
        flags.append("status_or_structured_content")
    if re.search(r"[A-Za-z]", joined):
        flags.append("latin_identifier_or_rank")
    if any(char in joined for char in ("□", "■", "�")):
        flags.append("placeholder_candidate")
    if re.search(r"[「『][^」』]{0,240}$", joined):
        flags.append("possibly_unbalanced_quote")
    return flags

_STRUCTURAL_PUNCTUATION = frozenset("「」『』（）［］【】〈〉《》〔〕｛｝……‥―—–─－・")

def _classify_conflict_type(texts: Sequence[str]) -> str:
    usable = [str(value or "") for value in texts if _usable_text(str(value or ""))]
    if len(usable) < 2:
        return "missing_candidate"
    if len(set(usable)) == 1:
        return "none"
    lexical = [_lexical_without_punctuation(value) for value in usable]
    if len(set(lexical)) == 1:
        structural_signatures = [
            "".join(char for char in value if char in _STRUCTURAL_PUNCTUATION)
            for value in usable
        ]
        if len(set(structural_signatures)) > 1:
            return "structural_punctuation_only"
        return "punctuation_or_whitespace_only"
    return "substantive_text"

def _candidate_health(items: Sequence[dict]) -> dict[str, dict]:
    """Return book-local calibration using only independently executed OCR.

    Role-based review documents intentionally reuse canonical seed text for rows
    they did not OCR.  Those structural placeholders must never become votes,
    anchors, availability failures, or model-health penalties.
    """
    labels: list[str] = []
    independent_totals: Counter[str] = Counter()
    structural_totals: Counter[str] = Counter()
    seed_reuse: Counter[str] = Counter()
    usable: Counter[str] = Counter()
    placeholders: Counter[str] = Counter()
    role_by_model: dict[str, str] = {}
    role_label_by_model: dict[str, str] = {}
    engine_by_model: dict[str, str] = {}
    granularity_by_model: dict[str, str] = {}
    row_maps: list[dict[str, str]] = []
    for item in items:
        row: dict[str, str] = {}
        for index, candidate in enumerate(item.get("candidates") or []):
            if not isinstance(candidate, dict):
                continue
            model = _candidate_model(candidate, index)
            if model not in labels:
                labels.append(model)
            structural_totals[model] += 1
            role_by_model.setdefault(model, str(candidate.get("model_role", "") or ""))
            role_label_by_model.setdefault(model, str(candidate.get("model_role_label", "") or ""))
            engine_by_model.setdefault(model, str(candidate.get("source_engine", "") or ""))
            granularity_by_model.setdefault(model, str(candidate.get("input_granularity", "") or ""))
            if not independently_executed(candidate):
                seed_reuse[model] += 1
                continue
            independent_totals[model] += 1
            text = _candidate_text(candidate)
            row[model] = text
            if _usable_text(text):
                usable[model] += 1
            elif _is_placeholder(text):
                placeholders[model] += 1
        row_maps.append(row)

    result: dict[str, dict] = {}
    for model in labels:
        total = independent_totals[model]
        ratio = usable[model] / total if total else 0.0
        if total:
            # Selective review models execute only on unresolved rows.  Calibrate
            # each model on the rows where it actually ran; otherwise thousands
            # of structural seed rows would look like OCR failures and disable it.
            model_rows = [row for row in row_maps if model in row]
            reliability_rows = [[row.get(label, "") for label in labels] for row in model_rows]
            calibrated = estimate_model_reliability(reliability_rows, labels)
            rel = calibrated.get(model, ModelReliability(label=model, family=model_family(model)))
        else:
            rel = ModelReliability(label=model, family=model_family(model), voting_enabled=False, reason="structural_seed_only")
        result[model] = {
            "model": model,
            "family": rel.family,
            "role": role_by_model.get(model, ""),
            "role_label": role_label_by_model.get(model, ""),
            "source_engine": engine_by_model.get(model, ""),
            "input_granularity": granularity_by_model.get(model, ""),
            "candidate_count": total,
            "independent_execution_count": total,
            "structural_presence_count": structural_totals[model],
            "seed_reuse_count": seed_reuse[model],
            "usable_count": usable[model],
            "placeholder_count": placeholders[model],
            "usable_ratio": round(ratio, 6),
            "anchor_count": rel.anchor_count,
            "anchor_correct": rel.anchor_correct,
            "anchor_accuracy": round(rel.anchor_accuracy, 6),
            "anchor_wilson_lower": round(rel.wilson_lower, 6),
            "reliability": round(rel.reliability, 6),
            "voting_enabled": bool(rel.voting_enabled and total > 0),
            "health_status": (
                "healthy_calibrated" if rel.voting_enabled and total > 0
                else "structural_seed_only" if total == 0 and seed_reuse[model] > 0
                else "unhealthy_excluded_from_vote"
            ),
            "health_reason": (
                "no independent OCR execution for this row set; structural seed only"
                if total == 0 and seed_reuse[model] > 0 else rel.reason
            ),
        }
    return result


def _context_text(items: Sequence[dict], index: int, direction: int) -> str:
    cursor = index + direction
    collected: list[str] = []
    while 0 <= cursor < len(items) and len("".join(collected)) < 320:
        text = str(items[cursor].get("edited_text", items[cursor].get("original_fused_text", "")) or "").strip()
        if text:
            if direction < 0:
                collected.insert(0, text)
            else:
                collected.append(text)
        if len(collected) >= 2:
            break
        cursor += direction
    return "\n".join(collected)[-320:] if direction < 0 else "\n".join(collected)[:320]


def _v5_export_options(package: dict) -> dict:
    """Return conservative V5 export filters without changing OCR semantics.

    ``ce_auto_freeze`` is deliberately disabled by default.  Comparison-key
    equivalence is deterministic and may filter Unicode/presentation-only false
    conflicts.  Consensus Entropy is weaker evidence: when explicitly enabled,
    it may only freeze a row whose *existing* authoritative text already belongs
    to the weighted-majority key.  The exporter never rewrites text to make a CE
    decision true.
    """
    raw = package.get("v5_export_options")
    raw = raw if isinstance(raw, dict) else {}
    try:
        threshold = float(raw.get("ce_auto_freeze_threshold", 0.04) or 0.04)
    except (TypeError, ValueError, OverflowError):
        threshold = 0.04
    threshold = max(0.0, min(0.20, threshold))
    return {
        "ce_auto_freeze": bool(raw.get("ce_auto_freeze", False)),
        "ce_auto_freeze_threshold": threshold,
    }


def _existing_authoritative_item_text(item: dict, candidates: Sequence[dict]) -> str:
    """Return current row text without deriving/replacing it from compare keys."""
    current = str(item.get("edited_text", item.get("original_fused_text", "")) or "")
    if _usable_text(current):
        return current
    for candidate in candidates:
        raw = str(candidate.get("raw_text", "") or "")
        if _usable_text(raw):
            return raw
    return current


def build_disagreement_records(package: dict) -> tuple[list[dict], dict]:
    """Classify every editable item and return records plus summary.

    Current development packages are role-aware only. Older generic multi-model
    packages are rejected instead of inferred from labels or candidate order.
    """
    if int(package.get("multi_ocr_role_schema", 0) or 0) not in SUPPORTED_MULTI_OCR_ROLE_SCHEMAS:
        supported = "/".join(str(value) for value in sorted(SUPPORTED_MULTI_OCR_ROLE_SCHEMAS))
        raise ValueError(
            f"当前 V5 裁决包要求显式 multi_ocr_role_schema={supported}；不兼容旧无角色包。"
        )
    executed_roles = [str(v or "") for v in (package.get("multi_ocr_roles_executed") or [])]
    allowed_roles = {"column", "page", "sentence", "review1", "review2", "review3", "page2", "page3"}
    if len(executed_roles) < 2 or len(set(executed_roles)) != len(executed_roles):
        raise ValueError("当前 V5 裁决包要求至少两个唯一模型角色。")
    if any(role not in allowed_roles for role in executed_roles):
        raise ValueError("当前 V5 裁决包包含未知模型角色。")
    items = [item for item in (package.get("editable_items") or []) if isinstance(item, dict)]
    for item in items:
        candidates = [candidate for candidate in (item.get("candidates") or []) if isinstance(candidate, dict)]
        if len(candidates) != len(executed_roles):
            raise ValueError("当前 V5 裁决包候选模型数量与角色计划不一致。")
        for candidate in candidates:
            role = str(candidate.get("model_role", "") or "")
            granularity = str(candidate.get("input_granularity", "") or "")
            if role not in allowed_roles or not granularity:
                raise ValueError("当前 V5 裁决包候选缺少有效 role/input_granularity。")
            if "independently_executed" not in candidate or "seeded_reuse" not in candidate:
                raise ValueError("当前 V5 裁决包候选缺少独立执行/seeded reuse 审计字段。")
    health = _candidate_health(items)
    export_options = _v5_export_options(package)
    records: list[dict] = []
    status_counts: Counter[str] = Counter()
    priority_counts: Counter[str] = Counter()
    conflict_type_counts: Counter[str] = Counter()
    raw_disagreement_items = 0
    normalized_false_conflicts = 0
    substantive_comparison_conflicts = 0
    ce_opt_in_frozen_items = 0

    for index, item in enumerate(items):
        candidates: list[dict] = []
        voting: list[dict] = []
        for candidate_index, candidate in enumerate(item.get("candidates") or []):
            if not isinstance(candidate, dict):
                continue
            model = _candidate_model(candidate, candidate_index)
            raw = _candidate_text(candidate)
            canonical, events = canonicalize_standard_japanese(raw)
            key = comparison_key_standard_japanese(canonical) if _usable_text(raw) else ""
            executed = independently_executed(candidate)
            seeded_reuse = not executed
            candidate_record = {
                "model_index": int(candidate.get("model_index", candidate_index) or candidate_index),
                "model": model,
                "role": str(candidate.get("model_role", "") or health.get(model, {}).get("role", "") or ""),
                "role_label": str(candidate.get("model_role_label", "") or health.get(model, {}).get("role_label", "") or ""),
                "source_engine": str(candidate.get("source_engine", "") or health.get(model, {}).get("source_engine", "") or ""),
                "input_granularity": str(candidate.get("input_granularity", "") or health.get(model, {}).get("input_granularity", "") or ""),
                "raw_text": raw,
                "canonical_text": canonical,
                "compare_key": key,
                "confidence": float(candidate.get("confidence", 0.0) or 0.0),
                "raw_text_sha256": _sha256_text(raw),
                "canonical_text_sha256": _sha256_text(canonical),
                "normalization_events": events,
                "placeholder": _is_placeholder(raw),
                "usable": _usable_text(raw),
                "seeded_reuse": seeded_reuse,
                "independently_executed": executed,
                "eligible_for_vote": (
                    executed
                    and bool(health.get(model, {}).get("voting_enabled", True))
                    and _usable_text(raw)
                ),
            }
            candidates.append(candidate_record)
            if candidate_record["eligible_for_vote"]:
                voting.append(candidate_record)

        reliability_map = {
            model: ModelReliability(
                label=model,
                family=str(info.get("family") or model_family(model)),
                usable_ratio=float(info.get("usable_ratio", 1.0) or 0.0),
                anchor_count=int(info.get("anchor_count", 0) or 0),
                anchor_correct=int(info.get("anchor_correct", 0) or 0),
                anchor_accuracy=float(info.get("anchor_accuracy", 1.0) or 0.0),
                wilson_lower=float(info.get("anchor_wilson_lower", 0.5) or 0.0),
                reliability=float(info.get("reliability", 1.0) or 1.0),
                voting_enabled=bool(info.get("voting_enabled", True)),
                reason=str(info.get("health_reason", "") or ""),
            )
            for model, info in health.items()
        }
        independent_candidates = [candidate for candidate in candidates if candidate["independently_executed"]]
        ensemble = decide_ensemble(
            [candidate["raw_text"] for candidate in independent_candidates],
            [candidate["model"] for candidate in independent_candidates],
            [candidate["confidence"] for candidate in independent_candidates],
            reliability_map,
            verify_sensitive_two_model_agreement=True,
        )
        expected_models = len(independent_candidates)
        usable_models = len(voting)
        ignored_models = [
            c["model"] for c in independent_candidates
            if c["usable"] and not c["eligible_for_vote"]
        ]
        missing_models = [c["model"] for c in independent_candidates if not c["usable"]]
        ce_profile = calculate_consensus_entropy(
            [candidate["raw_text"] for candidate in candidates],
            comparison_keys=[candidate["compare_key"] for candidate in candidates],
            excluded_indices=[i for i, candidate in enumerate(candidates) if not candidate["eligible_for_vote"]],
        )
        conflict_type = _classify_conflict_type([candidate["raw_text"] for candidate in independent_candidates])
        usable_candidates = [candidate for candidate in independent_candidates if candidate["usable"]]
        raw_values = [candidate["raw_text"] for candidate in usable_candidates]
        key_values = [candidate["compare_key"] for candidate in usable_candidates if candidate["compare_key"]]
        raw_disagreement = bool(len(raw_values) >= 2 and len(set(raw_values)) > 1)
        normalized_equivalent = bool(
            raw_disagreement
            and len(key_values) >= 2
            and len(key_values) == len(raw_values)
            and len(set(key_values)) == 1
        )
        substantive_key_conflict = bool(
            raw_disagreement and len(key_values) >= 2 and len(set(key_values)) > 1
        )
        raw_disagreement_items += int(raw_disagreement)
        normalized_false_conflicts += int(normalized_equivalent)
        substantive_comparison_conflicts += int(substantive_key_conflict)

        accepted_text: str | None = None
        status = "missing_candidate"
        action_required = True
        priority = "high"
        reason_codes: list[str] = []

        if ensemble.status in {"exact_consensus", "normalized_consensus"}:
            accepted_text = ensemble.chosen_text
            status = ensemble.status
            action_required = bool(ensemble.requires_more_models or ensemble.requires_review)
            priority = "critical" if ensemble.sensitive and action_required else ("high" if action_required else "none")
            reason_codes.append(ensemble.status)
            if action_required:
                reason_codes.append("sensitive_two_model_agreement_requires_independent_check")
            if missing_models:
                reason_codes.append("other_model_missing_but_reliable_models_agree")
            if ignored_models:
                reason_codes.append("unhealthy_model_excluded_but_reliable_models_agree")
        elif ensemble.status == "majority_consensus":
            accepted_text = ensemble.chosen_text
            status = "majority_consensus"
            action_required = True
            priority = "critical" if ensemble.sensitive else "medium"
            reason_codes.append("minority_candidate_disagrees")
        elif ensemble.status in {"single_candidate", "no_usable_candidate"}:
            status = "missing_candidate"
            action_required = True
            priority = "high"
            reason_codes.append("fewer_than_two_reliable_candidates")
        else:
            status = "full_conflict"
            action_required = True
            priority = "critical" if ensemble.sensitive else "high"
            reason_codes.append("no_independent_model_majority")

        # V2.0 V5 export filter: if the raw OCR strings differ but every usable
        # candidate collapses to exactly the same ephemeral comparison key, this
        # is a Unicode/presentation-only false conflict.  Freeze the *existing*
        # row text; never write the comparison key or silently replace it with a
        # different candidate.  This changes cloud-export scope only -- OCR
        # Compare remains a whole-sentence workflow.
        if normalized_equivalent:
            accepted_text = _existing_authoritative_item_text(item, candidates)
            status = "normalized_consensus"
            action_required = False
            priority = "none"
            reason_codes = list(dict.fromkeys([
                "normalized_consensus_compare_key_equivalent",
                *reason_codes,
            ]))

        current = _existing_authoritative_item_text(item, candidates)
        scan_reasons = consensus_scan_reasons(current)
        pages = {g.get("page") for g in item.get("column_geometry") or [] if g.get("page")}
        if pages and (len(pages) > 1 or item.get("page") not in pages):
            scan_reasons.append("source_columns_span_or_disagree_with_row_page")
        if item.get("alignment_repaired") or item.get("alignment_notes"):
            scan_reasons.append("alignment_requires_visual_review")
        if any(c.get("rejected_ocr_segments") for c in item.get("physical_column_candidates") or []):
            scan_reasons.append("rejected_segment_requires_visual_review")
        if raw_disagreement and any(sensitive_contrast(raw_values[0], value) for value in raw_values[1:]):
            scan_reasons.append("sensitive_glyph_disagreement")
        if scan_reasons:
            if not action_required:
                accepted_text = current
                status = "consensus_needs_scan"
            action_required = True
            priority = "critical"
            reason_codes = list(dict.fromkeys([*scan_reasons, *reason_codes]))

        # A local adjudication may have already resolved this substantive conflict.
        # Such rows remain in the immutable/all-items index for audit, but must not
        # be re-opened as LLM work.  The local result is an overlay, not new OCR evidence.
        local_map = package.get("local_adjudication") if isinstance(package.get("local_adjudication"), dict) else {}
        item_key = _item_id(item, index)
        local_info = item.get("local_adjudication") if isinstance(item.get("local_adjudication"), dict) else local_map.get(item_key)
        if local_info and str(local_info.get("state", "")) in {"AUTO_ACCEPT", "LOCAL_REPAIR"}:
            local_text = str(local_info.get("chosen_text", "") or "")
            if _usable_text(local_text):
                accepted_text = local_text
                status = "local_adjudicated"
                action_required = False
                priority = "none"
                reason_codes = list(dict.fromkeys(["local_adjudicated", *reason_codes]))
        explicit = (package.get("confirmed_review_rows") or {}).get(item_key)
        if item.get("delete_intentionally") or explicit:
            accepted_text = str(item.get("edited_text", "") or "")
            status = "confirmed_review" if explicit else "intentional_delete"
            action_required = False
            priority = "none"
            reason_codes = [status, *reason_codes]

        risk_flags = _risk_flags([candidate["raw_text"] for candidate in independent_candidates])
        if action_required and risk_flags:
            priority = "critical" if any(flag in risk_flags for flag in ("numeric_or_level_content", "status_or_structured_content")) else priority

        # Optional second gate.  Disabled by default because agreement is not
        # correctness.  Even when explicitly enabled we refuse structural
        # punctuation, sensitive/status rows, fewer-than-three independent OCR
        # candidates, or any case where the current authoritative text does not
        # already belong to the weighted-majority comparison key.  Therefore the
        # exporter can reduce cloud work without rewriting the book.
        if (
            action_required
            and False  # Stable Core: majority may never bypass external adjudication.
            and export_options["ce_auto_freeze"]
            and ensemble.status == "majority_consensus"
            and ce_profile.maximum <= export_options["ce_auto_freeze_threshold"]
            and len(voting) >= 3
            and int(ensemble.family_support_count or 0) >= 2
            and not ensemble.sensitive
            and not risk_flags
            and conflict_type not in {"structural_punctuation_only", "missing_candidate"}
        ):
            current_text = _existing_authoritative_item_text(item, candidates)
            current_key = comparison_key_standard_japanese(current_text) if _usable_text(current_text) else ""
            if current_key and current_key == str(ensemble.chosen_key or ""):
                accepted_text = current_text
                status = "ce_majority_consensus_opt_in"
                action_required = False
                priority = "none"
                ce_opt_in_frozen_items += 1
                reason_codes = list(dict.fromkeys([
                    "ce_low_disagreement_opt_in_existing_majority_text",
                    *reason_codes,
                ]))

        if action_required and ce_profile.difficulty == "high" and priority not in {"critical"}:
            priority = "high"
            reason_codes.append("high_consensus_entropy_review_priority")
        provisional = accepted_text if accepted_text is not None else str(item.get("edited_text", item.get("original_fused_text", "")) or "")
        canonical_provisional, provisional_events = canonicalize_standard_japanese(provisional)
        if not action_required:
            routing_hint = "frozen_no_external_model"
        elif conflict_type == "structural_punctuation_only":
            routing_hint = "image_evidence_or_human"
        elif ce_profile.difficulty == "high" or priority == "critical":
            routing_hint = "strong_model_or_human"
        else:
            routing_hint = "local_or_low_cost_model_first"
        candidate_groups: dict[str, dict] = {}
        for candidate in voting:
            group_key = str(candidate.get("compare_key", "") or candidate.get("raw_text", "") or "")
            group = candidate_groups.setdefault(group_key, {
                "compare_key": str(candidate.get("compare_key", "") or ""),
                "representative_text": str(candidate.get("raw_text", "") or ""),
                "models": [], "roles": [], "families": [],
            })
            group["models"].append(candidate["model"])
            if candidate.get("role"):
                group["roles"].append(candidate["role"])
            family = str(health.get(candidate["model"], {}).get("family", "") or model_family(candidate["model"]))
            if family:
                group["families"].append(family)
        evidence_groups = []
        for group in candidate_groups.values():
            group["models"] = list(dict.fromkeys(group["models"]))
            group["roles"] = list(dict.fromkeys(group["roles"]))
            group["families"] = list(dict.fromkeys(group["families"]))
            group["independent_support"] = len(group["models"])
            evidence_groups.append(group)
        evidence_groups.sort(key=lambda group: (-int(group.get("independent_support", 0)), str(group.get("representative_text", ""))))
        independent_usable_count = sum(1 for candidate in independent_candidates if candidate["usable"])
        seeded_reuse_count = sum(1 for candidate in candidates if candidate["seeded_reuse"])

        record = {
            "schema": ITEM_INDEX_SCHEMA,
            "item_id": _item_id(item, index),
            "row_index": int(item.get("row_index", index) or index),
            "page": int(item.get("page", 0) or 0),
            "block_type": str(item.get("block_type", item.get("type", "paragraph")) or "paragraph"),
            "column_ids": [str(value) for value in (item.get("column_ids") or []) if str(value)],
            "status": status,
            "accepted_text": accepted_text,
            "scan_check_reasons": scan_reasons,
            "candidate_contrasts": candidate_contrasts(raw_values) if action_required else [],
            "provisional_text": provisional,
            "provisional_text_sha256": _sha256_text(provisional),
            "canonical_provisional_text": canonical_provisional,
            "model_action_required": action_required,
            "review_priority": priority,
            "routing_hint": routing_hint,
            "reason_codes": reason_codes,
            "risk_flags": risk_flags,
            "conflict_type": conflict_type,
            "comparison_filter": {
                "raw_unique_count": len(set(raw_values)),
                "comparison_key_unique_count": len(set(key_values)),
                "raw_disagreement": raw_disagreement,
                "normalized_consensus_filtered": normalized_equivalent,
                "authoritative_text_rewritten": False,
            },
            "consensus_entropy": {
                "scores": list(ce_profile.scores),
                "best_index": ce_profile.best_index,
                "minimum": ce_profile.minimum,
                "mean": ce_profile.mean,
                "maximum": ce_profile.maximum,
                "active_count": ce_profile.active_count,
                "difficulty": ce_profile.difficulty,
                "review_required": ce_profile.review_required,
                "authority": "diagnostic_only_never_auto_resolves",
            },
            "ensemble_confidence": round(float(ensemble.confidence or 0.0), 6),
            "ensemble_score_margin": round(float(ensemble.score_margin or 0.0), 6),
            "ensemble_family_support_count": int(ensemble.family_support_count or 0),
            "ensemble_reason": str(ensemble.reason or ""),
            "ensemble_warnings": list(ensemble.warnings or ()),
            "usable_voting_candidate_count": usable_models,
            "independent_candidate_count": len(independent_candidates),
            "independent_usable_candidate_count": independent_usable_count,
            "seeded_reuse_candidate_count": seeded_reuse_count,
            "evidence_groups": evidence_groups,
            "evidence_state": {
                "independent_unique_raw_count": len(set(raw_values)),
                "independent_unique_compare_key_count": len(set(key_values)),
                "has_cross_role_evidence": len({c.get("role") for c in independent_candidates if c.get("role")}) >= 2,
                "has_page_evidence": any(c.get("role") in {"page", "page2", "page3"} and c.get("usable") for c in independent_candidates),
                "has_column_evidence": any(c.get("role") == "column" and c.get("usable") for c in independent_candidates),
                "has_sentence_evidence": any(c.get("role") in {"sentence", "review1", "review2", "review3"} and c.get("usable") for c in independent_candidates),
            },
            "expected_model_count": expected_models,
            "missing_models": sorted(set(missing_models)),
            "ignored_unhealthy_models": sorted(set(ignored_models)),
            "candidates": candidates,
            "context_before": _context_text(items, index, -1),
            "context_after": _context_text(items, index, 1),
            "context_window": _context_window(items, index, radius=2),
            "source_bbox": item.get("bbox") or item.get("source_bbox") or [],
            "normalization_events": provisional_events,
            "decision_contract": {
                "editable": action_required,
                "allowed_fields": ["item_id", "selected_text", "source", "confidence", "reason_code", "evidence"],
                "must_not_move_or_merge_item": True,
                "seeded_reuse_is_not_independent_evidence": True,
                "role_metadata_is_immutable": True,
            },
        }
        records.append(record)
        status_counts[status] += 1
        priority_counts[priority] += 1
        conflict_type_counts[conflict_type] += 1

    frozen = [record for record in records if not record["model_action_required"]]
    conflicts = [record for record in records if record["model_action_required"]]
    local_adjudicated = [record for record in records if record.get("status") == "local_adjudicated"]
    summary = {
        "schema": SUMMARY_SCHEMA,
        "package_schema": PACKAGE_SCHEMA,
        "total_items": len(records),
        "frozen_item_count": len(frozen),
        "model_action_required_count": len(conflicts),
        "local_adjudicated_item_count": len(local_adjudicated),
        "status_counts": dict(status_counts),
        "priority_counts": dict(priority_counts),
        "conflict_type_counts": dict(conflict_type_counts),
        "model_health": health,
        "role_evidence": {
            "role_schema": int(package.get("multi_ocr_role_schema", 0) or 0),
            "executed_roles": list(package.get("multi_ocr_roles_executed") or []),
            "model_roles": copy.deepcopy(package.get("multi_ocr_model_roles") or []),
            "seeded_reuse_never_votes": True,
        },
        "comparison_key_filtering": {
            "raw_disagreement_item_count": raw_disagreement_items,
            "normalized_consensus_false_conflict_count": normalized_false_conflicts,
            "substantive_comparison_conflict_count": substantive_comparison_conflicts,
            "normalized_false_conflict_ratio": round(
                normalized_false_conflicts / raw_disagreement_items, 6
            ) if raw_disagreement_items else 0.0,
            "benefit_band": (
                "high" if raw_disagreement_items and normalized_false_conflicts / raw_disagreement_items >= 0.30
                else "worthwhile" if raw_disagreement_items and normalized_false_conflicts / raw_disagreement_items >= 0.25
                else "low"
            ),
            "rule": "comparison-key equivalent rows are frozen without rewriting authoritative text",
        },
        "ce_export_filter": {
            "enabled": export_options["ce_auto_freeze"],
            "threshold": export_options["ce_auto_freeze_threshold"],
            "frozen_item_count": ce_opt_in_frozen_items,
            "default": "disabled",
            "safety": "never rewrites text; structural punctuation/sensitive/missing-candidate rows excluded",
        },
        "frozen_item_ids_sha256": _sha256_text("\n".join(record["item_id"] for record in frozen)),
        "editable_item_ids_sha256": _sha256_text("\n".join(record["item_id"] for record in conflicts)),
        "classification_policy": {
            "exact_or_normalized_two_model_agreement_with_failed_model": "freeze",
            "healthy_model_majority_with_real_minority_text": "external_adjudication",
            "all_reliable_candidates_disagree": "external_adjudication",
            "fewer_than_two_reliable_candidates": "external_adjudication",
            "globally_unhealthy_model_threshold": "at least 50 candidates and usable ratio below 0.35",
            "book_local_reliability_gate": "exclude when at least 30 independent anchors and anchor accuracy below 0.55",
            "correlated_family_vote": "second recognizer from the same OCR family contributes only 0.35 vote",
            "sensitive_two_model_agreement": "requires independent verification before freezing",
            "normalized_consensus_export_filter": "identical comparison keys freeze the existing row text unless the original scan has to be checked",
            "consensus_entropy": "diagnostic/routing by default; optional ce_auto_freeze is explicit, conservative, and never rewrites OCR text",
            "ordinary_multi_model_conflict": "remains whole-sentence until explicit external-Paddle local adjudication",
            "role_based_evidence": "column/page/sentence/review roles remain distinct evidence sources",
            "seeded_review_rows": "canonical seed reuse preserves structure only and never counts as an independent OCR vote",
        },
    }
    return records, summary


def _export_conflict_crops(folder: Path, package: dict, records: Sequence[dict], primary_doc) -> tuple[dict[str, str], list[dict]]:
    output: dict[str, str] = {}
    omissions: list[dict] = []
    from engine.multi_ocr_compare import build_fused_document
    from engine.ocr_image_text_review import _review_layout_sidecar_path, build_review_entries, render_review_image
    from engine.ocr_roundtrip_package import _comparison_from_package
    from engine.ocr_visual_batch_adjudicator import _evidence_coverage_issues

    items = package["editable_items"]
    fused = build_fused_document(
        primary_doc, _comparison_from_package(package),
        [str(item.get("edited_text", "") or "") for item in items],
        delete_flags=[item.get("delete_intentionally") is True for item in items],
    )
    entries = {entry.source_row_index: entry for entry in build_review_entries(fused) if entry.source_row_index >= 0}
    evidence_dir = folder / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        if not record["model_action_required"]:
            continue
        item_id = record["item_id"]
        page = int(record.get("page", 0) or 0)
        entry = entries.get(record["row_index"])
        issues = _evidence_coverage_issues(entry) if entry else ["missing_source_regions"]
        if issues:
            omissions.append({"item_id": item_id, "page": page, "reason": ",".join(issues)})
            continue
        filename = f"{record['row_index']:06d}_{hashlib.sha1(item_id.encode('utf-8')).hexdigest()[:10]}.png"
        target = evidence_dir / filename
        try:
            rendered = render_review_image(entry, target, source_pixels=True)
            if not rendered or not target.is_file():
                omissions.append({"item_id": item_id, "page": page, "reason": "source_crop_unavailable"})
                continue
            _review_layout_sidecar_path(target).unlink(missing_ok=True)
            output[item_id] = f"evidence/{filename}"
            record["scan_pages"] = list(entry.pages or (entry.page,))
        except Exception as exc:
            omissions.append({"item_id": item_id, "page": page, "reason": f"crop_failed:{type(exc).__name__}"})
    return output, omissions


def _terms_payload(records: Sequence[dict]) -> dict:
    counts: Counter[str] = Counter()
    disagreement: Counter[str] = Counter()
    for record in records:
        texts = [str(record.get("provisional_text", "") or "")]
        texts.extend(str(candidate.get("canonical_text", "") or "") for candidate in record.get("candidates") or [])
        found = set()
        for text in texts:
            found.update(match.group(0) for match in TERM_RE.finditer(text))
        for term in found:
            counts[term] += 1
            if record["model_action_required"]:
                disagreement[term] += 1
    terms = [
        {"term": term, "item_count": count, "conflict_item_count": disagreement[term]}
        for term, count in counts.most_common(1500)
    ]
    return {"schema": TERMS_SCHEMA, "term_count": len(terms), "terms": terms}


def _instructions() -> str:
    return textwrap.dedent(f"""\
    # AI 修复包 V5：多模型分歧裁决

    本包仅用于开放分歧项，不是出版级全卷终审包。共同错识、漏列、冻结行或全页结构问题须另行使用「一键导出出版级AI裁决包＋本地工作区」。禁止宣称未审冻结项已校对。

    ## 唯一任务

    只处理 `03_conflict_items.jsonl` 中 `model_action_required=true` 的条目。
    `exact_consensus` 与 `normalized_consensus` 已冻结，禁止改写、润色、移动、合并或拆分。

    ## 必做：开放分歧逐组原图盲裁

    每条开放分歧都必须单独查看原扫描裁片，不得因多数一致、低风险或融合稿已有推荐而跳过。全部候选均错时按原图修正；原图未打开、不可辨或本批未处理的标记 uncertain，不默认确认。记录实际已确认和未决的条目，不把未决当成已裁完。盲裁不得查电子版或参考答案；仅在输出保存锁定后独立对照计分。冻结项按本包协议不写回；要审已冻结的一致/近似项、缺框或整页结构，另用出版级全卷终审包。全量盲裁有助于减少漏审，但不保证任何准确率。

    ## 工作顺序

    1. 阅读 `02_consensus_summary.json`，确认模型健康状态与 `role_evidence`。全列、独立整页和分歧复核是不同证据角色。新版 review1 为第三槽分歧复核，page2/page3 是可选整页；历史 sentence 仍表示全列，不得把角色差异抹平。
    2. `04_all_items_index.jsonl` 中标记为 `local_adjudicated` 的条目已经通过本地裁决并冻结，禁止重新裁决；它们不会出现在 `03_conflict_items.jsonl`。
    3. 先看每条 `evidence_paths` 指向的原始扫描裁片，按物理列从右向左逐字抄录，再用 `candidate_contrasts` 定位差字，核对候选相同的部分。`scan_pages` 是裁片对应的实际原图页。
    4. `seeded_reuse=true` 的候选只是为了保持句结构，**不是独立 OCR 证据，严禁计票**；只使用 `independently_executed=true` 的候选判断。
    5. `consensus_entropy` 只表示模型彼此接近程度，不证明多数一定正确；不得仅凭低熵覆盖图像证据。
    6. 同一行涉及相似汉字、小假名、专名、数字或明显不同于全部候选时，放大原图再独立核对一次。前后文只用来定位疑点。没有清楚的图像证据时保留原文并标记 `source:"uncertain"`，此时 `selected_text` 可留空。
    7. 创建 `decisions.json`，schema 必须是 `{DECISIONS_SCHEMA}`。
    8. 每个冲突 ID 恰好给出一次决定；不得返回冻结 ID。
    9. 运行：

       `python3 tools/apply_decisions.py --package . --decisions decisions.json --output 最终出版版.epub --audit final_audit.json`

    10. 再运行：

       `python3 tools/validate_epub.py --package . --epub 最终出版版.epub --audit final_validation.json`

    ## 决策格式

    ```json
    {{
      "schema": "{DECISIONS_SCHEMA}",
      "package_id": "从 01_manifest.json 复制",
      "structure_sha256": "从 01_manifest.json 复制",
      "decisions": [
        {{
          "item_id": "row:...",
          "selected_text": "最终日文",
          "source": "candidate|corrected_from_image|uncertain",
          "confidence": 0.98,
          "reason_code": "glyph_and_context_support",
          "evidence": ["evidence/....png"]
        }}
      ]
    }}
    ```

    ## 硬性禁止

    - 不得修改骨架 EPUB 的章节、NAV、spine、图片、CSS、元数据和锚点。
    - 不得凭语言习惯改写一致正文。
    - 不得把别处句子替换进当前条目。
    - 数字、等级、人名、技能名和状态栏冲突必须结合图像证据判断。
    - 无可靠 Ruby 证据时只保留底字，不猜读音。
    """)


def _html_diff_against(reference: str, candidate: str) -> str:
    """Highlight candidate-side differences for human review only."""
    ref = str(reference or "")
    cand = str(candidate or "")
    chunks: list[str] = []
    matcher = SequenceMatcher(None, ref, cand, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            chunks.append(html.escape(cand[j1:j2]))
        elif tag in {"insert", "replace"}:
            chunks.append('<mark class="diff">' + html.escape(cand[j1:j2]) + '</mark>')
            if tag == "replace" and i1 != i2:
                chunks.append('<span class="from" title="基准字符">←' + html.escape(ref[i1:i2]) + '</span>')
        elif tag == "delete":
            chunks.append('<span class="missing">⟦缺:' + html.escape(ref[i1:i2]) + '⟧</span>')
    return "".join(chunks)


def _disagreement_html_report(records: Sequence[dict], summary: dict) -> str:
    """Return a self-contained human review report; JSON remains authoritative."""
    def esc(value) -> str:
        return html.escape(str(value or ""), quote=True)

    blocks: list[str] = []
    for record in records:
        if not record.get("model_action_required"):
            continue
        candidate_rows = []
        reference = str(record.get("provisional_text", "") or "")
        for candidate in record.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            raw_text = str(candidate.get("raw_text", "") or "")
            highlighted = _html_diff_against(reference, raw_text)
            role = str(candidate.get("role_label", "") or candidate.get("role", "") or "")
            engine = str(candidate.get("source_engine", "") or "")
            evidence_kind = "独立OCR" if candidate.get("independently_executed", True) else "结构seed（不计票）"
            label = str(candidate.get("model", "") or "")
            details = " · ".join(value for value in (role, engine, evidence_kind) if value)
            candidate_rows.append(
                "<tr><th>" + esc(label) + ("<br><small>" + esc(details) + "</small>" if details else "") + "</th><td><pre>" +
                highlighted + "</pre></td></tr>"
            )
        ce = record.get("consensus_entropy") or {}
        context = record.get("context_window") or []
        context_html = "".join(
            f"<li><b>{esc(item.get('relative'))}</b> · p{esc(item.get('page'))} · {esc(item.get('text'))}</li>"
            for item in context if isinstance(item, dict)
        )
        blocks.append(f"""
<section class="item">
  <h2>{esc(record.get('item_id'))}</h2>
  <div class="meta">
    <span>{esc(record.get('conflict_type'))}</span>
    <span>priority={esc(record.get('review_priority'))}</span>
    <span>CE={esc(ce.get('difficulty'))} / mean {esc(ce.get('mean'))}</span>
  </div>
  <table>{''.join(candidate_rows)}</table>
  <h3>上下文</h3><ul>{context_html}</ul>
  <p><b>图像证据：</b>{esc(', '.join(record.get('evidence_paths') or []))}</p>
</section>""")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Novel Formatter V5 OCR 分歧报告</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:1180px;margin:32px auto;padding:0 24px;line-height:1.55;color:#1d1d1f}}
header{{position:sticky;top:0;background:#fffffff2;backdrop-filter:blur(16px);padding:12px 0;border-bottom:1px solid #ddd}}
.item{{border:1px solid #ddd;border-radius:14px;padding:18px;margin:20px 0}} .meta{{display:flex;gap:12px;flex-wrap:wrap;color:#555}}
table{{width:100%;border-collapse:collapse;margin-top:12px}} th,td{{border-top:1px solid #eee;text-align:left;vertical-align:top;padding:10px}} th{{width:180px}}
pre{{white-space:pre-wrap;word-break:break-word;margin:0;font-family:ui-monospace,monospace}} li{{margin:4px 0}}
mark.diff{{background:#fff2a8;border-radius:3px;padding:0 1px}} .missing{{background:#ffd9de;color:#9b1c31;border-radius:3px;padding:0 2px}} .from{{color:#7a7a7a;font-size:.85em;margin-left:2px}}
</style></head><body>
<header><b>Novel Formatter V5 OCR 分歧报告</b> · 待处理 {int(summary.get('model_action_required_count',0) or 0)} / 总计 {int(summary.get('total_items',0) or 0)}</header>
<p>本 HTML 仅用于人工浏览。权威输入仍是 <code>03_conflict_items.jsonl</code>；Consensus Entropy 只表示模型间一致程度，不证明正确性。</p>
{''.join(blocks)}
</body></html>"""


def _standalone_apply_tool() -> str:
    # Kept self-contained so a model/runtime does not need Novel Formatter.
    return r'''#!/usr/bin/env python3
from __future__ import annotations
import argparse, copy, hashlib, json, re, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

XHTML_NS = "http://www.w3.org/1999/xhtml"
ET.register_namespace("", XHTML_NS)

DECISIONS_SCHEMA = "novel_formatter.ai_disagreement_decisions.v3"
AI_PREFIXES = ("META-INF/ai-repair/", "META-INF/ai-publication/")

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def local(tag):
    return tag.rsplit("}", 1)[-1]

def text_sha(value):
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()

def _ruby_base_text(node):
    parts=[node.text or ""]
    for child in list(node):
        tag=local(child.tag)
        if tag not in {"rt","rp"}:
            parts.append(_ruby_base_text(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)

def _append_text(parent, value, last):
    value=str(value or "")
    if not value:
        return last
    parts=value.split("\n")
    for idx, part in enumerate(parts):
        if idx:
            br=ET.SubElement(parent, "{http://www.w3.org/1999/xhtml}br")
            br.tail=part
            last=br
        elif part:
            if last is None:
                parent.text=(parent.text or "")+part
            else:
                last.tail=(last.tail or "")+part
    return last

def set_text(element, value):
    for child in list(element):
        element.remove(child)
    element.text = None
    _append_text(element, value, None)

def set_text_preserving_ruby(element, value, locked_entries=()):
    """Map immutable Ruby spans through edits; independently report lost pairs."""
    from ruby_anchor_core import resolve_annotation_for_text, reanchor_unchanged_base_by_edit_span, migrate_base_by_edit_span
    fragments=[]; rubies=[]; length=0
    def append(value):
        nonlocal length
        value=value or ""; fragments.append(value); length+=len(value)
    def walk(node):
        tag=local(node.tag).lower()
        if tag=="ruby":
            base=_ruby_base_text(node)
            reading="".join("".join(rt.itertext()) for rt in node.iter() if local(rt.tag)=="rt")
            if base and reading: rubies.append((length,base,reading,copy.deepcopy(node)))
            append(base)
        elif tag=="br": append("\n")
        else:
            append(node.text)
            for child in node:
                walk(child); append(child.tail)
    walk(element)
    old="".join(fragments); selected=str(value or "")
    if not rubies:
        set_text(element, selected)
        return {"source_pairs":0,"retained_pairs":0,"migrated_pairs":0,"unmatched_pairs":0}
    placements=[]; used=[]; migrated=0; unmatched=0
    for offset,base,reading,ruby_node in rubies:
        # Match immutable side-channel evidence to the exact existing XML span,
        # not simply to the first occurrence of a homograph in the edited text.
        candidates=[]
        for entry in locked_entries:
            for ann in (entry.get("metadata") or {}).get("ruby_annotations", []):
                if ann.get("reading")!=reading: continue
                mapped=resolve_annotation_for_text(old,ann,source_text=str(entry.get("source_text") or ""))
                if mapped and mapped["position"]==offset and mapped["annotation"].get("base")==base:
                    if mapped["annotation"] not in candidates: candidates.append(mapped["annotation"])
        annotation=copy.deepcopy(candidates[0]) if len(candidates)==1 else {}
        annotation.update({"base":base,"reading":reading,"source_offset":offset,
            "source_occurrence":old[:offset].count(base),"left_context":old[max(0,offset-18):offset],
            "right_context":old[offset+len(base):offset+len(base)+18],"anchor_version":4})
        mapped=reanchor_unchanged_base_by_edit_span(old,selected,annotation,used)
        if mapped is None and len(candidates)==1:
            mapped=migrate_base_by_edit_span(old,selected,annotation,used,require_base_evidence=True)
        if mapped is None:
            unmatched+=1; continue
        pos=mapped["position"]; new_base=mapped["annotation"]["base"]
        if new_base!=base:
            migrated+=1
            ruby_node=ET.Element("{http://www.w3.org/1999/xhtml}ruby",ruby_node.attrib)
            ruby_node.text=new_base
            ET.SubElement(ruby_node,"{http://www.w3.org/1999/xhtml}rp").text="（"
            ET.SubElement(ruby_node,"{http://www.w3.org/1999/xhtml}rt").text=reading
            ET.SubElement(ruby_node,"{http://www.w3.org/1999/xhtml}rp").text="）"
        ruby_node.tail=None
        placements.append((pos,pos+len(new_base),ruby_node)); used.append((pos,pos+len(new_base)))
    for child in list(element): element.remove(child)
    element.text=None; last=None; cursor=0
    for start,end,ruby_node in sorted(placements,key=lambda item:item[0]):
        last=_append_text(element,selected[cursor:start],last)
        element.append(ruby_node); last=ruby_node; cursor=end
    _append_text(element,selected[cursor:],last)
    return {"source_pairs":len(rubies),"retained_pairs":len(placements),"migrated_pairs":migrated,"unmatched_pairs":unmatched}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", default=".")
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit", required=True)
    args = ap.parse_args()
    root = Path(args.package)
    manifest = load_json(root / "01_manifest.json")
    decisions = load_json(args.decisions)
    if decisions.get("schema") != DECISIONS_SCHEMA:
        raise SystemExit("decisions schema 不正确")
    if decisions.get("package_id") != manifest.get("package_id") or decisions.get("structure_sha256") != manifest.get("structure_sha256"):
        raise SystemExit("decisions 不属于当前包")
    all_items = {}
    with (root / "04_all_items_index.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = json.loads(line); all_items[item["item_id"]] = item
    source_path = root / "source" / "full_multi_model_ocr.json"
    locked_entries = ((load_json(source_path).get("ruby_overlay") or {}).get("blocks") or []) if source_path.is_file() else []
    locked_by_column = {}
    for entry in locked_entries:
        for column_id in entry.get("column_ids") or []:
            locked_by_column.setdefault(str(column_id), []).append(entry)
    editable = {k for k,v in all_items.items() if v.get("model_action_required")}
    frozen = set(all_items) - editable
    rows = decisions.get("decisions")
    if not isinstance(rows, list):
        raise SystemExit("decisions 必须是数组")
    by_id = {}
    allowed = {"item_id","selected_text","source","confidence","reason_code","evidence"}
    for row in rows:
        if not isinstance(row, dict) or set(row) - allowed:
            raise SystemExit("decision 包含未知字段")
        item_id = str(row.get("item_id", ""))
        if item_id in frozen: raise SystemExit(f"冻结条目禁止修改：{item_id}")
        if item_id not in editable: raise SystemExit(f"未知冲突 ID：{item_id}")
        if item_id in by_id: raise SystemExit(f"重复决定：{item_id}")
        selected = str(row.get("selected_text", ""))
        if row.get("source") != "uncertain" and not selected.strip():
            raise SystemExit(f"空决定：{item_id}")
        by_id[item_id] = row
    missing = sorted(editable - set(by_id))
    if missing: raise SystemExit(f"尚有 {len(missing)} 个冲突未裁决，首项：{missing[0]}")
    unresolved = sorted(item_id for item_id, row in by_id.items() if row.get("source") == "uncertain")
    updates = set(by_id) - set(unresolved)
    skeleton = root / manifest["paths"]["skeleton_epub"]
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    changed = []; found = set(); entries = []; ruby_review = []
    with zipfile.ZipFile(skeleton) as zin:
        for info in zin.infolist():
            if info.filename.startswith(AI_PREFIXES): continue
            data = zin.read(info.filename)
            if info.filename.lower().endswith((".xhtml", ".html", ".htm")):
                try: tree = ET.fromstring(data)
                except ET.ParseError: entries.append((info, data)); continue
                touched = False
                for elem in tree.iter():
                    item_id = elem.attrib.get("data-item-id", "")
                    if item_id:
                        found.add(item_id)
                        if item_id in updates:
                            selected = str(by_id[item_id]["selected_text"])
                            locked = []
                            for cid in all_items[item_id].get("column_ids") or []:
                                for entry in locked_by_column.get(str(cid), []):
                                    if entry not in locked: locked.append(entry)
                            ruby_report = set_text_preserving_ruby(elem, selected, locked)
                            if ruby_report["source_pairs"]: ruby_review.append({"item_id":item_id, **ruby_report})
                            changed.append({"item_id":item_id,"text_sha256":text_sha(selected)}); touched = True
                        for key in list(elem.attrib):
                            if local(key) in {"data-item-id","data-row-id","data-block-id","data-delete-intentionally"}:
                                del elem.attrib[key]; touched = True
                if touched: data = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            entries.append((info, data))
    if editable - found: raise SystemExit(f"骨架缺少 {len(editable-found)} 个冲突锚点")
    with zipfile.ZipFile(output, "w") as zout:
        mime = next((pair for pair in entries if pair[0].filename == "mimetype"), None)
        if mime: zout.writestr("mimetype", mime[1], compress_type=zipfile.ZIP_STORED)
        for info, data in entries:
            if info.filename == "mimetype": continue
            zi = copy.copy(info); zi.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    audit = {"schema":"novel_formatter.ai_disagreement_apply_audit.v1","package_id":manifest["package_id"],"output":str(output),"decision_count":len(by_id),"changed":changed,"frozen_item_count":len(frozen),"unresolved_count":len(unresolved),"unresolved_item_ids":unresolved,"ruby_review":ruby_review,"ruby_unmatched_pairs":sum(r["unmatched_pairs"] for r in ruby_review)}
    Path(args.audit).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
if __name__ == "__main__": main()
'''


def _standalone_validate_tool() -> str:
    return r'''#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

XHTML_NS = "http://www.w3.org/1999/xhtml"
ET.register_namespace("", XHTML_NS)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--package",default="."); ap.add_argument("--epub",required=True); ap.add_argument("--audit",required=True); args=ap.parse_args()
    path=Path(args.epub); errors=[]; stats={}
    try:
        with zipfile.ZipFile(path) as z:
            names=z.namelist(); stats["member_count"]=len(names)
            if not names or names[0] != "mimetype": errors.append("mimetype_not_first")
            elif z.getinfo("mimetype").compress_type != zipfile.ZIP_STORED: errors.append("mimetype_compressed")
            bad=z.testzip()
            if bad: errors.append(f"crc:{bad}")
            for name in names:
                if name.startswith(("META-INF/ai-repair/","META-INF/ai-publication/")): errors.append(f"ai_work_payload:{name}")
                if name.lower().endswith((".xhtml",".html",".htm",".opf",".ncx")):
                    data=z.read(name)
                    if b"data-item-id" in data or b"data-row-id" in data or b"data-block-id" in data: errors.append(f"work_attribute:{name}")
                    try: ET.fromstring(data)
                    except ET.ParseError as exc: errors.append(f"xml:{name}:{exc}")
                    if name.lower().endswith((".xhtml",".html",".htm")) and any(token in data for token in ("□".encode(),"�".encode())): errors.append(f"placeholder:{name}")
    except Exception as exc: errors.append(f"open:{exc}")
    audit={"schema":"novel_formatter.ai_disagreement_final_validation.v1","epub":str(path),"passed":not errors,"errors":errors,"statistics":stats}
    Path(args.audit).write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    raise SystemExit(0 if not errors else 2)
if __name__=="__main__": main()
'''


def _zip_folder(folder: Path, target: Path) -> None:
    with atomic_output_path(target) as staged:
        with zipfile.ZipFile(staged, "w") as archive:
            for path in sorted(folder.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(folder).as_posix()
                suffix = path.suffix.lower()
                if suffix in {".png", ".jpg", ".jpeg", ".webp", ".epub", ".gif"}:
                    archive.write(path, relative, compress_type=zipfile.ZIP_STORED)
                else:
                    archive.write(path, relative, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        # Never publish a half-written AI package.  Validate the completed
        # central directory/CRC before the atomic replace becomes visible.
        with zipfile.ZipFile(staged, "r") as check:
            bad = check.testzip()
            if bad:
                raise RuntimeError(f"AI package ZIP CRC failed: {bad}")


def export_ai_disagreement_package_v5(
    primary_doc: UnifiedDocument,
    package: dict,
    output_directory: str | Path,
    *,
    vertical: bool = True,
    css_template: str = "denki",
    custom_css: str | None = None,
    bundle_name: str | None = None,
    create_zip: bool = True,
    include_publication_reference: bool = False,
    publication_reference_path: str | Path | None = None,
) -> dict:
    """Export the compact disagreement-only adjudication package."""
    records, summary = build_disagreement_records(package)
    root = Path(output_directory).expanduser(); root.mkdir(parents=True, exist_ok=True)
    base = _safe_name(str(bundle_name or "AI修复包").strip() or "AI修复包")
    folder = root / (f"{base}_V5_多模型分歧裁决包" if not base.endswith("裁决包") else base)
    if folder.exists():
        folder = root / f"{folder.name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    (folder / "source").mkdir(); (folder / "framework").mkdir(); (folder / "tools").mkdir()

    try:
        skeleton_package = copy.deepcopy(package)
        by_id = {record["item_id"]: record for record in records}
        ruby_overlay = skeleton_package.get("ruby_overlay") if isinstance(skeleton_package.get("ruby_overlay"), dict) else {}
        ruby_by_column: dict[str, list[dict]] = {}
        for ruby_block in ruby_overlay.get("blocks") or []:
            if not isinstance(ruby_block, dict):
                continue
            anns = ((ruby_block.get("metadata") or {}).get("ruby_annotations") or [])
            if not anns:
                continue
            for column_id in ruby_block.get("column_ids") or []:
                ruby_by_column.setdefault(str(column_id), []).extend(copy.deepcopy(anns))
        for index, item in enumerate(skeleton_package.get("editable_items") or []):
            record = by_id.get(_item_id(item, index))
            if record:
                item["edited_text"] = record["provisional_text"]
                item["original_fused_text"] = str(item.get("original_fused_text", item["edited_text"]) or item["edited_text"])
            # Carry immutable Ruby metadata onto the skeleton item so the
            # repair map marks affected rows as inline-token safe for round-trip
            # validation. Ruby itself remains outside OCR voting/adjudication.
            annotations: list[dict] = []
            for column_id in item.get("column_ids") or []:
                for ann in ruby_by_column.get(str(column_id), []):
                    if ann not in annotations:
                        annotations.append(copy.deepcopy(ann))
            if annotations:
                item["ruby_locked_annotations"] = annotations
        skeleton_path = folder / "framework" / "structure_skeleton.epub"
        # Reuse the mature V3 structure builder (chapter recovery, independent
        # illustration pages, NAV/spine and resource-byte preservation), then
        # discard its verbose evidence package.  V5 changes only the text
        # adjudication contract, not the proven EPUB structure pipeline.
        structure_temp = folder / ".structure_build"
        structure_temp.mkdir()
        has_ruby_overlay = bool(
            isinstance(skeleton_package.get("ruby_overlay"), dict)
            and (skeleton_package.get("ruby_overlay") or {}).get("blocks")
        )
        try:
            # The mature V3 publication builder does not consume the V5 Ruby
            # side-channel.  When Ruby is present, build the row-addressable
            # skeleton through the repair EPUB path so Ruby is applied before
            # the skeleton is handed to the external model.  Without Ruby, keep
            # using the mature V3 structure builder.
            if has_ruby_overlay:
                skeleton_report = repair.export_ai_repair_epub(
                    primary_doc, skeleton_package, skeleton_path,
                    mode="one_pass", vertical=vertical, css_template=css_template,
                    custom_css=custom_css, workflow="exchange",
                )
                skeleton_report["structure_builder"] = "direct_repair_epub_ruby_preserving"
            else:
                from engine.ai_publication_bundle_v2 import export_ai_publication_bundle_v2
                structure_report = export_ai_publication_bundle_v2(
                    primary_doc,
                    skeleton_package,
                    structure_temp,
                    mode="one_pass",
                    vertical=vertical,
                    css_template=css_template,
                    custom_css=custom_css,
                    bundle_name="V5结构骨架临时构建",
                    create_zip=False,
                    include_publication_reference=False,
                    publication_reference_path=None,
                    package_mode="compact",
                    _v5_skeleton_only=True,
                )
                source_framework = Path(str(structure_report.get("primary_framework_epub") or structure_report.get("framework_epub") or ""))
                if not source_framework.is_file():
                    raise repair.AIRepairEpubError("V3 结构构建器没有生成框架 EPUB。")
                shutil.copy2(source_framework, skeleton_path)
                skeleton_report = {
                    "path": str(skeleton_path),
                    "editable_count": int(structure_report.get("editable_count", len(records)) or len(records)),
                    "chapter_count": int(structure_report.get("chapter_count", 0) or 0),
                    "image_count": int(structure_report.get("publication_resource_count", 0) or 0),
                    "structure_builder": "v3_mature_framework_pipeline",
                    "standalone_image_xhtml_count": int(structure_report.get("standalone_image_xhtml_count", 0) or 0),
                }
        except Exception:
            # A narrow fallback keeps V5 export available for minimal or legacy
            # documents that cannot satisfy the richer V3 publication preflight.
            # This path also preserves Ruby when the primary structure builder
            # happens to fail after the side-channel check.
            skeleton_report = repair.export_ai_repair_epub(
                primary_doc, skeleton_package, skeleton_path,
                mode="one_pass", vertical=vertical, css_template=css_template,
                custom_css=custom_css, workflow="exchange",
            )
            skeleton_report["structure_builder"] = "direct_repair_epub_fallback"
        finally:
            shutil.rmtree(structure_temp, ignore_errors=True)

        crop_paths, crop_omissions = _export_conflict_crops(folder, package, records, primary_doc)
        for record in records:
            if record["item_id"] in crop_paths:
                record["evidence_paths"] = [crop_paths[record["item_id"]]]
            else:
                record["evidence_paths"] = []

        from engine.glyph_adjudication_evidence import export_glyph_evidence, GUIDE
        from engine.ai_disagreement_package_v4 import _structure_page_paths
        glyph_report = export_glyph_evidence(folder, package, records, _structure_page_paths(package))

        conflicts = []
        for record in records:
            if not record["model_action_required"]:
                continue
            conflict = copy.deepcopy(record)
            conflict["schema"] = CONFLICT_SCHEMA
            conflict["decision_template"] = {
                "item_id": record["item_id"], "selected_text": "", "source": "",
                "confidence": 0.0, "reason_code": "", "evidence": record["evidence_paths"],
            }
            conflicts.append(conflict)
        priority_order = {"critical": 0, "high": 1, "medium": 2}
        conflicts.sort(key=lambda record: (priority_order.get(record["review_priority"], 3), record["row_index"]))

        package_id = str(package.get("package_id", "") or hashlib.sha256(os.urandom(32)).hexdigest()[:24])
        structure_sha = str(package.get("structure_sha256", "") or "")
        summary.update({
            "package_id": package_id,
            "structure_sha256": structure_sha,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "conflict_crop_count": len(crop_paths),
            "conflict_crop_omission_count": len(crop_omissions),
        })
        if glyph_report is not None:
            summary["glyph_evidence"] = glyph_report
        source_payload = copy.deepcopy(package)
        source_payload["v5_standardization"] = {
            "raw_candidate_text_preserved": True,
            "canonical_text_exported_separately": True,
            "compare_key_never_written_back": True,
        }
        (folder / "00_INSTRUCTIONS.md").write_text(_instructions() + (GUIDE if glyph_report is not None else ""), encoding="utf-8")
        (folder / "02_consensus_summary.json").write_bytes(_json_bytes(summary))
        _write_jsonl(folder / "03_conflict_items.jsonl", conflicts)
        _write_jsonl(folder / "04_all_items_index.jsonl", records)
        (folder / "05_terms.json").write_bytes(_json_bytes(_terms_payload(records)))
        (folder / "06_disagreement_report.html").write_text(
            _disagreement_html_report(records, summary), encoding="utf-8"
        )
        (folder / "source" / "full_multi_model_ocr.json").write_bytes(_json_bytes(source_payload, pretty=False))
        (folder / "evidence" / "omissions.json").parent.mkdir(exist_ok=True)
        (folder / "evidence" / "omissions.json").write_bytes(_json_bytes(crop_omissions))
        (folder / "tools" / "apply_decisions.py").write_text(_standalone_apply_tool(), encoding="utf-8")
        # Package the exact same dependency-free anchor implementation as GUI.
        shutil.copy2(Path(__file__).with_name("ruby_anchor_core.py"), folder / "tools" / "ruby_anchor_core.py")
        (folder / "tools" / "validate_epub.py").write_text(_standalone_validate_tool(), encoding="utf-8")
        for script in (folder / "tools").glob("*.py"):
            script.chmod(script.stat().st_mode | stat.S_IXUSR)

        decision_template = {
            "schema": DECISIONS_SCHEMA,
            "package_id": package_id,
            "structure_sha256": structure_sha,
            "decisions": [conflict["decision_template"] for conflict in conflicts],
        }
        (folder / "decisions.template.json").write_bytes(_json_bytes(decision_template))
        manifest = {
            "schema": PACKAGE_SCHEMA,
            "package_id": package_id,
            "structure_sha256": structure_sha,
            "layout_sha256": str(package.get("layout_sha256", "") or ""),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "book": copy.deepcopy(package.get("book") or {}),
            "multi_ocr_role_schema": int(package.get("multi_ocr_role_schema", 0) or 0),
            "multi_ocr_role_plan": copy.deepcopy(package.get("multi_ocr_role_plan") or {}),
            "multi_ocr_roles_executed": list(package.get("multi_ocr_roles_executed") or []),
            "multi_ocr_model_roles": copy.deepcopy(package.get("multi_ocr_model_roles") or []),
            "paths": {
                "instructions": "00_INSTRUCTIONS.md",
                "summary": "02_consensus_summary.json",
                "conflicts": "03_conflict_items.jsonl",
                "all_items": "04_all_items_index.jsonl",
                "terms": "05_terms.json",
                "human_report": "06_disagreement_report.html",
                "source_multi_model_ocr": "source/full_multi_model_ocr.json",
                "skeleton_epub": "framework/structure_skeleton.epub",
                "decision_template": "decisions.template.json",
                "apply_tool": "tools/apply_decisions.py",
                "validate_tool": "tools/validate_epub.py",
            },
            "counts": {
                "total_items": len(records),
                "frozen_items": summary["frozen_item_count"],
                "local_adjudicated_items": summary.get("local_adjudicated_item_count", 0),
                "model_action_required": summary["model_action_required_count"],
                "conflict_crops": len(crop_paths),
            },
            "invariants": {
                "frozen_items_must_not_change": True,
                "external_model_may_edit_only_conflict_ids": True,
                "epub_structure_is_program_owned": True,
                "raw_ocr_candidates_are_immutable": True,
                "canonical_text_is_safe_standard_japanese_copy": True,
                "compare_key_is_ephemeral": True,
                "seeded_reuse_is_not_independent_evidence": True,
                "ocr_role_metadata_is_immutable": True,
            },
            "skeleton": skeleton_report,
            "publication_reference_included": False,
        }
        if glyph_report is not None:
            manifest["paths"]["glyph_evidence"] = glyph_report["path"]
            manifest["counts"]["glyph_evidence_entries"] = glyph_report["entry_count"]
        if include_publication_reference:
            reference = Path(publication_reference_path or "").expanduser()
            if not reference.is_file() or reference.suffix.lower() != ".epub":
                raise repair.AIRepairEpubError("已要求包含出版参考，但没有有效 EPUB。")
            target = folder / "reference" / reference.name
            target.parent.mkdir(); shutil.copy2(reference, target)
            manifest["publication_reference_included"] = True
            manifest["paths"]["publication_reference"] = f"reference/{reference.name}"
        core_hashes = {}
        for relative in manifest["paths"].values():
            path = folder / relative
            if path.is_file(): core_hashes[relative] = _sha256_bytes(path.read_bytes())
        manifest["core_files_sha256"] = core_hashes
        manifest["manifest_sha256"] = _sha256_bytes(_json_bytes({k:v for k,v in manifest.items() if k != "manifest_sha256"}, pretty=False))
        (folder / "01_manifest.json").write_bytes(_json_bytes(manifest))

        zip_path = folder.with_suffix(".zip")
        if create_zip:
            _zip_folder(folder, zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                if archive.testzip() is not None:
                    raise repair.AIRepairEpubError("V5 ZIP CRC 检查失败。")
        return {
            "schema": PACKAGE_SCHEMA,
            "package_mode": "disagreement_v5",
            "folder": str(folder),
            "zip_path": str(zip_path) if create_zip else "",
            "guide": str(folder / "00_INSTRUCTIONS.md"),
            "fusion_json": str(folder / "source" / "full_multi_model_ocr.json"),
            "framework_epub": str(skeleton_path),
            "primary_framework_epub": str(skeleton_path),
            "editable_count": len(records),
            "stable_item_count": len(records),
            "locked_consensus_count": summary["frozen_item_count"],
            "review_required_count": summary["model_action_required_count"],
            "model_action_required_count": summary["model_action_required_count"],
            "local_adjudicated_item_count": summary.get("local_adjudicated_item_count", 0),
            "exact_consensus_count": summary["status_counts"].get("exact_consensus", 0),
            "normalized_consensus_count": summary["status_counts"].get("normalized_consensus", 0),
            "majority_consensus_count": summary["status_counts"].get("majority_consensus", 0),
            "full_conflict_count": summary["status_counts"].get("full_conflict", 0),
            "missing_candidate_count": summary["status_counts"].get("missing_candidate", 0),
            "visual_evidence_file_count": len(crop_paths),
            "visual_evidence_page_count": len({record["page"] for record in records if record["item_id"] in crop_paths}),
            "publication_reference_included": bool(manifest["publication_reference_included"]),
            "chapter_count": int(skeleton_report.get("chapter_count", 0) or 0),
            "final_output_name": repair._safe_publication_filename(str((package.get("book") or {}).get("title", "") or "AI精校出版版"), default="AI精校出版版") + ".epub",
        }
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        zip_candidate = folder.with_suffix(".zip")
        zip_candidate.unlink(missing_ok=True)
        raise
