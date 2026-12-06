#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a targeted visual-review bundle for broken native PDF glyphs.

The PDF text layer remains authoritative for geometry and reading order.  This
helper exports only positions that the extractor already proved are U+FFFD.
Repeated occurrences that share the same embedded-font name + glyph id are
reviewed as one unit, while positions without a glyph identity remain individual
review units.
"""
from __future__ import annotations

import html
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

from core.pdf_text_visual_review import (
    collect_pdf_text_glyph_clusters,
    collect_pdf_text_replacement_items,
)
from utils.atomic_io import atomic_output_path, atomic_write_text

SCHEMA = "novel_formatter.pdf_text_visual_review.v1"
_MAX_CLUSTER_SAMPLES = 3


def _safe_name(value: str) -> str:
    text = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(value or ""))
    return text[:96] or "item"


def _clip_rect(page, bbox: list[float]):
    import fitz

    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    glyph_w = max(2.0, x1 - x0)
    glyph_h = max(2.0, y1 - y0)
    # Enough context to distinguish visually similar CJK glyphs, but still a
    # local crop rather than re-sending an entire page.
    mx = max(28.0, glyph_w * 7.0)
    my = max(38.0, glyph_h * 5.0)
    rect = fitz.Rect(x0 - mx, y0 - my, x1 + mx, y1 + my)
    rect &= page.rect
    if rect.is_empty or rect.width < 4 or rect.height < 4:
        rect = fitz.Rect(max(0, x0 - 36), max(0, y0 - 48), min(page.rect.width, x1 + 36), min(page.rect.height, y1 + 48))
    return rect


def _render_item(pdf, item: dict, output: Path, *, scale: float = 3.0) -> None:
    """Render one source-coordinate crop and mark only the broken glyph bbox."""
    from PIL import Image, ImageDraw
    import fitz

    page_no = int(item.get("physical_page", 0) or 0)
    if page_no < 1 or page_no > len(pdf):
        raise ValueError(f"复核项物理页超出 PDF 范围: {page_no}")
    bbox = [float(v) for v in item.get("source_bbox", [])]
    if len(bbox) != 4:
        raise ValueError("复核项缺少 source_bbox")
    page = pdf[page_no - 1]
    clip = _clip_rect(page, bbox)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    mode = "RGB" if pix.n < 4 else "RGBA"
    image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = bbox
    rect = (
        int(round((x0 - clip.x0) * scale)),
        int(round((y0 - clip.y0) * scale)),
        int(round((x1 - clip.x0) * scale)),
        int(round((y1 - clip.y0) * scale)),
    )
    width = max(3, int(round(scale)))
    draw.rectangle(rect, outline=(220, 38, 38), width=width)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", optimize=True)


def _review_units(items: list[dict], clusters: list[dict]) -> tuple[list[dict], str]:
    by_id = {str(item["item_id"]): item for item in items}
    clustered_ids: set[str] = set()
    units: list[dict] = []
    for cluster in clusters:
        members = [str(v) for v in cluster.get("member_item_ids", []) if str(v) in by_id]
        if not members:
            continue
        clustered_ids.update(members)
        units.append({
            "unit_id": str(cluster["cluster_id"]),
            "kind": "glyph_cluster",
            "pdf_glyph_key": str(cluster.get("pdf_glyph_key", "") or ""),
            "pdf_font": str(cluster.get("pdf_font", "") or ""),
            "pdf_glyph_id": int(cluster.get("pdf_glyph_id", 0) or 0),
            "member_item_ids": members,
            "count": len(members),
            "context_samples": [str(v) for v in cluster.get("context_samples", [])],
            "sample_item_ids": members[:_MAX_CLUSTER_SAMPLES],
        })
    for item in items:
        item_id = str(item["item_id"])
        if item_id in clustered_ids:
            continue
        units.append({
            "unit_id": item_id,
            "kind": "item",
            "member_item_ids": [item_id],
            "count": 1,
            "context_samples": [str(item.get("context", "") or "")],
            "sample_item_ids": [item_id],
        })
    mode = "glyph_cluster" if any(unit["kind"] == "glyph_cluster" for unit in units) else "per_item"
    return units, mode


def _instructions(mode: str, item_count: int, unit_count: int) -> str:
    target = "glyph_corrections" if mode == "glyph_cluster" else "corrections"
    return f"""# PDF 文字层损坏字形视觉复核包

本包只包含原 PDF 文字层已经明确损坏为 U+FFFD（�）的位置，不是整页 OCR。
共 {item_count} 个损坏位置，合并为 {unit_count} 个复核单元。

## 任务

1. 查看 `review.html` 或 `evidence/` 下红框局部图。
2. 红框只标出待判断的一个字形；结合上下文判断原字。
3. 每个复核单元只填写 **1 个 Unicode 字符**。不要改写句子、不要补标点、不要翻译。
4. 在 `corrections_template.json` 的 `{target}` 中填写结果。
5. 不确定的项保持空字符串，Novel Formatter 会跳过，不会猜写。

导回时程序仍会再次校验稳定 item_id，且只允许替换当前仍为 U+FFFD 的位置；
原始文字层文本保留在 `ocr_raw`，不会被这个复核包覆盖。
"""


def _review_html(units: list[dict], item_map: dict[str, dict], evidence_map: dict[str, list[str]]) -> str:
    cards = []
    for unit in units:
        unit_id = str(unit["unit_id"])
        imgs = "".join(
            f'<img src="{html.escape(path)}" alt="{html.escape(unit_id)}">'
            for path in evidence_map.get(unit_id, [])
        )
        contexts = "<br>".join(html.escape(str(v)).replace("�", '<b class="bad">�</b>') for v in unit.get("context_samples", []))
        glyph = ""
        if unit.get("kind") == "glyph_cluster":
            glyph = f'<div class="meta">font={html.escape(str(unit.get("pdf_font", "")))} · glyph_id={int(unit.get("pdf_glyph_id",0))} · occurrences={int(unit.get("count",0))}</div>'
        cards.append(f'''<section><h2>{html.escape(unit_id)}</h2>{glyph}<div class="imgs">{imgs}</div><div class="ctx">{contexts}</div></section>''')
    return '''<!doctype html><meta charset="utf-8"><title>PDF glyph visual review</title>
<style>body{font-family:-apple-system,BlinkMacSystemFont,"Noto Sans CJK JP",sans-serif;margin:24px;background:#f7f7f8;color:#202124}section{background:white;border:1px solid #ddd;border-radius:12px;padding:16px;margin:0 0 16px}h2{margin:0 0 8px;font-size:16px}.meta{color:#666;font-size:12px;margin-bottom:8px}.imgs{display:flex;gap:10px;flex-wrap:wrap}.imgs img{max-width:360px;max-height:300px;border:1px solid #ccc;background:#fff}.ctx{font-size:15px;line-height:1.8;margin-top:10px;white-space:pre-wrap}.bad{color:#d22;background:#fee;padding:0 2px}</style>
''' + "\n".join(cards)


def build_visual_review_pack(pdf_path: str | Path, doc, output_path: str | Path) -> dict:
    """Build a crash-safe targeted review ZIP and return a compact report."""
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover - app dependency guard
        raise ImportError("请安装 PyMuPDF: pip install pymupdf") from exc

    pdf_path = Path(pdf_path).expanduser()
    output_path = Path(output_path).expanduser()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF 不存在: {pdf_path}")
    items = collect_pdf_text_replacement_items(doc)
    if not items:
        raise ValueError("当前文档没有可复核的 U+FFFD 损坏字形")
    clusters = collect_pdf_text_glyph_clusters(doc)
    units, mode = _review_units(items, clusters)
    item_map = {str(item["item_id"]): item for item in items}

    with tempfile.TemporaryDirectory(prefix="nf-pdf-glyph-review-") as td:
        folder = Path(td)
        evidence_map: dict[str, list[str]] = {}
        with fitz.open(pdf_path) as pdf:
            for unit in units:
                unit_id = str(unit["unit_id"])
                rels: list[str] = []
                for sample_no, item_id in enumerate(unit.get("sample_item_ids", []), start=1):
                    item = item_map[str(item_id)]
                    rel = f"evidence/{_safe_name(unit_id)}_{sample_no:02d}.png"
                    _render_item(pdf, item, folder / rel)
                    rels.append(rel)
                evidence_map[unit_id] = rels

        manifest = {
            "schema": SCHEMA,
            "source_pdf": pdf_path.name,
            "mode": mode,
            "item_count": len(items),
            "review_unit_count": len(units),
            "items": items,
            "review_units": units,
            "evidence": evidence_map,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        target_key = "glyph_corrections" if mode == "glyph_cluster" else "corrections"
        template = {"schema": SCHEMA, target_key: {str(unit["unit_id"]): "" for unit in units}}
        (folder / "corrections_template.json").write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / "README.md").write_text(_instructions(mode, len(items), len(units)), encoding="utf-8")
        (folder / "review.html").write_text(_review_html(units, item_map, evidence_map), encoding="utf-8")

        with atomic_output_path(output_path, suffix=".zip.tmp") as staged:
            with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
                for path in sorted(folder.rglob("*")):
                    if path.is_file():
                        zf.write(path, path.relative_to(folder).as_posix())
            with zipfile.ZipFile(staged, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise zipfile.BadZipFile(f"PDF 视觉复核包 CRC 校验失败: {bad}")

    return {
        "schema": SCHEMA,
        "output": str(output_path),
        "items": len(items),
        "review_units": len(units),
        "mode": mode,
    }
