"""Deterministic synthetic vertical-text pages derived from the bundled OCR self-test strip."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "screenai" / "selftest_ja_vertical.png"
SCENARIOS = (
    "single", "multi", "sparse", "partial", "tilted", "noise",
    "thin", "edge", "crowded", "resolution",
)


def _ink_box(image: Image.Image) -> tuple[int, int, int, int]:
    ink = np.asarray(image.convert("L")) < 220
    ys, xs = np.where(ink)
    if not len(xs):
        raise ValueError("synthetic glyph has no visible ink")
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def _source_glyphs() -> list[Image.Image]:
    with Image.open(SOURCE) as source:
        gray = source.convert("L")
    pixels = np.asarray(gray)
    active = np.flatnonzero((pixels < 220).any(axis=1))
    groups: list[list[int]] = []
    for y in active.tolist():
        if groups and y == groups[-1][-1] + 1:
            groups[-1].append(y)
        else:
            groups.append([y])
    glyphs = []
    for rows in groups:
        y0, y1 = rows[0], rows[-1] + 1
        x = np.flatnonzero((pixels[y0:y1] < 220).any(axis=0))
        glyphs.append(gray.crop((int(x.min()), y0, int(x.max() + 1), y1)))
    gray.close()
    if len(glyphs) < 8:
        raise ValueError("bundled Japanese OCR strip no longer has enough glyph rows")
    return glyphs


def _resize_glyph(glyph: Image.Image, scale: float) -> Image.Image:
    width = max(1, round(glyph.width * scale))
    height = max(1, round(glyph.height * scale))
    return glyph.resize((width, height), Image.Resampling.LANCZOS)


def _scenario(page_index: int) -> tuple[str, int]:
    return SCENARIOS[page_index % len(SCENARIOS)], page_index // len(SCENARIOS)


def make_page(
    page_index: int, *, seed: int = 20261224,
    tilt_by_column: Sequence[float] | None = None,
) -> tuple[Image.Image, dict]:
    """Return one generated page and exact text-column boxes in right-to-left order."""
    scenario, variation = _scenario(page_index)
    if scenario == "resolution":
        width, height = ((480, 640), (900, 1200), (1200, 1600), (1800, 2400))[variation % 4]
    elif scenario in {"single", "thin", "crowded"}:
        width, height = 600, 800
    else:
        width, height = 1200, 1600

    if scenario == "single":
        count = 1
    elif scenario == "edge":
        count = 2
    elif scenario == "crowded":
        count = 6
    elif scenario == "multi":
        count = 5 + variation % 5
    else:
        count = 4 + variation % 3

    scale = height / 1200.0
    if scenario == "thin":
        scale *= 0.48
    if scenario == "resolution":
        scale = height / 1200.0
    glyphs = _source_glyphs()
    rendered = [_resize_glyph(glyph, scale) for glyph in glyphs]
    page = Image.new("RGB", (width, height), "white")
    records: list[list[tuple[int, int, int, int]]] = [[] for _ in range(count)]
    max_glyph_width = max(image.width for image in rendered)
    margin = max(2, round(width * 0.045))

    if scenario == "edge":
        centers = [max_glyph_width / 2 + 2, width - max_glyph_width / 2 - 2]
    elif scenario == "crowded":
        pitch = max_glyph_width + max(3, round(5 * scale))
        centers = [width / 2 + (count - 1) * pitch / 2 - i * pitch for i in range(count)]
    elif count == 1:
        centers = [width / 2]
    else:
        usable = max(1, width - 2 * margin - max_glyph_width)
        pitch = usable / max(1, count - 1)
        centers = [width - margin - max_glyph_width / 2 - i * pitch for i in range(count)]

    for col, center_x in enumerate(centers):
        if scenario == "sparse":
            glyph_ids = (0, 3, 6, 9)
            y_centers = [height * (0.12 + 0.76 * i / max(1, len(glyph_ids) - 1)) for i in range(len(glyph_ids))]
        elif scenario == "partial":
            glyph_ids = tuple(range(0, 4 + variation % 3))
            text_height = sum(rendered[i].height for i in glyph_ids) + max(0, len(glyph_ids) - 1) * round(7 * scale)
            y = max(2, (height - text_height) / 2 + (variation % 3) * round(8 * scale))
            y_centers = []
            for i in glyph_ids:
                glyph = rendered[i]
                y_centers.append(y + glyph.height / 2)
                y += glyph.height + round(7 * scale)
        else:
            glyph_ids = tuple(range(len(rendered)))
            y_centers = []
            for i, glyph in enumerate(rendered):
                y_centers.append(max(1, (height - 530 * scale) / 2) + i * 44 * scale + glyph.height / 2)

        for order, glyph_id in enumerate(glyph_ids):
            glyph = rendered[glyph_id]
            tilt_step = (
                float(tilt_by_column[col])
                if tilt_by_column is not None
                else (2.2 if scenario == "tilted" else 0.0)
            )
            tilt = (order - (len(glyph_ids) - 1) / 2) * tilt_step * scale
            x = round(center_x - glyph.width / 2 + tilt)
            y = round(y_centers[order] - glyph.height / 2)
            page.paste(glyph.convert("RGB"), (x, y))
            bx0, by0, bx1, by1 = _ink_box(glyph)
            records[col].append((x + bx0, y + by0, x + bx1, y + by1))

    if scenario == "noise":
        rng = random.Random(seed + page_index)
        draw = ImageDraw.Draw(page)
        for _ in range(24):
            x = rng.randrange(width)
            y = rng.randrange(height)
            draw.point((x, y), fill=(rng.randrange(0, 100),) * 3)

    boxes = []
    for entries in records:
        boxes.append([
            min(v[0] for v in entries), min(v[1] for v in entries),
            max(v[2] for v in entries), max(v[3] for v in entries),
        ])
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][0] + boxes[i][2]) / 2)
    for glyph in rendered:
        glyph.close()
    return page, {
        "page_index": page_index,
        "scenario": scenario,
        "expected_columns": [boxes[i] for i in order],
        "expected_count": count,
        "dimensions": [width, height],
        "single_column_hint": count == 1,
    }


def write_suite(directory: str | Path, page_count: int = 100, *, seed: int = 20261224) -> Path:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    manifest = []
    for page_index in range(page_count):
        page, metadata = make_page(page_index, seed=seed)
        filename = f"synthetic-{page_index:04d}.png"
        try:
            page.save(target / filename, format="PNG", optimize=False)
        finally:
            page.close()
        manifest.append({"path": filename, **metadata})
    manifest_path = target / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path
