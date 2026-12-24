#!/usr/bin/env python3
"""Render the scenario-level OCR benchmark comparison as a dependency-free SVG."""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _text(x: float, y: float, value: str, *, size: int = 13, anchor: str = "middle", extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Arial, sans-serif" font-size="{size}" fill="#243244" {extra}>'
        f'{escape(value)}</text>'
    )


def _panel(svg: list[str], x: int, title: str, scenarios: list[str], baseline: dict,
           after: dict, metric: str, maximum: float, ticks: list[float]) -> None:
    top, bottom, width = 125, 390, 405
    left, right = x + 45, x + width
    svg.append(_text(x + width / 2, 82, title, size=18))
    svg.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#526174"/>')
    svg.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#526174"/>')
    for tick in ticks:
        y = bottom - (tick / maximum) * (bottom - top)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#e3e8ee"/>')
        svg.append(_text(left - 9, y + 4, f"{tick:.0%}", size=11, anchor="end"))
    group_width = (right - left) / len(scenarios)
    bar_width = min(12, group_width * 0.27)
    for index, scenario in enumerate(scenarios):
        center = left + (index + 0.5) * group_width
        for offset, row, color in ((-bar_width / 2, baseline, "#c87842"),
                                   (bar_width / 2, after, "#3478b8")):
            value = float(row[scenario][metric])
            height = value / maximum * (bottom - top)
            svg.append(
                f'<rect x="{center + offset - bar_width / 2:.1f}" y="{bottom - height:.1f}" '
                f'width="{bar_width:.1f}" height="{height:.1f}" fill="{color}"/>'
            )
        svg.append(
            f'<text x="{center:.1f}" y="{bottom + 15}" text-anchor="end" '
            f'transform="rotate(-42 {center:.1f} {bottom + 15})" '
            f'font-family="Arial, sans-serif" font-size="10" fill="#243244">{escape(scenario)}</text>'
        )


def main() -> None:
    baseline = _load(ROOT / "reports" / "ocr_benchmark_baseline.json")
    after = _load(ROOT / "reports" / "ocr_benchmark_after.json")
    base_groups = baseline["trials"][0]["by_scenario"]
    after_groups = after["trials"][0]["by_scenario"]
    scenarios = sorted(base_groups)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="520" viewBox="0 0 1000 520">',
        '<rect width="1000" height="520" fill="#ffffff"/>',
        _text(500, 35, "Synthetic OCR geometry: main baseline vs optimized branch", size=21),
        _text(500, 57, "Each scenario: 10 pages per 100-page run; three independent runs", size=12),
    ]
    _panel(svg, 45, "False-positive rate by scenario", scenarios, base_groups, after_groups,
           "false_positive_rate", 0.5, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    _panel(svg, 540, "Matched column IoU by scenario", scenarios, base_groups, after_groups,
           "mean_matched_iou", 1.0, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    svg.extend([
        '<rect x="372" y="475" width="13" height="13" fill="#c87842"/>',
        _text(392, 486, "main baseline", size=12, anchor="start"),
        '<rect x="530" y="475" width="13" height="13" fill="#3478b8"/>',
        _text(550, 486, "optimized", size=12, anchor="start"),
        _text(500, 512, "Synthetic layouts only; no external OCR model inference.", size=11),
        '</svg>',
    ])
    output = ROOT / "reports" / "ocr_benchmark_comparison.svg"
    output.write_text("\n".join(svg) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
