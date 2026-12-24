"""Repeatable synthetic geometry/batch benchmark; external OCR models are not invoked."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "ocr_benchmark_latest.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from ocr_synthetic_pages import write_suite


def _box_iou(a: list[int], b: list[int]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _mean_optional(values) -> float | None:
    available = [float(value) for value in values if value is not None]
    return statistics.mean(available) if available else None


def _score_page(predicted: list[list[int]], expected: list[list[int]]) -> dict:
    pairs = sorted(
        ((_box_iou(p, e), pi, ei) for pi, p in enumerate(predicted) for ei, e in enumerate(expected)),
        reverse=True,
    )
    matched_pred, matched_expected, ious = set(), set(), []
    for overlap, pi, ei in pairs:
        if overlap < 0.25:
            break
        if pi in matched_pred or ei in matched_expected:
            continue
        matched_pred.add(pi)
        matched_expected.add(ei)
        ious.append(overlap)
    expected_centers = [(box[0] + box[2]) / 2 for box in expected]
    predicted_centers = [(box[0] + box[2]) / 2 for box in predicted]
    matched_pairs = []
    used_pred, used_expected = set(), set()
    for overlap, pi, ei in pairs:
        if overlap < 0.25:
            break
        if pi in used_pred or ei in used_expected:
            continue
        used_pred.add(pi)
        used_expected.add(ei)
        matched_pairs.append((pi, ei))
    mapped = [ei for pi, ei in sorted(matched_pairs)]
    order_ok = all(a > b for a, b in zip(predicted_centers, predicted_centers[1:]))
    relative_order_ok = all(a < b for a, b in zip(mapped, mapped[1:]))
    return {
        "predicted": len(predicted),
        "expected": len(expected),
        "matched": len(matched_pred),
        "false_positives": len(predicted) - len(matched_pred),
        "misses": len(expected) - len(matched_expected),
        "ious": ious,
        "right_to_left_order": bool(order_ok and relative_order_ok),
    }


def _worker(manifest_path: Path) -> dict:
    from PIL import Image
    from adapters.column_ocr_adapter import _should_assume_single_column_source, detect_vertical_columns
    try:
        import resource
    except ImportError:
        resource = None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    page_rows = []
    failures = 0
    started = time.perf_counter()
    for metadata in manifest:
        page_started = time.perf_counter()
        error = ""
        boxes = []
        try:
            with Image.open(manifest_path.parent / metadata["path"]) as source:
                image = source.convert("RGB")
            try:
                columns = detect_vertical_columns(
                    image,
                    assume_single_column=_should_assume_single_column_source(image),
                )
                boxes = [[int(c.left), int(c.top), int(c.right), int(c.bottom)] for c in columns]
            finally:
                image.close()
        except Exception as exc:  # benchmark records isolated per-page failures
            error = f"{type(exc).__name__}: {exc}"
        score = _score_page(boxes, metadata["expected_columns"])
        if error or not boxes:
            failures += 1
        row = {
            "page_index": metadata["page_index"],
            "scenario": metadata["scenario"],
            "expected": metadata["expected_count"],
            "predicted": len(boxes),
            "matched": score["matched"],
            "false_positives": score["false_positives"],
            "misses": score["misses"],
            "mean_iou": statistics.mean(score["ious"]) if score["ious"] else 0.0,
            "iou_sum": sum(score["ious"]),
            "right_to_left_order": score["right_to_left_order"],
            "elapsed_seconds": time.perf_counter() - page_started,
            "error": error,
            "predicted_boxes": boxes,
        }
        page_rows.append(row)
        by_scenario[metadata["scenario"]].append(row)

    def summarize(rows: list[dict]) -> dict:
        expected = sum(row["expected"] for row in rows)
        predicted = sum(row["predicted"] for row in rows)
        matched = sum(row["matched"] for row in rows)
        return {
            "pages": len(rows),
            "columns_expected": expected,
            "columns_predicted": predicted,
            "column_recall": matched / expected if expected else 0.0,
            "false_positive_rate": (predicted - matched) / predicted if predicted else 0.0,
            "mean_matched_iou": sum(row["iou_sum"] for row in rows) / max(1, sum(row["matched"] for row in rows)),
            "right_to_left_order_rate": sum(row["right_to_left_order"] for row in rows) / max(1, len(rows)),
            "failures": sum(bool(row["error"]) or row["predicted"] == 0 for row in rows),
            "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
        }

    peak_rss_mb = None
    if resource is not None:
        try:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_rss_mb = rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024
        except (AttributeError, OSError):
            pass
    return {
        "pages": len(manifest),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_rss_mb": peak_rss_mb,
        "failures": failures,
        "failure_rate": failures / max(1, len(manifest)),
        "metrics": summarize(page_rows),
        "by_scenario": {name: summarize(rows) for name, rows in sorted(by_scenario.items())},
        "page_results": page_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="result path (default preserves the committed baseline)",
    )
    parser.add_argument("--fixtures", type=Path, default=None, help="reuse an existing generated fixture directory")
    parser.add_argument("--worker-manifest", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_manifest:
        print(json.dumps(_worker(args.worker_manifest), ensure_ascii=False, separators=(",", ":")))
        return 0

    if args.pages < 1 or args.repeats < 1:
        parser.error("--pages and --repeats must be positive")
    if args.fixtures:
        fixture_dir = args.fixtures.resolve()
        manifest_path = fixture_dir / "manifest.json"
        if not manifest_path.is_file():
            parser.error(f"fixture manifest not found: {manifest_path}")
    else:
        fixture_dir = Path(tempfile.mkdtemp(prefix="novel-ocr-synthetic-"))
        manifest_path = write_suite(fixture_dir, args.pages)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(manifest) != args.pages:
            parser.error(f"manifest has {len(manifest)} pages; expected {args.pages}")
        trials = []
        for _ in range(args.repeats):
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-manifest", str(manifest_path)],
                check=False, capture_output=True, text=True,
            )
            if proc.returncode:
                raise RuntimeError(f"benchmark worker failed: {proc.stderr.strip()}")
            trials.append(json.loads(proc.stdout))
        payload = {
            "schema": "novel_formatter.synthetic_ocr_geometry_benchmark.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "fixture_source": "assets/screenai/selftest_ja_vertical.png; generated layouts only; no private pages or model weights",
            "scope": "column geometry and image-load path only; no external OCR model inference",
            "requested_pages_per_run": args.pages,
            "repeats": args.repeats,
            "trials": trials,
            "summary": {
                "mean_elapsed_seconds": statistics.mean(t["elapsed_seconds"] for t in trials),
                "mean_peak_rss_mb": _mean_optional(t["peak_rss_mb"] for t in trials),
                "peak_rss_available": any(t["peak_rss_mb"] is not None for t in trials),
                "mean_column_recall": statistics.mean(t["metrics"]["column_recall"] for t in trials),
                "mean_false_positive_rate": statistics.mean(t["metrics"]["false_positive_rate"] for t in trials),
                "mean_matched_iou": statistics.mean(t["metrics"]["mean_matched_iou"] for t in trials),
                "mean_right_to_left_order_rate": statistics.mean(t["metrics"]["right_to_left_order_rate"] for t in trials),
                "mean_failure_rate": statistics.mean(t["failure_rate"] for t in trials),
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(args.output), "summary": payload["summary"]}, ensure_ascii=False, indent=2))
    finally:
        if not args.fixtures:
            import shutil
            shutil.rmtree(fixture_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
