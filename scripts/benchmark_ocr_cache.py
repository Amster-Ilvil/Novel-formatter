"""Measure the persistent OCR segment cache with 100-page synthetic input batches."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "ocr_cache_latest.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from ocr_synthetic_pages import write_suite


def _peak_rss_mb() -> float | None:
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, AttributeError):
        return None
    return value / (1024 * 1024) if platform.system() == "Darwin" else value / 1024


def _worker(manifest_path: Path, cache_root: Path) -> dict:
    from core.ocr_segment_cache import OcrSegmentCache, file_sha256

    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = [str((manifest_path.parent / row["path"]).resolve()) for row in entries]
    digests = {path: file_sha256(path) for path in paths}
    cache = OcrSegmentCache(cache_root, engine="synthetic-test-engine", runtime_id="synthetic-cache-v1")
    started = time.perf_counter()
    _cold_hits, cold_misses = cache.load_many(paths, "primary", image_sha256_by_path=digests)
    cold_lookup_seconds = time.perf_counter() - started

    result_by_path = {path: (f"synthetic-{index}", 0.95, None) for index, path in enumerate(paths)}
    started = time.perf_counter()
    save_many = getattr(cache, "save_many", None)
    if callable(save_many):
        save_many([
            (path, "primary", result_by_path[path], digests[path])
            for path in paths
        ])
        write_method = "save_many"
    else:
        for path in paths:
            cache.save(path, "primary", result_by_path[path], image_sha256=digests[path])
        write_method = "save"
    write_seconds = time.perf_counter() - started

    started = time.perf_counter()
    warm_hits, warm_misses = cache.load_many(paths, "primary", image_sha256_by_path=digests)
    warm_lookup_seconds = time.perf_counter() - started
    db_bytes = cache._db_path.stat().st_size if cache._db_path.exists() else 0
    cache.close()
    return {
        "pages": len({row["page"] for row in entries}),
        "entries": len(paths),
        "cold_misses": len(cold_misses),
        "cold_unexpected_hits": len(_cold_hits),
        "cache_write_method": write_method,
        "cache_write_seconds": write_seconds,
        "cold_lookup_seconds": cold_lookup_seconds,
        "warm_lookup_seconds": warm_lookup_seconds,
        "warm_hits": len(warm_hits),
        "warm_misses": len(warm_misses),
        "sqlite_bytes": db_bytes,
        "peak_rss_mb": _peak_rss_mb(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="result path (default preserves the committed baseline)",
    )
    parser.add_argument("--worker-manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-cache", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_manifest and args.worker_cache:
        print(json.dumps(_worker(args.worker_manifest, args.worker_cache), separators=(",", ":")))
        return 0
    if args.pages < 1 or args.repeats < 1:
        parser.error("--pages and --repeats must be positive")

    with tempfile.TemporaryDirectory(prefix="novel-ocr-cache-synthetic-") as temp:
        root = Path(temp)
        pages_dir = root / "pages"
        page_manifest = write_suite(pages_dir, args.pages)
        page_rows = json.loads(page_manifest.read_text(encoding="utf-8"))
        from PIL import Image
        from ocr_synthetic_pages import ROOT as PROJECT_ROOT
        crop_dir = root / "crops"
        crop_dir.mkdir(parents=True)
        crops = []
        crop_index = 0
        for row in page_rows:
            with Image.open(pages_dir / row["path"]) as source:
                image = source.convert("RGB")
            try:
                for column_index, box in enumerate(row["expected_columns"]):
                    path = crop_dir / f"crop-{crop_index:06d}.png"
                    crop = image.crop(tuple(box))
                    try:
                        crop.save(path, format="PNG", optimize=False)
                    finally:
                        crop.close()
                    crops.append({"path": str(path.relative_to(root)), "page": row["page_index"], "column": column_index})
                    crop_index += 1
            finally:
                image.close()
        cache_manifest = root / "cache_manifest.json"
        cache_manifest.write_text(json.dumps(crops), encoding="utf-8")

        trials = []
        for repeat in range(args.repeats):
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-manifest", str(cache_manifest), "--worker-cache", str(root / f"cache-{repeat}")],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode:
                raise RuntimeError(f"cache benchmark worker failed: {proc.stderr.strip()}")
            trial = json.loads(proc.stdout)
            trial["trial"] = repeat + 1
            trials.append(trial)
        payload = {
            "schema": "novel_formatter.synthetic_ocr_cache_benchmark.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
            "platform": platform.platform(),
            "fixture_source": "bundled Japanese OCR self-test strip; deterministic synthetic crops; no private pages or model weights",
            "scope": "SQLite OCR segment cache only; synthetic successful outputs; no external OCR model inference",
            "requested_pages_per_trial": args.pages,
            "repeats": args.repeats,
            "trials": trials,
            "summary": {
                "mean_cache_write_seconds": statistics.mean(row["cache_write_seconds"] for row in trials),
                "mean_cold_lookup_seconds": statistics.mean(row["cold_lookup_seconds"] for row in trials),
                "mean_warm_lookup_seconds": statistics.mean(row["warm_lookup_seconds"] for row in trials),
                "mean_peak_rss_mb": statistics.mean(row["peak_rss_mb"] for row in trials if row["peak_rss_mb"] is not None) if any(row["peak_rss_mb"] is not None for row in trials) else None,
                "entries_per_trial": trials[0]["entries"],
                "cache_results_complete": all(row["warm_hits"] == row["entries"] and row["warm_misses"] == 0 for row in trials),
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(args.output), "summary": payload["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
