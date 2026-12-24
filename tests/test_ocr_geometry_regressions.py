"""Synthetic OCR geometry and native page-evidence regressions."""
from __future__ import annotations

import sys
import os
import threading
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from adapters import apple_vision_adapter
from adapters import pdf_input
from adapters.ocr_engine_common import _run_bounded_crop_jobs
from adapters.paddle_ocr_worker import _iter_batch_outputs
from adapters.column_ocr_adapter import (
    DetectedColumn, _InkComponent, _merge_tilted_component_clusters,
    _remove_running_margin_artifacts, _should_assume_single_column_source,
    detect_vertical_columns,
)
from adapters.vision_backends.base import OCRBlock, OCRResult
from adapters.apple_vision_adapter import _ocr_result_blocks
from adapters.vision_backends.native_helper_backend import _map_bbox_from_vertical_preprocess
from adapters.result_export import export_text_result
from builder.epub_builder import build_epub
from core.artifact_pipeline import CheckpointStore
from core.runtime_task_state import RuntimeTaskRegistry
from models.document import Block, BlockType, BoundingBox, UnifiedDocument
from ocr_synthetic_pages import make_page, SCENARIOS
from scripts.benchmark_ocr_cache import DEFAULT_OUTPUT as CACHE_BENCHMARK_DEFAULT_OUTPUT
from scripts.benchmark_ocr_columns import (
    DEFAULT_OUTPUT as COLUMN_BENCHMARK_DEFAULT_OUTPUT,
    _mean_optional,
)


def _iou(a, b) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, right - left) * max(0, bottom - top)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1, area_a + area_b - inter)


class FakeVisionBackend:
    name = "test-native-vision"

    def is_available(self):
        return True, ""

    def recognize(self, _path, _config):
        return OCRResult(
            full_text="日本語の文章。\n本文です。",
            blocks=[
                OCRBlock(
                    text="日本語の文章。", confidence=0.91,
                    bbox=(0.70, 0.10, 0.12, 0.30),
                    candidates=[("日本語の文章。", 0.91), ("日本語の文書。", 0.54)],
                ),
                OCRBlock(text="本文です。", confidence=0.84, bbox=(0.70, 0.50, 0.12, 0.30)),
            ],
        )

    def close(self):
        return None


class OcrGeometryRegressions(unittest.TestCase):
    def test_benchmark_defaults_never_overwrite_committed_baselines(self):
        self.assertNotEqual(
            COLUMN_BENCHMARK_DEFAULT_OUTPUT,
            ROOT / "reports" / "ocr_benchmark_baseline.json",
        )
        self.assertNotEqual(
            CACHE_BENCHMARK_DEFAULT_OUTPUT,
            ROOT / "reports" / "ocr_cache_baseline.json",
        )

    def test_benchmark_memory_summary_handles_unavailable_rss(self):
        self.assertIsNone(_mean_optional([None, None]))
        self.assertEqual(_mean_optional([None, 100.0, 200.0]), 150.0)

    def test_tilt_merge_rejects_pairs_of_fully_supported_upright_columns(self):
        def cluster(center, top, bottom, count, width=10):
            items = []
            for index in range(count):
                y = round(top + (bottom - top - 10) * index / max(1, count - 1))
                items.append(_InkComponent(round(center - width / 2), y,
                                           round(center + width / 2), y + 10, 100))
            return {
                "components": items, "center": center, "weight": count,
                "count": count, "top": top, "bottom": bottom,
            }

        upright_pairs = [cluster(x, 10, 100, 5) for x in (100, 112, 300, 312)]
        self.assertEqual(
            len(_merge_tilted_component_clusters(upright_pairs, typical_width=10)), 4,
        )
        staggered_upright_pairs = [
            cluster(100, 10, 40, 5), cluster(112, 60, 90, 5),
            cluster(300, 10, 40, 5), cluster(312, 60, 90, 5),
        ]
        self.assertEqual(
            len(_merge_tilted_component_clusters(staggered_upright_pairs, typical_width=10)), 4,
        )

        def slanted_cluster(center, top, bottom, slope=0.05, count=8):
            items = []
            mid_y = (top + bottom - 10) / 2
            for index in range(count):
                y = round(top + (bottom - top - 10) * index / max(1, count - 1))
                x = center + slope * (y - mid_y)
                items.append(_InkComponent(round(x - 5), y, round(x + 5), y + 10, 100))
            return {
                "components": items, "center": center, "weight": count,
                "count": count, "top": top, "bottom": bottom,
            }

        staggered_slanted_pairs = [
            slanted_cluster(100, 0, 90), slanted_cluster(118, 40, 130),
            slanted_cluster(400, 0, 90), slanted_cluster(418, 40, 130),
        ]
        self.assertEqual(
            len(_merge_tilted_component_clusters(staggered_slanted_pairs, typical_width=10)), 4,
        )

        tilted_tails = [
            cluster(100, 447, 1141, 17, width=24),
            cluster(124, 1092, 1141, 2, width=24),
            cluster(430, 447, 1141, 17, width=24),
            cluster(454, 1092, 1141, 2, width=24),
        ]
        self.assertEqual(
            len(_merge_tilted_component_clusters(tilted_tails, typical_width=24)), 2,
        )

    def test_synthetic_layout_matrix_retains_columns_and_reading_order(self):
        for page_index, scenario in enumerate(SCENARIOS):
            with self.subTest(scenario=scenario):
                page, metadata = make_page(page_index)
                try:
                    columns = detect_vertical_columns(
                        page,
                        assume_single_column=_should_assume_single_column_source(page),
                    )
                    predicted = [
                        [column.left, column.top, column.right, column.bottom]
                        for column in columns
                    ]
                    expected = metadata["expected_columns"]
                    self.assertEqual(len(predicted), len(expected))
                    self.assertTrue(all(a[0] + a[2] >= b[0] + b[2] for a, b in zip(predicted, predicted[1:])))
                    self.assertTrue(all(_iou(p, e) >= 0.50 for p, e in zip(predicted, expected)))
                finally:
                    page.close()

    def test_mildly_tilted_body_opening_retains_column_iou(self):
        page, metadata = make_page(4)
        try:
            columns = detect_vertical_columns(
                page,
                assume_single_column=_should_assume_single_column_source(page),
            )
            predicted = [
                [column.left, column.top, column.right, column.bottom]
                for column in columns
            ]
            self.assertEqual(len(predicted), 4)
            self.assertTrue(all(
                _iou(actual, expected) >= 0.80
                for actual, expected in zip(predicted, metadata["expected_columns"])
            ))
        finally:
            page.close()

    def test_mixed_column_tilt_keeps_each_physical_column_whole(self):
        page, metadata = make_page(4, tilt_by_column=(1.0, 1.5, 2.2, 2.9))
        try:
            columns = detect_vertical_columns(
                page,
                assume_single_column=_should_assume_single_column_source(page),
            )
            predicted = [
                [column.left, column.top, column.right, column.bottom]
                for column in columns
            ]
            self.assertEqual(len(predicted), 4)
            self.assertTrue(all(
                _iou(actual, expected) >= 0.50
                for actual, expected in zip(predicted, metadata["expected_columns"])
            ))
        finally:
            page.close()

    def test_fifteen_degree_columns_are_not_split_into_fragment_crops(self):
        page, metadata = make_page(4, tilt_by_column=(12.0, 12.0, 12.0, 12.0))
        try:
            columns = detect_vertical_columns(
                page,
                assume_single_column=_should_assume_single_column_source(page),
            )
            predicted = [
                [column.left, column.top, column.right, column.bottom]
                for column in columns
            ]
            self.assertEqual(len(predicted), 4)
            self.assertTrue(all(
                _iou(actual, expected) >= 0.50
                for actual, expected in zip(predicted, metadata["expected_columns"])
            ))
        finally:
            page.close()

    def test_left_tilted_columns_rejoin_in_descending_y_order(self):
        page, metadata = make_page(4, tilt_by_column=(-12.0, -12.0, -12.0, -12.0))
        try:
            columns = detect_vertical_columns(
                page,
                assume_single_column=_should_assume_single_column_source(page),
            )
            predicted = [
                [column.left, column.top, column.right, column.bottom]
                for column in columns
            ]
            self.assertEqual(len(predicted), 4)
            self.assertTrue(all(
                _iou(actual, expected) >= 0.50
                for actual, expected in zip(predicted, metadata["expected_columns"])
            ))
        finally:
            page.close()

    def test_tilted_body_opening_spans_survive_running_margin_cleanup(self):
        spans = ((447, 590), (623, 644), (681, 1141))
        tilted_components = []
        columns = [
            DetectedColumn(
                left=100 + index * 250,
                top=428,
                right=320 + index * 250,
                bottom=1160,
                hard_left=100 + index * 250,
                hard_right=320 + index * 250,
                ink_score=500.0,
                content_spans=spans,
                estimated_chars=20,
            )
            for index in range(4)
        ]
        for index in range(4):
            for row in range(20):
                y = 450 + row * 35
                x = 100 + index * 250 + round((y - 450) * 0.27)
                tilted_components.append(_InkComponent(x, y, x + 24, y + 24, 300))
        cleaned = _remove_running_margin_artifacts(
            columns,
            page_width=1200,
            page_height=1280,
            tilt_components=tilted_components,
            component_scale=1.0,
        )
        self.assertEqual(len(cleaned), 4)
        for column in cleaned:
            self.assertEqual(column.top, 428)
            self.assertIn((447, 590), column.content_spans)

    def test_short_header_in_wide_upright_columns_is_still_removed(self):
        header = (100, 250)
        upright_components = []
        columns = [
            DetectedColumn(
                left=100 + index * 250,
                top=80,
                right=320 + index * 250,
                bottom=1141,
                hard_left=100 + index * 250,
                hard_right=320 + index * 250,
                ink_score=500.0,
                content_spans=(header, (400, 1100)),
                estimated_chars=20,
            )
            for index in range(4)
        ]
        for index in range(4):
            x = 170 + index * 250
            upright_components.extend(
                _InkComponent(x, y, x + 18, y + 20, 300)
                for y in range(120, 1081, 40)
            )
        cleaned = _remove_running_margin_artifacts(
            columns,
            page_width=1200,
            page_height=1280,
            tilt_components=upright_components,
            component_scale=1.0,
        )
        self.assertEqual(len(cleaned), 4)
        for column in cleaned:
            self.assertNotIn(header, column.content_spans)

    def test_native_helper_bbox_uses_upper_left_origin_with_and_without_preprocess(self):
        for actual, expected in zip(
            _map_bbox_from_vertical_preprocess((0.2, 0.2, 0.3, 0.1), None),
            (0.2, 0.7, 0.3, 0.1),
        ):
            self.assertAlmostEqual(actual, expected)

    def test_unfiltered_numeric_observation_keeps_its_native_bbox(self):
        blocks = _ocr_result_blocks(
            [OCRBlock(text="123", confidence=0.88, bbox=(0.1, 0.8, 0.2, 0.05))],
            ["123"], 1, 0, ocr_mode="ja_vertical", running_headers=set(),
            filter_running_headers=False,
        )
        self.assertIsNotNone(blocks)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].text, "123")
        for actual, expected in zip(
            (blocks[0].bbox.x, blocks[0].bbox.y, blocks[0].bbox.w, blocks[0].bbox.h),
            (0.1, 0.8, 0.2, 0.05),
        ):
            self.assertAlmostEqual(actual, expected)

    def test_pdf_page_cache_fingerprint_changes_after_same_size_replacement(self):
        with tempfile.TemporaryDirectory(prefix="novel-pdf-fingerprint-test-") as temp:
            path = Path(temp) / "book.pdf"
            replacement = Path(temp) / "replacement.pdf"
            path.write_bytes(b"AAAA")
            before_stat = path.stat()
            before = pdf_input._source_fingerprint(str(path), 300)
            replacement.write_bytes(b"BBBB")
            os.utime(replacement, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
            os.replace(replacement, path)
            os.utime(path, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
            after_stat = path.stat()
            self.assertEqual(after_stat.st_size, before_stat.st_size)
            self.assertEqual(after_stat.st_mtime_ns, before_stat.st_mtime_ns)
            self.assertNotEqual(pdf_input._source_fingerprint(str(path), 300), before)

    def test_hayai_crop_helper_is_included_in_engine_cache_fingerprint(self):
        source = (ROOT / "ui" / "ocr" / "run_controller.py").read_text(encoding="utf-8")
        self.assertIn('if engine_id == "hayai_ocr":', source)
        self.assertIn('"vertical_crop_segments.py"', source)

    def test_paddle_batch_failure_isolated_to_current_chunk(self):
        batch_calls = []

        def batch_call(paths):
            batch_calls.append(tuple(paths))
            if len(batch_calls) == 1:
                raise RuntimeError("synthetic bad page in first chunk")
            return [f"batch:{path}" for path in paths]

        results = list(_iter_batch_outputs(
            ["p1", "p2", "p3", "p4", "p5"], 2, batch_call,
            lambda path: f"single:{path}",
        ))
        self.assertEqual(batch_calls, [("p1", "p2"), ("p3", "p4"), ("p5",)])
        self.assertEqual(
            results,
            ["single:p1", "single:p2", "batch:p3", "batch:p4", "batch:p5"],
        )

    def test_cancelled_crop_never_publishes_a_partial_output(self):
        with tempfile.TemporaryDirectory(prefix="novel-crop-cancel-test-") as temp:
            root = Path(temp)
            source = root / "page.png"
            output = root / "crops"
            with Image.new("RGB", (120, 240), "white") as page:
                page.putpixel((40, 60), (0, 0, 0))
                page.save(source)

            cancelled = {"value": False}
            original_save = Image.Image.save

            def save_then_cancel(image, *args, **kwargs):
                original_save(image, *args, **kwargs)
                cancelled["value"] = True

            with mock.patch.object(Image.Image, "save", save_then_cancel):
                with self.assertRaises(InterruptedError):
                    apple_vision_adapter.crop_for_ocr(
                        str(source), crop_top=0.1, out_dir=str(output),
                        cancel_check=lambda: cancelled["value"],
                    )
            self.assertEqual(list(output.glob("*")), [])

    def test_crop_queue_is_bounded_and_stops_submitting_on_cancel(self):
        started = []
        lock = threading.Lock()
        release = threading.Event()

        def worker(entry):
            with lock:
                started.append(entry)
            release.wait(timeout=2)
            return entry

        def cancel_check():
            with lock:
                should_cancel = len(started) >= 2
            if should_cancel:
                release.set()
            return should_cancel

        _completed, cancelled = _run_bounded_crop_jobs(
            list(range(25)), worker, max_workers=2, cancel_check=cancel_check,
        )
        self.assertTrue(cancelled)
        self.assertLessEqual(len(started), 2)
        self.assertLess(len(started), 25)

    def test_checkpoint_resume_and_task_cancellation_state(self):
        with tempfile.TemporaryDirectory(prefix="novel-checkpoint-test-") as temp:
            store = CheckpointStore(temp)
            store.begin(stage="multi_ocr", signature="synthetic", page_lineage_hash="pages-v1")
            store.mark(
                stage="multi_ocr", signature="synthetic", step="page-1",
                cache_key="result-1", reused=False,
            )
            store.finish(stage="multi_ocr", signature="synthetic", status="interrupted")

            resumed = CheckpointStore(temp).begin(
                stage="multi_ocr", signature="synthetic", page_lineage_hash="pages-v1",
            )
            self.assertEqual(resumed["status"], "running")
            self.assertEqual(resumed["completed_steps"]["page-1"]["cache_key"], "result-1")

        tasks = RuntimeTaskRegistry()
        tasks.start("task-1", "ocr", checkpoint_signature="synthetic", resume_supported=True)
        self.assertEqual(tasks.request_cancel("task-1").status, "cancelling")
        state = tasks.finish("task-1", "cancelled", resume_supported=True)
        self.assertEqual(state.status, "cancelled")
        self.assertTrue(state.resume_supported)

    def test_txt_and_epub_exports_preserve_synthetic_unicode_content(self):
        doc = UnifiedDocument()
        doc.metadata.title = "合成テスト"
        doc.metadata.language = "ja"
        doc.blocks = [
            Block(type=BlockType.CHAPTER, text="第一章"),
            Block(type=BlockType.PARAGRAPH, text="合成 OCR の本文。"),
        ]
        with tempfile.TemporaryDirectory(prefix="novel-export-test-") as temp:
            txt_path = Path(export_text_result(doc, str(Path(temp) / "book"), "text"))
            self.assertEqual(txt_path.read_text(encoding="utf-8"), "第一章\n\n合成 OCR の本文。\n")
            epub_path = Path(temp) / "book.epub"
            build_epub(doc, str(epub_path), vertical=True, verbose=False)
            self.assertTrue(epub_path.is_file())
            with zipfile.ZipFile(epub_path) as archive:
                self.assertIsNone(archive.testzip())
                xhtml = "\n".join(
                    archive.read(name).decode("utf-8")
                    for name in archive.namelist() if name.endswith(".xhtml")
                )
            self.assertIn("合成 OCR の本文。", xhtml)
        transformed = {
            "rotation": "left", "original_width": 100, "original_height": 200,
            "crop_left": 10, "crop_top": 20, "crop_width": 40, "crop_height": 100,
            "to_original_affine": [0, -1, 50, 1, 0, 20],
        }
        mapped = _map_bbox_from_vertical_preprocess((0.2, 0.25, 0.1, 0.2), transformed)
        for actual, expected in zip(mapped, (0.2, 0.75, 0.08, 0.05)):
            self.assertAlmostEqual(actual, expected)

    def test_apple_vision_adapter_keeps_page_boxes_through_document_roundtrip(self):
        backend = FakeVisionBackend()
        with tempfile.TemporaryDirectory(prefix="novel-ocr-box-test-") as temp:
            page_path = Path(temp) / "page-001.png"
            with Image.new("RGB", (100, 200), "white") as page:
                page.save(page_path)
            with mock.patch.object(apple_vision_adapter.BackendFactory, "create", return_value=backend):
                doc = apple_vision_adapter.run(
                    input_paths=[str(page_path)],
                    page_overrides={1: BlockType.PARAGRAPH.value},
                    verbose=False,
                )

        self.assertEqual([block.text for block in doc.blocks], ["日本語の文章。", "本文です。"])
        for actual, expected in zip(
            (doc.blocks[0].bbox.x, doc.blocks[0].bbox.y, doc.blocks[0].bbox.w, doc.blocks[0].bbox.h),
            (0.70, 0.10, 0.12, 0.30),
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(doc.blocks[0].confidence, 0.91)
        self.assertEqual(doc.blocks[0].metadata["ocr_alternatives"][1]["text"], "日本語の文書。")
        restored = UnifiedDocument.from_dict(doc.to_dict())
        self.assertEqual(restored.blocks[1].bbox, doc.blocks[1].bbox)


if __name__ == "__main__":
    unittest.main()
