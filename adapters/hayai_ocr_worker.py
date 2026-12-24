#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Persistent Hayai OCR worker for Novel Formatter.

The worker accepts already-isolated text crops over a JSONL stream.  It never
performs page layout detection; geometry and reading order stay in the parent
process.  Batch requests are forwarded to HayaiOcr in one model call.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

# Direct worker execution sets sys.path[0] to ``adapters``; add the project
# root explicitly so local ``utils`` and ``adapters`` packages cannot disappear.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image

class _StatusEmitter:
    def __init__(self) -> None:
        self.enabled = os.environ.get("NOVEL_FORMATTER_HAYAI_STATUS") == "1"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._phase = ""
        self._started = 0.0
        self._thread: threading.Thread | None = None

    def send(self, payload: dict) -> None:
        with self._lock:
            print(json.dumps(payload, ensure_ascii=False), flush=True)

    def start(self, phase: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._phase = phase
            self._started = time.monotonic()
        # Emit every phase transition immediately, then keep the existing
        # 15-second heartbeat for genuinely long imports/model loads.
        self.send({"status": phase, "elapsed_seconds": 0})
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="hayai-status")
            self._thread.start()

    def phase(self, phase: str) -> None:
        self.start(phase)

    def pause(self) -> None:
        with self._lock:
            self._phase = ""

    def _run(self) -> None:
        while not self._stop.wait(15.0):
            with self._lock:
                phase = self._phase
                started = self._started
            if not phase:
                continue
            self.send({
                "status": phase,
                "elapsed_seconds": int(time.monotonic() - started),
            })

    def close(self) -> None:
        self._stop.set()



def _release_accelerator_cache() -> None:
    try:
        import gc
        gc.collect()
    except Exception:
        pass


def _configure_runtime(recognizer) -> tuple[object, str]:
    return nullcontext, str(getattr(recognizer, "device", "CPUExecutionProvider"))


_LAST_EFFECTIVE_BATCH = 0


def _recognize_direct(recognizer, inference_context, ordered: list[str], max_new_tokens: int) -> list[dict]:
    sizes: list[list[int]] = []
    for path in ordered:
        with Image.open(path) as probe:
            sizes.append(list(probe.size))
    with inference_context():
        values = recognizer(ordered, max_new_tokens=max_new_tokens, repetition_penalty=1.0)
    texts = [values] if isinstance(values, str) else list(values)
    if len(texts) != len(ordered):
        raise RuntimeError(f"Hayai OCR 批量返回数量异常：输入 {len(ordered)}，返回 {len(texts)}")
    output: list[dict] = []
    for path, input_size, text in zip(ordered, sizes, texts):
        value = str(text or "").strip()
        blocks = [{
            "text": value,
            "confidence": 0.0,
            "confidence_kind": "uncalibrated",
            "box": None,
            "input_size": input_size,
            "orientation": "vertical-preserved",
        }] if value else []
        output.append({
            "ok": True, "path": path, "blocks": blocks,
            "input_size": input_size, "orientation": "vertical-preserved",
        })
    return output


def _recognize_batch(recognizer, inference_context, paths: list[str], max_new_tokens: int) -> tuple[list[dict], int, bool]:
    """Run a batch and halve on pressure before falling back to per-item work.

    An inference failure on a batch is isolated by splitting it; success on
    other crops does not silently turn a failed crop into accepted text.
    """
    global _LAST_EFFECTIVE_BATCH
    ordered = [str(path) for path in paths]
    if not ordered:
        return [], 0, False
    try:
        result = _recognize_direct(recognizer, inference_context, ordered, max_new_tokens)
        _LAST_EFFECTIVE_BATCH = max(_LAST_EFFECTIVE_BATCH, len(ordered))
        return result, len(ordered), False
    except Exception as first_error:
        _release_accelerator_cache()
        if len(ordered) > 1:
            middle = max(1, len(ordered) // 2)
            left, left_size, left_backoff = _recognize_batch(recognizer, inference_context, ordered[:middle], max_new_tokens)
            right, right_size, right_backoff = _recognize_batch(recognizer, inference_context, ordered[middle:], max_new_tokens)
            return left + right, max(left_size, right_size), True or left_backoff or right_backoff
        path = ordered[0]
        try:
            result = _recognize_direct(recognizer, inference_context, [path], max_new_tokens)
            _LAST_EFFECTIVE_BATCH = max(_LAST_EFFECTIVE_BATCH, 1)
            return result, 1, True
        except Exception as exc:
            return [{"ok": False, "path": path, "error": str(exc or first_error)}], 1, True


class _HayaiONNXRecognizer:
    """Run the pinned Hayai v2.7 INT8 graph pair through ONNX Runtime CPU."""

    def __init__(self, model_dir: Path, *, max_num_patches: int, threads: int):
        model_dir = model_dir.expanduser().resolve()
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        from inference_onnx import HayaiONNXPipeline
        from tokenizers import Tokenizer
        if not callable(getattr(Tokenizer, "decode", None)):
            raise RuntimeError("Hayai requires tokenizers.Tokenizer.decode; install tokenizers>=0.22.2,<1")

        self.model_dir = model_dir
        self.max_num_patches = max(1, int(max_num_patches or 256))
        self.device = "CPUExecutionProvider"
        self.pipeline = HayaiONNXPipeline(
            model_dir=model_dir,
            precision="int8",
            providers=["CPUExecutionProvider"],
            num_threads=max(1, int(threads or 4)),
        )

    def __call__(self, images, *, max_new_tokens=128, repetition_penalty=1.0):
        if repetition_penalty != 1.0:
            raise ValueError("Hayai ONNX OCR requires repetition_penalty=1.0")
        single = isinstance(images, (str, Path, Image.Image))
        batch = [images] if single else list(images)
        pil_images = []
        for item in batch:
            if isinstance(item, Image.Image):
                pil_images.append(item.convert("RGB"))
            else:
                with Image.open(item) as src:
                    pil_images.append(src.convert("RGB"))
        result = self.pipeline.ocr(
            pil_images[0] if single else pil_images,
            max_patches=self.max_num_patches,
            max_new_tokens=max_new_tokens,
            batch_size=max(1, min(4, len(pil_images))),
        )
        return result


def main() -> None:
    from adapters.hayai_ocr_adapter import (
        HAYAI_ONNX_REVISION, _resolved_model_cache,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--backend", choices=("onnx_int8",), default="onnx_int8")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-num-patches", type=int, default=256)
    args = parser.parse_args()
    if not args.stream:
        parser.error("Hayai worker currently requires --stream")

    status = _StatusEmitter()
    status.start("startup")
    try:
        status.phase("import_onnx")
        import onnxruntime as ort
        threads = int(os.environ.get("NOVEL_FORMATTER_HAYAI_OCR_THREADS", "4") or 4)
        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime 未提供 CPUExecutionProvider")
        status.phase("load_model")
        recognizer = _HayaiONNXRecognizer(
            _resolved_model_cache(),
            max_num_patches=max(1, int(args.max_num_patches or 256)),
            threads=threads,
        )
        inference_context, device_label = nullcontext, "CPUExecutionProvider"
        device_warning = ""
    except Exception as exc:
        status.pause()
        status.send({"ok": False, "path": "", "error": f"Hayai OCR 模型初始化失败: {exc}"})
        raise SystemExit(1)

    status.pause()
    status.send({
        "ok": True,
        "ready": True,
        "device": device_label,
        "backend": "onnx_int8",
        "quantize": "int8",
        "requested_quantize": "int8",
        "effective_quantize": "int8",
        "warning": device_warning,
        "model": str(recognizer.model_dir),
        "model_revision": HAYAI_ONNX_REVISION,
        "input_contract": "isolated-crop-batch",
        "max_num_patches": int(getattr(recognizer, "max_num_patches", args.max_num_patches)),
        "offline_mode": True,
    })

    max_new_tokens = max(32, min(192, int(args.max_new_tokens or 128)))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"请求 JSON 无效: {exc}"}, ensure_ascii=False), flush=True)
            continue
        if request.get("command") == "close":
            status.close()
            status.send({"ok": True, "closed": True})
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os._exit(0)

        raw_paths = request.get("paths")
        if not isinstance(raw_paths, list):
            raw_path = str(request.get("path") or "")
            raw_paths = [raw_path] if raw_path else []
        paths = [str(path) for path in raw_paths if str(path)]
        if paths:
            status.start("recognition")
            items, effective_batch, backoff = _recognize_batch(recognizer, inference_context, paths, max_new_tokens)
            status.pause()
        else:
            items, effective_batch, backoff = [], 0, False
        if paths and backoff:
            try:
                from utils.hardware_runtime import current_available_memory_gb
                from utils.ocr_runtime_calibration import record
                record(
                    "hayai", batch_size=len(paths), elapsed_seconds=0.001,
                    items=len(paths), available_memory_gb=current_available_memory_gb(),
                    success=False, resource_error=True,
                )
            except Exception:
                pass
        response = {
            "ok": bool(paths),
            "items": items,
            "effective_batch": effective_batch,
            "backoff": backoff,
        }
        if not paths:
            response["error"] = "缺少 paths"
        if "request_id" in request:
            response["request_id"] = request["request_id"]
        status.send(response)


if __name__ == "__main__":
    main()
