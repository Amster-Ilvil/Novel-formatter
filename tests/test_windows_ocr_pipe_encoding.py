"""OCR worker pipes must carry Japanese JSONL on Windows ANSI code pages."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.ocr_engine_common import iter_worker_jsonl
from adapters.subprocess_watchdog import utf8_text_pipe_kwargs, utf8_worker_env


class WindowsOcrPipeEncodingTests(unittest.TestCase):
    def test_pipe_helpers_force_utf8(self):
        env = utf8_worker_env({"KEEP": "1"})
        self.assertEqual(env["KEEP"], "1")
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
        pipes = utf8_text_pipe_kwargs()
        self.assertEqual(pipes["encoding"], "utf-8")
        self.assertTrue(pipes["text"])

    def test_worker_jsonl_roundtrip_keeps_japanese_text(self):
        script = (
            "import json,sys;"
            "sys.stdout.write(json.dumps({'ok': True, 'path': 'page.png', "
            "'blocks': [{'text': '縦書きの本文'}]}, ensure_ascii=False) + '\\n');"
            "sys.stdout.flush()"
        )
        rows = list(iter_worker_jsonl(
            [sys.executable, "-c", script],
            engine_label="encoding-probe",
        ))
        self.assertEqual(len(rows), 1)
        path, blocks, error = rows[0]
        self.assertEqual(path, "page.png")
        self.assertIsNone(error)
        self.assertEqual(blocks[0]["text"], "縦書きの本文")


if __name__ == "__main__":
    unittest.main()
