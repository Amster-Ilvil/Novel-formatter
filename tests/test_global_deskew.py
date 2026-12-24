"""Deskew gates, source geometry, worker boundary and Hayai API regression."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.page_deskew import corrected_page, map_item, map_column
from adapters.column_ocr_adapter import DetectedColumn, run
from adapters.hayai_ocr_adapter import HAYAI_RUNTIME_MARKER, HAYAI_TOKENIZERS_SPEC


def page():
    """Many independent glyph-sized strokes in portrait columns."""
    im = Image.new("RGB",(900,1200),"white")
    d = ImageDraw.Draw(im)
    for x in range(150,800,64):
        for k,y in enumerate(range(110,1060,36)):
            d.rectangle((x,y,x+10,y+20),fill="black")
            d.rectangle((x+13,y+5,x+24,y+8+k%3),fill="black")
            d.rectangle((x+15,y+13,x+22,y+20),fill="black")
    return im


class DeskewTest(unittest.TestCase):
    def test_original_and_tilt(self):
        with page() as im:
            same, tx=corrected_page(im)
            self.assertIs(same,im)
            self.assertFalse(tx.applied)
            with im.rotate(6,expand=True,fillcolor="white") as tilted:
                corrected, tx=corrected_page(tilted)
                self.assertTrue(tx.applied,tx)
                self.assertAlmostEqual(tx.angle,-6,delta=.7)
                self.assertEqual(tx.source_size,tilted.size)
                for pt in [(0,0),(400,500),tx.corrected_size]:
                    back=tx.inverse.inverse().map_point(*tx.inverse.map_point(*pt))
                    self.assertAlmostEqual(pt[0],back[0],places=6)
                    self.assertAlmostEqual(pt[1],back[1],places=6)
                corrected.close()

    def test_horizontal_rotated_and_mixed_images_unchanged(self):
        with page() as im:
            for angle in [90,96]:
                with im.rotate(angle,expand=True,fillcolor="white") as rotated:
                    same, tx=corrected_page(rotated)
                    self.assertIs(same,rotated,tx)
            d=ImageDraw.Draw(im)
            d.rectangle((250,250,650,700),fill="#151515")
            with im.rotate(6,expand=True,fillcolor="white") as mixed:
                same,tx=corrected_page(mixed)
                self.assertIs(same,mixed,tx)

    def test_fixed_roi_never_clips_and_uses_same_canvas(self):
        with page() as im:
            with im.rotate(6,expand=True,fillcolor="white") as rotated:
                working,tx=corrected_page(rotated,(0,0,1,1))
                self.assertTrue(tx.applied,tx)
                self.assertEqual(working.size,rotated.size)
                working.close()
                same,tx=corrected_page(rotated,(.2,.2,.8,.8))
                self.assertIs(same,rotated,tx)

    def test_worker_boundary_corrects_internal_canvas_and_returns_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            source=tmp/"original.png"
            with page() as im:
                with im.rotate(6,expand=True,fillcolor="white") as tilt:
                    tilt.save(source)
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            captures=[];previews=[]
            def fake_inner(paths,**options):
                pp=paths[0]
                self.assertNotEqual(pp,str(source))
                self.assertTrue(Path(pp).exists())
                col=DetectedColumn(300,100,320,700,295,325,10,
                                   content_spans=((100,150),), supplemental_boxes=((300,100,320,150),))
                options["engine_options"]["column_preview_callback"](pp,[col],"split")
                captures.append(pp)
                yield pp,[{"text":"日本語の文章です。","layout_group":"fixed_region_column","preserve_ocr_item":True,"box":col.polygon(),"column_left":300,"column_top":100,
                           "column_right":320,"column_bottom":700,"column_hard_left":295,"column_hard_right":325,
                           "column_supplemental_boxes":[[300,100,320,150]],"black_ink_content_spans":[[100,150]]}],None
            options={"column_shared_prepare_dir":str(tmp/"shared"),
                     "column_preview_callback":lambda pp,cs,stage:previews.append((pp,cs,stage))}
            with mock.patch("adapters.column_ocr_adapter._iter_column_pages",side_effect=fake_inner):
                for _ in range(2):
                    doc=run(input_paths=[str(source)],recognition_engine="hayai_ocr",
                            column_global_deskew=True,engine_options=options,
                            verbose=False,filter_running_headers=False)
                    self.assertEqual(doc.pages[0].image_path,str(source))
                    block=next(b for b in doc.blocks if b.metadata.get("column_deskew"))
                    self.assertTrue(block.metadata["column_deskew"]["source_polygon"])
                    self.assertTrue(0<=block.bbox.x<=1)
                    self.assertEqual(previews[-1][0],str(source))
                    self.assertNotEqual(previews[-1][1][0].left,300)
                    # Corrupt the working image: next run must reconstruct it.
                    Path(captures[-1]).write_bytes(b"invalid image")
            self.assertEqual(captures[0],captures[1])
            self.assertEqual(before,hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(len(set(captures)),1)

    def test_default_and_unsafe_modes_use_exact_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"original.png"
            with page() as im:im.save(source)
            def fake_inner(paths,**kwargs):
                self.assertEqual(paths,[str(source)])
                yield paths[0],[{"text":"日本語","box":[[1,1],[30,1],[30,50],[1,50]]}],None
            with mock.patch("adapters.column_ocr_adapter._iter_column_pages",side_effect=fake_inner):
                for configured in ({}, {"column_global_deskew":True,"column_capture_ruby_candidates":True},
                                  {"column_global_deskew":True,"column_preserve_body_pixels":True}):
                    run(input_paths=[str(source)],recognition_engine="hayai_ocr",
                        engine_options=configured,verbose=False,filter_running_headers=False)

    def test_ndlocr_explicit_symlink_keeps_venv_launcher(self):
        import os
        from adapters import ndlocr_lite_adapter as ndl
        with tempfile.TemporaryDirectory() as tmp:
            launcher=Path(tmp)/"venv"/"bin"/"python"
            launcher.parent.mkdir(parents=True)
            try: launcher.symlink_to(sys.executable)
            except OSError:self.skipTest("symlink unavailable")
            with mock.patch.dict(os.environ,{"NOVEL_FORMATTER_NDLOCR_PYTHON":str(launcher)},clear=False), \
                    mock.patch.object(ndl,"_explicit_local_source",return_value=Path(tmp)), \
                    mock.patch.object(ndl,"_runtime_assets_ready",return_value=True):
                chosen,source=ndl.setup_venv(verbose=False)
                self.assertEqual(chosen,launcher)
                self.assertNotEqual(chosen,launcher.resolve())

    def test_hayai_capability_marker_not_import_only(self):
        self.assertIn("Tokenizer",HAYAI_RUNTIME_MARKER)
        self.assertIn("decode",HAYAI_RUNTIME_MARKER)
        self.assertIn("<1", HAYAI_TOKENIZERS_SPEC)


if __name__=="__main__":unittest.main()
