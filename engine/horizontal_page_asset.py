"""Conservative geometry-only detection of terminal horizontal page assets.
Only used by the explicitly requested page auto-tag action. No OCR or removal.
"""
from pathlib import Path
from PIL import Image


def is_horizontal_text_page(path: str | Path) -> bool:
    try:
        import numpy as np
        with Image.open(path) as image:
            if image.width < 300 or image.height < 400:
                return False
            mask = np.asarray(image.convert('L').resize((300, 400))) < 150
        def bands(values):
            edges = np.flatnonzero(np.diff(np.r_[False, values, False]))
            return list(zip(edges[::2], edges[1::2]))
        rows = bands(mask.sum(axis=1) > 6)
        cols = bands(mask.sum(axis=0) > 6)
        if not (0.001 < mask.mean() < 0.15 and len(cols) >= 12 and len(rows) < .75 * len(cols)):
            return False
        long_lines = 0
        for start, end in rows:
            if end - start < 4 or end - start > 18:
                continue
            occupied = np.flatnonzero(mask[start:end].any(axis=0))
            if len(occupied) and occupied[-1] - occupied[0] + 1 >= 100:
                long_lines += 1
        return long_lines >= 3
    except (OSError, ValueError, ImportError):
        return False
