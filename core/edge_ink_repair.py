"""Recover *measured* edge ink only; no OCR, character library or generated pixels.

The ordinary reveal mask protects side notes. A Japanese full stop can cross
that mask on a narrow vertical line, or its outer arc can be a false Ruby
guard. Only reconsider one isolated, partly visible hollow component at the
bottom of the last detected span. Never open neighbouring rows/columns.
"""
from __future__ import annotations

from PIL import Image


def _hollow(blob, cv2):
    contours, hierarchy = cv2.findContours(blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) != 2:
        return False
    h, w = blob.shape
    holes = [c for c, edge in zip(contours, hierarchy[0]) if edge[3] >= 0]
    return (len(holes) == 1 and not blob[h // 2, w // 2]
            and .09*w*h <= cv2.contourArea(holes[0]) <= .69*w*h
            and cv2.pointPolygonTest(holes[0], ((w-1)*.5, (h-1)*.5), False) >= 0)


def restore_terminal_ink(source: Image.Image, masked: Image.Image, column):
    """Update only the temporary transport canvas; return exclusive bounds or None.

    A small shape must be inside the hard slot, be visibly clipped on the
    current canvas, have an empty centre, and occupy its own printed cell
    below full-size body ink. Return unchanged on ambiguity.
    """
    spans = column.content_spans
    w = column.width
    if not spans or w < 12 or column.supplemental_boxes or source.size != masked.size:
        return None
    end = max(y1 for y0, y1 in spans)
    if not (column.top < end <= column.bottom):
        return None
    x0 = max(0, column.hard_left, column.left - 1)
    x1 = min(source.width, column.hard_right, column.right + round(w*.65))
    y0 = max(0, column.top, end - 3*w)
    y1 = min(source.height, column.bottom, end + max(3, round(.2*w)))
    if x1 <= column.right or y1 <= y0:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:  # Projection-only installations remain supported.
        return None
    box = (x0, y0, x1, y1)
    with source.crop(box) as raw, masked.crop(box) as seen:
        gray = np.asarray(raw.convert("L"))
        visible = np.asarray(seen.convert("L")) < 160
    ink = gray < 160
    # Constant-time-sized tail ROI. No page-wide CCA or rerun of a model.
    if not (ink & ~visible)[max(end-y0-w,0):, max(column.right-x0-1,0):].any():
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"), connectivity=8)
    found = []
    for i, stat in enumerate(stats[1:], 1):
        x, y, a, b, n = map(int, stat)
        if not (max(5, .17*w) <= min(a,b) <= max(a,b) <= .54*w
                and .77 <= a/b <= 1.30 and .18*a*b <= n <= .63*a*b):
            continue
        if not (x0+x+a > column.right and x0+x <= column.right+.18*w
                and abs(y0+y+b-end) <= max(2,.12*w)
                and x >= 1 and y >= 1 and x+a < x1-x0 and y+b < y1-y0):
            continue
        region = labels[y:y+b, x:x+a] == i
        retained = int((region & visible[y:y+b, x:x+a]).sum())
        if not (.25*n <= retained < n and _hollow(region.astype("uint8"), cv2)):
            continue
        # Reject kana handakuten/side notes sharing the terminal cell, loose
        # dust below text, or a circle at the edge of an unbroken stroke.
        if ink[y-1:y+b+1, :x-1].any() or ink[y+b:, :x+a].any():
            continue
        prev = visible[:y, :x]
        rows = np.flatnonzero(prev.any(axis=1))
        if not len(rows) or not (.08*w <= y-int(rows[-1]) <= 1.2*w):
            continue
        body = prev[max(0,y-3*w):]
        if int(body.any(axis=0).sum()) < .34*w or int(body.any(axis=1).sum()) < .40*w:
            continue
        if int(ink[y-1:y+b+1, x-1:x+a+1].sum()) != n:
            continue
        rect = (x0+x-1, y0+y-1, x0+x+a+1, y0+y+b+1)
        # Explicit exclusions win even when the silhouette is plausible.
        if any(l < rect[2] and t < rect[3] and r > rect[0] and bot > rect[1]
               for l, t, r, bot in column.excluded_boxes):
            continue
        found.append(rect)
    if len(found) != 1:
        return None
    with source.crop(found[0]) as patch:
        masked.paste(patch, found[0][:2])
    return found[0]
