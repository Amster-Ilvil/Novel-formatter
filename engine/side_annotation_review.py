"""Witness detached side readings without filtering, rebinding or re-running OCR.

A full-height OCR slot is not the ink extent. Require a repeated run of small
guard boxes shared with one longer column, *and* inspect the original pixels.
Only the candidate observation receives a pending review note.
"""
from __future__ import annotations

from collections import Counter
from statistics import median
import re

import numpy as np
from PIL import Image


def _ranges(values, rect, *, guards=False):
    """Ignore malformed/stale metadata rather than inventing coordinates."""
    if not isinstance(values, (tuple, list)):
        return []
    l, t, r, b = rect
    result = []
    for v in values:
        if (not isinstance(v, (tuple, list)) or len(v) != (4 if guards else 2)
                or any(type(i) is not int for i in v)):
            return []
        if guards:
            if not (l <= v[0] < v[2] <= r and t <= v[1] < v[3] <= b):
                return []
        elif not t <= v[0] < v[1] <= b:
            return []
        result.append(tuple(v))
    return result


def _pixel_witness(im, box, base, guards):
    x, top, right, bottom = box
    left, _, edge, _ = base
    # Small bounded strips, not another full-page mask. Check the *whole*
    # thin column so a second piece of body ink cannot hide outside the run.
    strip = np.asarray(im.crop((left, top, right, bottom)).convert("L")) < 155
    side = strip[:, x-left:]
    total = int(side.sum())
    if not total:
        return None
    seen = np.zeros_like(side)
    for l, t, r, b in guards:
        y = slice(t-top, b-top)
        k = slice(max(0, l-x), min(right, r)-x)
        glyph = side[y, k]
        body = strip[y, :edge-left]
        if not (.06 <= glyph.mean() <= .74 and glyph.any(axis=0).mean() >= .45
                and glyph.any(axis=1).mean() >= .50 and body.mean() >= .06
                and body.any(axis=0).mean() >= .50 and body.any(axis=1).mean() >= .45):
            return None
        seen[y, k] = True
    covered = int((seen & side).sum())
    if covered < .95 * total:
        return None
    return {"covered_ink": covered, "column_ink": total}


def annotate_side_readings(path, size, source_sha256, observations, metadata):
    """Annotate fresh export observations in one model slot, never the source.

    Require explicit same-page, same-engine column geometry. This also works
    with Ruby inference disabled: the matched guards are detector geometry,
    not readings supplied by another OCR model or an electronic reference.
    """
    if len(observations) < 3 or not source_sha256:
        return
    w, h = size
    ids = Counter(o.get("column_id") for o in observations)
    columns = []
    for o, md in zip(observations, metadata, strict=True):
        cid, box = o.get("column_id"), o.get("box_xyxy")
        if (not cid or ids[cid] != 1 or not box or not md
                or o.get("recognition_status") != "recognized" or o.get("seeded_reuse")
                or o.get("consumed") or o.get("modified_by")
                or o.get("raw_text") != o.get("document_text")
                or o.get("block_type") not in {"paragraph", "dialogue"}
                or o.get("text_direction") != "vertical"
                or not md.get("column_full_height_slot")
                or md.get("column_supplemental_boxes") or md.get("column_short_recovery")):
            continue
        spans = _ranges(md.get("black_ink_content_spans"), box)
        if not spans or box[3]-box[1] < 4*(box[2]-box[0]):
            continue
        guards = _ranges(md.get("column_ruby_guard_boxes"), (0, 0, w, h), guards=True)
        columns.append((o, box, spans, set(guards)))
    if len(columns) < 3:
        return
    width = median(b[2]-b[0] for _, b, _, _ in columns)
    if width < 12:
        return
    for o, box, spans, guards in columns:
        reading = o["raw_text"].strip()
        x, top, right, bottom = box
        if (len(spans) != 1 or len(guards) < 3
                or not .18*width <= right-x <= .56*width
                or not re.fullmatch(r"[ぁ-ゖァ-ヺー]{3,12}", reading)):
            continue
        a, b = spans[0]
        neighbors = []
        for base, rect, runs, base_guards in columns:
            scale = rect[2]-rect[0]
            if (.75*width <= scale <= 1.35*width and 0 <= x-rect[2] <= .35*scale
                    and any(u <= a and v >= b for u, v in runs)):
                neighbors.append((base, rect, base_guards, scale))
        if len(neighbors) != 1:
            continue
        base, rect, base_guards, scale = neighbors[0]
        if (len(base["raw_text"].strip()) < 2*len(reading)
                or not re.search(r"[一-龯]", base["raw_text"])):
            continue
        small = sorted(((l,t,r,d) for l,t,r,d in guards & base_guards
                        if rect[2] <= l and .18*scale <= r-l <= .65*scale
                        and .22*scale <= d-t <= .72*scale
                        and min(r,right)-max(l,x) >= .40*(right-x)
                        and top <= t < d <= bottom
                        and a-.12*scale <= t and d <= b+.12*scale), key=lambda g:g[1])
        if (len(small) != len(reading) or abs(small[0][1]-a) > .12*scale
                or abs(small[-1][3]-b) > .12*scale
                or any(not -.05*scale <= v[1]-u[3] <= .21*scale
                       for u,v in zip(small, small[1:]))):
            continue
        with Image.open(path) as im:
            if im.size != (w,h):
                continue
            witness = _pixel_witness(im, box, rect, small)
        if witness:
            o["native_geometry_evidence"]["side_annotation_review"] = {
                "reason": "shared_guard_and_original_ink_v1",
                "status": "pending_visual_review", "approved": False,
                "requires_visual_review": True, "source_sha256": source_sha256,
                "base_column_id": base["column_id"], "base_index": base["index"],
                "base_box_xyxy": list(rect), "ink_span": [a,b],
                "guard_boxes": [list(v) for v in small],
                "context_box_xyxy": [rect[0], max(top, a-scale), max(right, max(g[2] for g in small)),
                                     min(bottom, b+scale)],
                **witness,
            }
