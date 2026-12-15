"""Conservative recovery of clipped, fixed-ROI vertical text cells.

Use the *same page* as a glyph exemplar bank, never a language model or a
reference book. This pass returns geometry only. Recognizers still read the
native pixels independently. Ambiguous ink is left for image review.
"""
from __future__ import annotations

from dataclasses import replace
from statistics import median


def _grid_center(c, regular, size):
    """Require agreement from at least two nearby, body-sized vertical tracks."""
    centers = sorted((q.left + q.right) / 2 for q in regular)
    gaps = [r - l for l, r in zip(centers, centers[1:]) if 1.28 * size <= r - l <= 2.3 * size]
    if len(gaps) < 2:
        return None
    pitch = median(gaps)
    x = (c.left + c.right) / 2
    predictions = []
    for a in centers:
        n = round((x - a) / pitch)
        if 1 <= abs(n) <= 3 and abs(x - a - n*pitch) <= .45*size:
            predictions.append(a + n*pitch)
    if len(predictions) < 2 or max(predictions) - min(predictions) > .25 * size:
        return None
    return median(predictions)


def _witnesses(gray, regular, box, cell_x, size, applied_masks):
    """Confirm both glyph shape and x offset in two distinct full body columns."""
    import cv2
    x, y, r, b = box
    pad = max(1, round(.05 * size))
    if min(x, y) < pad or b+pad > gray.shape[0] or r+pad > gray.shape[1]:
        return ()
    template = 255 - gray[y-pad:b+pad, x-pad:r+pad]
    ht, wt = template.shape
    result = []
    for q in regular:
        # Never use a reading mark or an excluded strip as positive evidence.
        lo, hi = max(q.hard_left, q.left-pad), min(q.hard_right, q.right+pad)
        if hi-lo < wt or q.height < ht:
            continue
        view = 255 - gray[q.top:q.bottom, lo:hi]
        scores = cv2.matchTemplate(view, template, cv2.TM_CCORR_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score < .94 or abs(lo + dx + wt/2 - (q.left+q.right)/2 - ((x+r)/2 - cell_x)) > .15*size:
            continue
        left, top = lo + dx + pad, q.top + dy + pad
        right, bottom = left + (r-x), top + (b-y)
        # "excluded_boxes" may include preserved radicals inside the trusted
        # body. Only the masks actually applied to the viewport disqualify a
        # witness, not detector telemetry.
        if any(max(left, u) < min(right, w) and max(top, v) < min(bottom, z)
               for u, v, w, z in applied_masks(q)):
            continue
        result.append((left, top, right, bottom))
        if len(result) == 2:
            return tuple(result)
    return ()


def _ink_rows(gray, c, center, size):
    """Recover up to one body cell plus a separately witnessed terminal mark."""
    import numpy as np
    l, r = round(center - .56*size), round(center + .56*size)
    if not c.hard_left < l <= c.left < c.right <= r < c.hard_right:
        return ()
    ink = gray[c.top:c.bottom, l:r] < 128
    yy = np.flatnonzero(ink.any(axis=1))
    if not len(yy) or yy[-1] - yy[0] > 1.85*size:
        return ()
    groups = np.split(yy, np.flatnonzero(np.diff(yy) > .16*size) + 1)
    if len(groups) > 2:
        return ()
    boxes = []
    for band in groups:
        xx = np.flatnonzero(ink[band].any(axis=0))
        if xx[0] == 0 or xx[-1] == r-l-1:
            return ()
        boxes.append((l+int(xx[0]), c.top+int(band[0]), l+int(xx[-1])+1, c.top+int(band[-1])+1))
    x, y, x1, y1 = boxes[0]
    if not (.64*size <= x1-x <= 1.08*size and .5*size <= y1-y <= 1.1*size
            and x < c.right and x1 > c.left and x1-x >= c.width*1.25
            and abs((x+x1)/2 - center) < .18*size):
        return ()
    if len(boxes) == 2:
        u,v,w,z = boxes[1]
        if not (.11*size <= w-u <= .43*size and .11*size <= z-v <= .45*size
                and .72*size <= v-y <= 1.36*size):
            return ()
    if any(not any(a-2 <= u < w <= d+2 and t-2 <= v < z <= b+2 for a,t,d,b in boxes)
           for u,v,w,z in c.ruby_guard_boxes):
        return ()
    return tuple(boxes)


def recover_short_cells(gray, columns, *, applied_masks):
    """Narrow short slots only; do not increase the ordinary page crop margin."""
    regular = [q for q in columns if q.full_height_slot and q.estimated_chars >= 5]
    if len(regular) < 3:
        return columns
    size = median(q.width for q in regular)
    regular = [q for q in regular if .80*size <= q.width <= 1.20*size]
    if size < 12 or len(regular) < 3:
        return columns
    witnesses = [q for q in columns if q.full_height_slot and q.estimated_chars >= 2
                 and .80*size <= q.width <= 1.20*size and not q.short_recovery]
    result = list(columns)
    for i, c in enumerate(columns):
        if (not c.full_height_slot or not 1 <= c.estimated_chars <= 2 or len(c.content_spans) != 1
                or not .30*size <= c.width <= .65*size or c.excluded_boxes
                or c.supplemental_boxes or len(c.ruby_guard_boxes) > 2 or c.short_recovery):
            continue
        center = _grid_center(c, regular, size)
        if center is None:
            continue
        boxes = _ink_rows(gray, c, center, size)
        if not boxes:
            continue
        evidence = [_witnesses(gray, witnesses, box, center, size, applied_masks) for box in boxes]
        if not all(evidence):
            continue
        l = min(c.left, min(b[0] for b in boxes)-1)
        r = max(c.right, max(b[2] for b in boxes)+1)
        # Check the *actual* transport fringe too. If widening the authoritative
        # body band exposes anything else, do not silently award it to this slot.
        margin = max(4, round(.22*(r-l)))
        left, right = max(c.hard_left, l-margin), min(c.hard_right, r+margin)
        if any(j != i and q.left < right and q.right > left for j,q in enumerate(columns)):
            continue
        outside = gray[c.top:c.bottom, left:right] < 128
        for x,y,u,v in boxes:
            outside[y-c.top:v-c.top, x-left:u-left] = False
        if outside.any():
            continue
        # Keep the prior guard decisions in the audit trail, not in the
        # active Ruby queue: each overridden fragment has two body witnesses.
        result[i] = replace(c, left=l, right=r, estimated_chars=len(boxes),
                            content_spans=((boxes[0][1], boxes[-1][3]),),
                            ruby_guard_boxes=(), ruby_candidate_boxes=(), ruby_candidate_confidence=0.,
                            short_recovery="same_page_glyph",
                            previous_bounds=(c.left, c.top, c.right, c.bottom),
                            previous_guards=c.ruby_guard_boxes,
                            glyph_witnesses=tuple(b for group in evidence for b in group))
    return result
