"""Complete the outside edge of an already-visible glyph, not its neighbours.

The detector and its stored rectangles are immutable. Work on a small strip of
the already-ROI-masked page, and copy *original* pixels to the recognition
canvas only where there is positive evidence of an interrupted stroke.
"""
from __future__ import annotations

from PIL import Image

from adapters.ruby_edge_geometry import compact_ruby_runs


def neighbor_fence(columns, column):
    """Nearest left and right printed bodies, independent of reading order.

    Without a neighbour to independently bound any overrun, keep the original
    hard guard. Never cross another body, or open a whole inter-column lane.
    """
    left = max((int(c.right) for c in columns if c.right <= column.left),
               default=int(column.hard_left))
    right = min((int(c.left) for c in columns if c.left >= column.right),
                default=int(column.hard_right))
    return left, right


def _side_run_boxes(column, w):
    """Include repeated small side boxes straddling the detector's edge.

    Single guards often correspond to genuine accents; only a sequence of
    separate mini-glyph rows can veto an otherwise plausible completion.
    Use the same geometric evidence as the normal side-ruby mask.
    """
    boxes = getattr(column, "ruby_guard_boxes", ()) or ()
    if len(boxes) < 3:
        return ()
    result = []
    for side, boundary in (("left", column.left), ("right", column.right)):
        # A Ruby run is on the *outside*. A sequence of small strokes
        # spread across the body (including adjacent dakuten) is not a run.
        outward = -1 if side == "left" else 1
        nearby = [(x,y,r,b) for x,y,r,b in boxes
                  if 0 < r-x <= .55*w and 0 < b-y <= .60*w
                  and -.15*w <= outward*((x+r)/2-boundary) <= .35*w]
        for _, _, run in compact_ruby_runs(
                nearby, side=side, body_left=column.left, body_right=column.right,
                body_width=w, row_sequence_gap=max(7, round(.35*w))):
            result.extend(run)
    return result


def restore_outer_ink(source: Image.Image, masked: Image.Image, column, *,
                       neighbor_bounds=None):
    """Trace edge-connected body ink before whitening the outer margin.

    A rectangular reveal can clip a wide glyph, or let a Ruby exclusion eat
    the edge of a stroke. Trace only components **already visible** in the
    detector's layer. Fully hidden ink, unrelated dots/rows, neighbouring
    bodies and detached side notes are never pasted. Return exclusive
    restored bounds, or None when uncertain. No inference, resizing or drawing.
    """
    w = int(column.right - column.left)
    if w < 16 or source.size != masked.size:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    fence_l, fence_r = neighbor_bounds or (column.hard_left, column.hard_right)
    # Look beyond the permitted overhang, so a clipped view of an adjoining
    # glyph cannot appear to be a small, complete component.
    halo = max(6, int(round(.5*w)))
    x0, x1 = max(0, column.left-halo), min(source.width, column.right+halo)
    y0, y1 = max(0, column.top), min(source.height, column.bottom)
    if x1 <= x0 or y1 <= y0:
        return None
    box = (x0, y0, x1, y1)
    with source.crop(box) as raw, masked.crop(box) as revealed:
        gray = np.asarray(raw.convert("L"))
        visible = np.asarray(revealed.convert("L"))
    dark = gray <= 130  # include 8-bit luminance rounding at the ink edge
    lost = dark & (visible > 205)
    lf, rt = column.left-x0, column.right-x0
    if not (lost[:, :lf+2].any() or lost[:, rt-2:].any()):
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray < 160).astype("uint8"), connectivity=8)
    total = np.bincount(labels[dark], minlength=count)
    absent = np.bincount(labels[lost], minlength=count)
    candidates = np.flatnonzero((absent > 0) & (absent < total) & (total >= 10))
    if not candidates.size:
        return None
    center = (lf+rt)/2
    keep = np.zeros(count, dtype=bool)
    side_runs = _side_run_boxes(column, w)
    for g in candidates:
        x, y, ww, hh, _ = map(int, stats[g])
        if (x+x0 < fence_l or x+x0+ww > fence_r or
                max(lf-x, x+ww-rt) > .225*w or hh >= 1.7*w or ww >= 1.25*w):
            continue
        cut = np.s_[y:y+hh, x:x+ww]
        own = labels[cut] == g
        missing = own & lost[cut]
        mx = np.nonzero(missing)[1] + x
        if not (mx.max() <= lf+1 or mx.min() >= rt-2):
            continue
        retained = 1 - float(absent[g])/total[g]
        anchor = np.nonzero(own & dark[cut] & ~missing)[1] + x
        distance = np.abs(anchor-center).min()
        # A normal stroke must either reach into the body band or be too
        # large to be a single side glyph. Detached dakuten/handakuten are
        # smaller: require their visible part to lie inside the printed lane.
        extent = max(ww, hh)
        body = retained >= .56 and (distance <= .29*w or extent >= .45*w)
        accent = extent <= .28*w and retained >= .22 and distance <= .48*w
        if not (body or accent):
            continue
        if side_runs and extent <= .60*w and distance > .20*w:
            # A dispersed pair of dots is not sufficient evidence. A compact
            # vertical run AND substantial box overlap are both required.
            left, top = x+x0, y+y0
            if any(max(0, min(left+ww,r)-max(left,l)) *
                   max(0, min(top+hh,b)-max(top,t)) >= .6*ww*hh
                   for l,t,r,b in side_runs):
                continue
        keep[g] = True
    if not keep.any():
        return None
    trace = keep[labels]
    # Include the source anti-alias fringe only, never a second ink island.
    fringe = cv2.dilate(trace.astype("uint8"), np.ones((3,3),"uint8")) != 0
    trace |= fringe & (labels == 0) & (gray < 235)
    trace[:, :max(0,fence_l-x0)] = False
    trace[:, max(0,fence_r-x0):] = False
    with Image.fromarray(trace.astype("uint8") * 255) as stencil, source.crop(box) as raw:
        extent = stencil.getbbox()
        if extent is None:
            return None
        masked.paste(raw, (x0, y0), stencil)
        return (extent[0]+x0, extent[1]+y0, extent[2]+x0, extent[3]+y0)
