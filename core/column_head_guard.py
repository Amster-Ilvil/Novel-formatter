"""Recover an already exposed vertical opening hook lost by the final tight viewport."""
from __future__ import annotations


def restore_column_head(source, masked, column, *, neighbor_bounds=None, viewport=None):
    """Return a proven upper limit for a tight crop, or None on ambiguity.

    The reveal cap can already contain the opening hook and first stroke,
    even though the component detector started at the following full glyph.
    Do not adopt the cap wholesale: require a body-width hook followed by a
    centered stroke cut by the top edge and continuing ink below it. Rejoin
    only the verified hook's own pixels if its tip escaped the cap sideways.
    """
    w, top = int(column.width), int(column.top)
    if (w < 16 or not column.content_spans or column.full_height_slot
            or top < 1 or source.size != masked.size):
        return None
    # v3 is white-trimmed, so it only needs the side tip. v2 needs the
    # verified top as well. Use one bounded inspection on the original scan.
    left, cut, right = viewport or (column.left, top - round(.2*w), column.right)
    if not top - w < cut < top:
        return None
    x0 = max(0, min(left, column.left - round(.40*w)))
    x1 = min(source.width, max(right, column.right + round(.40*w)))
    y0 = max(0, top - round(1.60*w))
    y1 = min(source.height, column.bottom, top + 2*w)
    if x1 <= x0 or y1 <= top or cut <= y0:
        return None
    if column.left < 0 or column.right > source.width or column.right <= column.left:
        return None
    with masked.crop((column.left, y0, column.right, cut)) as cap:
        if cap.convert("L").getextrema()[0] >= 160:
            return None
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except ImportError:
        return None
    box = x0, y0, x1, y1
    with source.crop(box) as raw, masked.crop(box) as seen:
        gray = np.asarray(raw.convert("L"))
        visible = np.asarray(seen.convert("L")) < 160
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray < 160).astype("uint8"), connectivity=8)
    fence_l, fence_r = neighbor_bounds or (column.hard_left, column.hard_right)
    fence_l, fence_r = max(fence_l, column.hard_left), min(fence_r, column.hard_right)
    center = (column.left + column.right) / 2 - x0
    edge = cut - y0
    # Optional Ruby telemetry must never change the ordinary model input.
    protected = (*column.excluded_boxes, *column.ruby_guard_boxes)
    # The upper edge must actually bisect a centered, already exposed
    # component. A nearby speck, running title or disconnected rule cannot
    # independently authorize any extra height.
    crossed = []
    for k in range(1, count):
        x, y, a, b, n = stats[k].tolist()
        if (y < edge < y+b and abs(x+a/2-center) < .27*w
                and .18*w <= a <= 1.1*w and .10*w <= b <= 1.25*w
                and n >= .013*w*w and np.any(visible[edge:] & (labels[edge:] == k))):
            crossed.append(k)
    if len(crossed) != 1:
        return None
    stem = crossed[0]
    stem_top = int(stats[stem, 1])
    body = visible[edge:, column.left-x0:column.right-x0]
    if body.any(axis=0).sum() < .45*w or body.any(axis=1).sum() < .5*w:
        return None
    for k in range(1, count):
        x, y, a, b, n = stats[k].tolist()
        if not (0 < stem_top-y-b <= .60*w and .60*w <= a <= 1.15*w
                and .17*w <= b <= .62*w and a > 1.50*b and .10*a*b <= n <= .56*a*b
                and abs(x+a/2-center) < .16*w and y >= 1
                and x+x0 > fence_l and x+x0+a < fence_r):
            continue
        region = np.s_[y:y+b, x:x+a]
        hook = labels[region] == k
        if ((hook & visible[region]).sum() < .75*n
                or hook[:max(1, round(.40*b))].sum(axis=1).max() < .74*a
                or hook[:, round(.67*a):].sum(axis=0).max() < .76*b
                or hook[round(.55*b):, :round(.58*a)].any()):
            continue
        if any(l < x+x0+a+1 and r > x+x0-1 and t < cut and bot > y+y0-1
               for l,t,r,bot in protected):
            continue
        # Do not let another visible island ride along the extended viewport.
        added = np.s_[y-1:edge, max(0,left-x0):right-x0]
        if np.any(visible[added] & (labels[added] != k) & (labels[added] != stem)):
            continue
        trace = labels == k
        fringe = cv2.dilate(trace.astype("uint8"), np.ones((3, 3), "uint8")) != 0
        trace |= fringe & (labels == 0) & (gray < 235)
        with Image.fromarray(trace.astype("uint8") * 255) as stencil, source.crop(box) as raw:
            masked.paste(raw, (x0, y0), stencil)
        return y+y0-1
    return None
