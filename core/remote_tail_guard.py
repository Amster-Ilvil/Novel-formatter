"""Restrict a fixed-ROI model viewport, not a detected column or source bitmap.

A scan fleck can become the second span of a short punctuation column. If it
is much smaller/fainter than the actual marks on this very strip, with no
supporting ink, it need not determine the height of a sequence model input.
Uncertain or independently marked content is kept, including the final cell.
"""
from __future__ import annotations

from PIL import Image


def isolated_tail_evidence(image: Image.Image, column) -> dict | None:
    """Return measured evidence for excluding a lone, distant scan fleck.

    Only one short, well supported span + one tiny remote span qualify. Check
    the *whole hard slot* at two contrast levels, not just the narrower body
    envelope; detached edge strokes must veto the trim as well.
    """
    w = int(column.width)
    if (w < 32 or not column.full_height_slot or len(column.content_spans) != 2
            or column.supplemental_boxes or column.excluded_boxes
            or column.ruby_guard_boxes or column.ruby_candidate_boxes
            or column.short_recovery or column.glyph_witnesses):
        return None
    (start, end), (a, b) = column.content_spans
    left, right = int(column.hard_left), int(column.hard_right)
    top, bottom = int(column.top), int(column.bottom)
    if not (0 <= left <= column.left < column.right <= right <= image.width
            and right - left <= 3*w and 0 <= top <= start < end < a < b <= bottom <= image.height
            and 2*w <= end-start <= 8*w and a-end >= max(8*w, 2*(end-start))
            and b-a <= .11*w and bottom-b >= 2*w):
        return None
    import cv2
    import numpy as np

    with image.crop((left, top, right, bottom)) as src, src.convert("L") as gray:
        pixels = np.asarray(gray)
    paper = int(np.percentile(pixels, 80))
    if paper < 205:
        return None
    # Keep enough context even for a hanging quote. Search the remainder for
    # a single weak island; any further dark mark or meaningful halo vetoes it.
    pad = max(8, round(.65*w))
    body = pixels[start-top:end-top, column.left-left:column.right-left]
    strong = body < paper-95
    if int(strong.sum()) < .15*w*w:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(strong.astype("uint8"), connectivity=8)
    # Establish a local reference for *small printed marks*, not large kanji.
    # Without this evidence we cannot distinguish a speck from punctuation.
    marks = [(int(x), int(y), int(n)) for x, y, dx, dy, n in stats[1:]
             if .11*w <= min(dx,dy) <= max(dx,dy) <= .24*w and n >= .009*w*w]
    if len(marks) < 3 or not any(max(dx,dy) >= .5*w for _,_,dx,dy,_ in stats[1:]):
        return None
    outside = (pixels < paper-45).astype("uint8")
    outside[max(0,start-top-pad):end-top+pad] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    candidates = [i for i, row in enumerate(stats[1:], 1) if row[4] > 1]
    if len(candidates) != 1:
        return None
    idx = candidates[0]
    x, y, dx, dy, area = map(int, stats[idx])
    if not (left+x > column.left and left+x+dx < column.right
            and abs(top+y-a) <= .06*w and abs(top+y+dy-b) <= .06*w
            and max(dx,dy) <= .10*w and area <= .006*w*w
            and int(outside.sum())-area <= 3):
        return None
    patch = pixels[y:y+dy,x:x+dx]
    dark = patch < paper-95
    size = int(dark.sum())
    if not (0 < size <= .003*w*w and 3*size <= min(n for _,_,n in marks)
            and int(patch.min()) >= int(body.min())+32):
        return None
    if np.any((pixels < paper-95) & (outside > 0) & (labels != idx)):
        return None
    # A hollow ring, even if weak and isolated, might be a Japanese period.
    contours, _ = cv2.findContours((labels[y:y+dy,x:x+dx] == idx).astype("uint8"),
                                   cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return None
    return {"method": "isolated-scan-tail-v1", "source_spans": [[start,end], [a,b]],
            "viewport_span": [start,end], "gap_px": a-end, "body_width_px": w,
            "component_box": [left+x,top+y,left+x+dx,top+y+dy],
            "component_ink": size, "halo_ink": area, "marks": len(marks),
            "smallest_mark_ink": min(n for _,_,n in marks), "paper": paper}


def supplemental_tail_evidence(image: Image.Image, column) -> dict | None:
    """A narrowly scoped *review* strip, never new detector geometry.

    A downscaled detector can turn a few faint pixels at the outer edge
    into a much larger supplemental box. Inspect the original hard slot at
    native resolution. Never infer that a detached box alone means dirt.
    """
    w = int(column.width)
    if (w < 40 or not column.full_height_slot or len(column.content_spans) != 2
            or len(column.supplemental_boxes) != 1 or column.excluded_boxes
            or column.ruby_candidate_boxes or column.short_recovery
            or column.glyph_witnesses or column.previous_bounds or column.previous_guards):
        return None
    (start, end), (a, b) = column.content_spans
    x0, y0, x1, y1 = column.supplemental_boxes[0]
    left, right = column.hard_left, column.hard_right
    top, bottom = column.top, column.bottom
    if not (0 <= left <= column.left < column.right <= right <= image.width
            and right-left <= 3*w and 0 <= top <= start < end < a < b <= bottom <= image.height
            and 2*w <= end-start <= 7*w and a-end >= max(7*w, 1.5*(end-start))
            and bottom-b >= 2*w and (y0, y1) == (a, b) and b-a <= .18*w
            and column.right-.10*w <= x0 < x1 < right and x1 > column.right
            and x1-x0 <= .15*w):
        return None

    # Only a run independently marked on the *opposite* neighbouring
    # column is eligible. Isolated labels or guards reaching the body veto.
    guards = column.ruby_guard_boxes
    if guards and (sum(r > left for _,_,r,_ in guards) < 3 or not all(
            0 <= l < r <= column.left-.15*w and l <= left and r-l <= .75*w
            and end+w <= t < u <= a-.3*w and u-t <= .75*w for l,t,r,u in guards)):
        return None

    import cv2
    import numpy as np
    with image.crop((left, top, right, bottom)) as src, src.convert("L") as gray:
        pixels = np.asarray(gray)
    paper = int(np.percentile(pixels, 80))
    if paper < 220:
        return None
    body = pixels[start-top:end-top, column.left-left:column.right-left]
    strong = body < paper-95
    if int(strong.sum()) < .25*w*w:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(strong.astype("uint8"), connectivity=8)
    marks = [(int(n), int(body[y:y+dy, x:x+dx].min())) for x,y,dx,dy,n in stats[1:]
             if .11*w <= min(dx,dy) <= max(dx,dy) <= .24*w and n >= .009*w*w]
    if (len(marks) < 3 or max(d for _,d in marks) > paper-160
            or not any(max(dx,dy) >= .5*w for _,_,dx,dy,_ in stats[1:])):
        return None

    pad = max(8, round(.65*w))
    outside = (pixels < paper-45).astype("uint8")
    outside[max(0,start-top-pad):end-top+pad] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    # Ignore a component only when it touches the far left boundary AND
    # every pixel is in an existing neighbour guard (+1 px quantisation).
    # A box is never used to erase a free-standing stroke inside the slot.
    guarded = np.zeros_like(outside)
    for l,t,r,u in guards:
        if r > left:
            guarded[t-top-1:u-top+1, :r-left+1] = 1
    candidates = []
    for i, (x,y,dx,dy,n) in enumerate(stats[1:], 1):
        if (guards and x == 0 and dx <= column.left-left-.15*w
                and np.all(guarded[y:y+dy, :dx][labels[y:y+dy, :dx] == i])):
            continue
        candidates.append(i)
    if len(candidates) != 1:
        return None
    idx = candidates[0]
    x, y, dx, dy, area = map(int, stats[idx])
    if not (x0-1 <= left+x and left+x+dx <= x1+1 and a-1 <= top+y and top+y+dy <= b+1
            and left+x+dx > column.right and min(dx,dy) >= 2 and max(dx,dy) <= .07*w
            and 3 <= area <= .003*w*w and 8*area <= min(n for n,_ in marks)):
        return None
    patch = pixels[y:y+dy, x:x+dx]
    if paper-int(patch.min()) > .6*(paper-max(d for _,d in marks)):
        return None
    # A pale ring or an extended terminal stroke is still real evidence.
    # Check a full cell around the fleck at a much lower contrast as well.
    halo = (pixels[y-w:y+dy+w, max(0,x-w):x+dx+w] < paper-25).astype("uint8")
    _, lab, st, _ = cv2.connectedComponentsWithStats(halo, connectivity=8)
    labels_at_mark = lab[w:w+dy, min(w,x):min(w,x)+dx][labels[y:y+dy,x:x+dx] == idx]
    halo_id = int(labels_at_mark[0])
    _, _, sw, sh, halo_area = map(int, st[halo_id])
    if (max(sw,sh) > .09*w or halo_area > .004*w*w
            or any(n > 1 for i,(_,_,_,_,n) in enumerate(st[1:],1) if i != halo_id)):
        return None
    contours, _ = cv2.findContours((lab == halo_id).astype("uint8"), cv2.RETR_CCOMP,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return None
    return {"method": "48px-review-supplemental-tail-v1", "source_spans": [[start,end], [a,b]],
            "source_supplemental_box": [x0,y0,x1,y1], "viewport_span": [start,end],
            "gap_px": a-end, "body_width_px": w, "guarded_components": len(stats)-2,
            "component_box": [left+x,top+y,left+x+dx,top+y+dy],
            "component_ink": area, "halo_ink": halo_area, "marks": len(marks),
            "smallest_mark_ink": min(n for n,_ in marks), "paper": paper}
