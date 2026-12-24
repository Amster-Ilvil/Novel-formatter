"""Conservative, opt-in deskew of vertical textbook/novel OCR working copies.

Never changes source files.  Matrices map corrected pixel coordinates back to
the original page.  A fixed body rectangle is an inviolable constraint.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from PIL import Image
from adapters.geometry_transform import AffineMatrix

DESKEW_VERSION = "global-deskew-v1"
MIN_ANGLE = .65
MIN_GAIN = 1.12
MAX_ANGLE = 15


@dataclass(frozen=True)
class Deskew:
    angle: float
    gain: float
    reason: str
    source_size: tuple[int, int]
    corrected_size: tuple[int, int]
    inverse: AffineMatrix = AffineMatrix()

    @property
    def applied(self) -> bool:
        return bool(self.angle)


def estimate(image: Image.Image) -> tuple[float, float, str]:
    """Score vertically aligned ink and require independent band agreement.

    Works on a bounded-size image; photographs, large illustrations, rules,
    sparse pages and inconclusive or horizontal layout remain unchanged.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return 0., 1., "dependencies_unavailable"
    v = np.asarray(image.convert("L"))
    scale = min(1., 700 / max(v.shape))
    small = cv2.resize(v, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = (small < 200).astype(np.float32)
    h, w = ink.shape
    density = float(ink.mean())
    if w > h * 1.05:
        return 0., 1., "landscape_or_rotated_90"
    if h < 100 or w < 80 or not .008 <= density <= .24:
        return 0., 1., "sparse_or_dense"
    # A large single ink component is usually a frame, picture or graphic rule.
    _, _, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8))
    if len(stats) < 28 or max(stats[1:, 4], default=0) > max(100., float(ink.sum()) * .09):
        return 0., 1., "nontext_component"
    def scores(angle):
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1)
        z = cv2.warpAffine(ink, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        def projection(t):
            q = t.sum(axis=0)
            return float(np.mean(q * q) / (np.mean(q) ** 2 + 1.e-9))
        bands = [z[h * i // 3:h * (i + 1) // 3] for i in range(3)]
        return projection(z), [projection(b) if b.sum() >= 20 else 0. for b in bands]
    base, base_bands = scores(0)
    coarse = [(scores(a), float(a)) for a in range(-MAX_ANGLE, MAX_ANGLE+1)]
    best, angle = max(coarse, key=lambda p:p[0][0])
    for a in np.arange(angle-.8, angle+.81, .2):
        if abs(a) > MAX_ANGLE:
            continue
        candidate = scores(float(a))
        if candidate[0] > best[0]:
            best, angle = candidate, float(a)
    gain = best[0] / max(base, 1e-9)
    if abs(angle) < MIN_ANGLE or gain < MIN_GAIN:
        return 0., gain, "insufficient_gain"
    # At least two populated bands must independently prefer the same tilt.
    agrees = 0
    for i in range(3):
        if not base_bands[i]:
            continue
        band_peak = max(coarse, key=lambda p:p[0][1][i])
        if abs(angle-band_peak[1]) <= 2 and best[1][i] >= base_bands[i] * 1.05:
            agrees += 1
    if agrees < 2:
        return 0., gain, "inconsistent_bands"
    # At corrected orientation require a repeated column texture, not just
    # one edge. Peaks are measured on ink projection, not character content.
    mat = cv2.getRotationMatrix2D((w/2,h/2),angle,1)
    aligned = cv2.warpAffine(ink,mat,(w,h),flags=cv2.INTER_LINEAR,borderValue=0)
    q = aligned.sum(axis=0)
    horizontal = aligned.sum(axis=1)
    horizontal_score = float(np.mean(horizontal * horizontal)/(np.mean(horizontal)**2 + 1.e-9))
    if best[0] < horizontal_score * 1.04:
        return 0., gain, "horizontal_or_mixed"
    peaks = (q > max(float(q.mean())*1.15, 3.)).astype(np.int8)
    runs = np.flatnonzero(np.diff(np.pad(peaks,(1,1))) != 0).reshape(-1,2)
    broad = [r for r in runs if 2 <= r[1]-r[0] <= w*.2]
    if len(broad) < 3 or best[0] < 1.24:
        return 0., gain, "insufficient_column_texture"
    return round(angle, 3), gain, "accepted"


def corrected_page(image: Image.Image, fixed_region_rect: Sequence[float] | None = None):
    """Return (image, transform). If rejected the exact input object is returned.

    With fixed ROI, preserve canvas dimensions and reject rather than clip ink.
    Otherwise expand, maintaining the exact inverse pixel-edge transform.
    """
    w,h=image.size
    def rejected(reason, gain=1.):
        return image, Deskew(0.,gain,reason,(w,h),(w,h))
    body = (0,0,w,h)
    source = image
    if fixed_region_rect:
        from adapters.column_ocr_adapter import _normalized_body_bounds, _mask_to_fixed_region
        bounds = _normalized_body_bounds(image, fixed_region_rect)
        if not bounds:
            return rejected("invalid_region")
        body = bounds
        source = _mask_to_fixed_region(image, fixed_region_rect)
    try:
        angle,gain,reason=estimate(source)
        if not angle:
            return rejected(reason,gain)
        rgb=source.convert("RGB")
        try:
            inverse_rot = AffineMatrix.rotation(angle)
            # PIL positive angle rotates counterclockwise in image coordinates.
            # Its declared inverse has +angle around source/target centers.
            # For the fixed body rectangle, reject any loss of dark pixels by
            # comparing the corrected ink extent to the rectangle boundary.
            rot=rgb.rotate(angle,Image.Resampling.BICUBIC,expand=not bool(fixed_region_rect),fillcolor=(255,255,255))
            nw,nh=rot.size
            inverse=AffineMatrix.translation(w/2,h/2).compose(inverse_rot).compose(AffineMatrix.translation(-nw/2,-nh/2))
            if fixed_region_rect:
                gray=rgb.convert("L")
                try:
                    dark=gray.point(lambda p:255 if p<200 else 0)
                    bbox=dark.getbbox();dark.close()
                finally: gray.close()
                if not bbox:
                    rot.close();return rejected("no_ink",gain)
                x0,y0,x1,y1=inverse.inverse().map_bbox(bbox)
                l,t,r,b=body
                # The conservative rectangle contains every ink pixel and the
                # interpolation halo.  Never risk re-clipping through ROI.
                if x0<l+2 or y0<t+2 or x1>r-2 or y1>b-2:
                    rot.close();return rejected("region_clip_risk",gain)
            return rot,Deskew(angle,gain,reason,(w,h),(nw,nh),inverse)
        finally: rgb.close()
    finally:
        if source is not image:source.close()


def map_box(box, tx: Deskew):
    if len(box)!=4:
        return list(box)
    x0,y0,x1,y1=tx.inverse.map_bbox(box)
    w,h=tx.source_size
    return [max(0,min(w,math.floor(x0))),max(0,min(h,math.floor(y0))),
            max(0,min(w,math.ceil(x1))),max(0,min(h,math.ceil(y1)))]


def map_column(column, tx: Deskew):
    """Preview-only original-coordinate geometry; never reslice OCR from it."""
    from dataclasses import replace
    bounds=map_box((column.left,column.top,column.right,column.bottom),tx)
    hard=map_box((column.hard_left,column.top,column.hard_right,column.bottom),tx)
    spans=tuple((map_box((column.left,a,column.right,b),tx)[1],map_box((column.left,a,column.right,b),tx)[3]) for a,b in column.content_spans)
    extras={k:tuple(tuple(map_box(v,tx)) for v in getattr(column,k)) for k in (
        "supplemental_boxes","excluded_boxes","ruby_candidate_boxes","ruby_guard_boxes","previous_guards","glyph_witnesses")}
    prev=tuple(map_box(column.previous_bounds,tx)) if column.previous_bounds else ()
    return replace(column,left=bounds[0],top=bounds[1],right=bounds[2],bottom=bounds[3],
                   hard_left=hard[0],hard_right=hard[2],content_spans=spans,previous_bounds=prev,**extras)


def map_item(item, tx: Deskew):
    """All ordinary page-space boxes go back to source space, audit retained."""
    item=dict(item)
    corrected_polygon = [list(point) for point in item.get("box", [])]
    if item.get("box"):
        polygon=tx.inverse.map_points(item["box"])
        w,h=tx.source_size
        item["box"]=[[max(0.,min(w,x)),max(0.,min(h,y))] for x,y in polygon]
    coords=("column_left","column_top","column_right","column_bottom")
    if all(k in item for k in coords):
        original=[item[k] for k in coords]
        if "column_hard_left" in item and "column_hard_right" in item:
            hard=map_box((item["column_hard_left"],original[1],item["column_hard_right"],original[3]),tx)
            item["column_hard_left"],item["column_hard_right"]=hard[0],hard[2]
        if "black_ink_content_spans" in item:
            ranges=[map_box((original[0],a,original[2],b),tx) for a,b in item["black_ink_content_spans"]]
            item["black_ink_content_spans"]=[[r[1],r[3]] for r in ranges]
        item.update(zip(coords,map_box(original,tx)))
    for k in ("ruby_candidate_boxes","column_supplemental_boxes","column_excluded_boxes","column_ruby_guard_boxes"):
        if k in item:item[k]=[map_box(box,tx) for box in item[k]]
    if item.get("column_short_recovery"):
        rec=dict(item["column_short_recovery"])
        if rec.get("previous_bounds"):rec["previous_bounds"]=map_box(rec["previous_bounds"],tx)
        for k in ("previous_guards","glyph_witnesses"):
            if k in rec:rec[k]=[map_box(box,tx) for box in rec[k]]
        item["column_short_recovery"]=rec
    item["column_deskew"]={"version":DESKEW_VERSION,"angle":tx.angle,"gain":tx.gain,
                           "source_size":list(tx.source_size),"corrected_size":list(tx.corrected_size),
                           "corrected_to_source":tx.inverse.to_list(),
                           "corrected_polygon":corrected_polygon,
                           "source_polygon":item.get("box", [])}
    return item
