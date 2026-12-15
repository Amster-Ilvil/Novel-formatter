"""Manual chapter marks: original image evidence, never OCR votes or accepted text."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from engine.page_ocr_policy import should_skip_page_ocr
from engine.full_review_tools.review_roundtrip import stable_sha

REASON = "manual_chapter_heading"
SCHEMA = "nf_manual_headings_v1"
INSTRUCTIONS = (
    "\n【手工章标题框】unassigned 中 reason=manual_chapter_heading 的项是强制目视任务，"
    "不是 OCR 投票。必须核对 manual_heading.crop 和原页，即使所有模型一致或没有文字。"
    "matching_row_ids、after_row_id 是阅读顺序提示，不是自动裁决。"
    "已有标题行：在对应行明确 keep/replace、role=chapter_heading 并说明视觉理由；"
    "同时将该手工项标为 duplicate_existing。"
    "漏识：在 insertions 明确给出唯一 insertion_id、after_row_id（页首用 null）、"
    "原框 box_xyxy、text、role=chapter_heading 和 reason；"
    "并在该手工项填 status=recovered、相同 insertion_id 和 reason。"
    "不确定请标 uncertain 并说明，不得根据编号推断。使用当前包规定的 ID。"
    "整页无正文锚点时仍可补录，自动写回边界不安全时留待结构复核。\n"
)


def checked_marks(marks):
    """Validate and detach the only serializable fields. No paths, guessed text or approval."""
    if not isinstance(marks, (list, tuple)) or len(marks) > 10000:
        raise ValueError("章标题标记格式或数量异常")
    out, ids, boxes = [], set(), set()
    for mark in marks:
        if not isinstance(mark, dict):
            raise ValueError("章标题标记必须是对象")
        mid, digest = mark.get("id"), mark.get("source_sha256")
        number, size, box = mark.get("page_number"), mark.get("size"), mark.get("box_xyxy")
        if not (isinstance(mid, str) and re.fullmatch("[a-f0-9]{32}", mid) and
                isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest) and
                type(number) is int and number > 0 and
                isinstance(size, (list, tuple)) and len(size) == 2 and
                isinstance(box, (list, tuple)) and len(box) == 4 and
                all(type(v) is int for v in [*size, *box]) and
                0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
            raise ValueError("章标题标记缺少有效的原图身份、尺寸或像素坐标")
        key = number, digest, tuple(box)
        if mid in ids or key in boxes:
            raise ValueError("章标题框或标记 ID 重复")
        ids.add(mid)
        boxes.add(key)
        out.append(dict(id=mid, page_number=number, source_sha256=digest,
                        size=list(size), box_xyxy=list(box)))
    return out


def _sidecar(project):
    root = Path(project).resolve(strict=True)
    directory = root / "artifacts"
    if directory.is_symlink():
        raise ValueError("拒绝跨目录读取章标题标记")
    path = directory / "manual_chapter_headings.json"
    if path.is_symlink():
        raise ValueError("拒绝从链接读取章标题标记")
    return path


def read_project_options(project, fallback=(), enabled=False):
    if project is not None:
        path = _sidecar(project)
        if path.exists():
            if path.stat().st_size > 4 * 1024**2:
                raise ValueError("章标题标记文件过大")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
                raise ValueError("无法读取本地章标题标记")
            # Opt-in only; older sessions/sidecars contain no activation key.
            return checked_marks(payload.get("marks")), payload.get("editing_enabled") is True
    return checked_marks(fallback), enabled is True


def read_project_marks(project, fallback=()):
    return read_project_options(project, fallback)[0]


def save_project_marks(project, marks, *, enabled=None):
    marks = checked_marks(marks)
    if project is not None:
        path = _sidecar(project)
        if enabled is None:
            enabled = read_project_options(project)[1]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False,
                                             dir=path.parent, suffix=".tmp") as f:
                tmp = Path(f.name)
                json.dump({"schema": SCHEMA, "marks": marks, "editing_enabled": enabled is True}, f, separators=(",", ":"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
    return marks


def locate(mark, by_number, by_hash):
    """Page numbers are hints. A unique exact image identity survives reordering."""
    original = by_number.get(mark["page_number"])
    if original and original["source_sha256"] == mark["source_sha256"] and original["size"] == mark["size"]:
        return original
    matches = [p for p in by_hash.get(mark["source_sha256"], []) if p["size"] == mark["size"]]
    return matches[0] if len(matches) == 1 else None


def _positions(rows, box):
    # A complete column can be 1,600px high while the selected heading is only
    # 30px high. IoU would incorrectly suggest inserting a duplicate heading.
    x, y, r, b = box
    linked, previous, monotone = [], [], True
    # Count each physical row only once. A lone horizontal two-digit
    # tate-chu-yoko heading does not outweigh vertical body lines.
    v_votes = h_votes = 0
    for row in rows:
        rect = row.get("box_xyxy")
        if not rect:
            continue
        w, h = rect[2]-rect[0], rect[3]-rect[1]
        if h > 2*w:
            v_votes += 1
        elif w > 2*h:
            h_votes += 1
        else:
            directions = {o.get("text_direction") for o in row.get("observations", [])}
            if "vertical" in directions and "horizontal" not in directions:
                v_votes += 1
            elif "horizontal" in directions and "vertical" not in directions:
                h_votes += 1
    vertical = v_votes >= h_votes
    monotone = abs(v_votes-h_votes) >= max(1, (v_votes+h_votes)/3)
    for row in rows:
        rect = row.get("box_xyxy")
        if not rect:
            monotone = False
            continue
        l, t, u, v = rect
        ox = max(0, min(u, r) - max(l, x)) / max(1, min(u-l, r-x))
        oy = max(0, min(v, b) - max(t, y)) / max(1, min(v-t, b-y))
        if ox >= .45 and oy >= .45:
            linked.append(row["row_id"])
        before = ((t+v < y+b) if ox >= .45 else (l+u > x+r)) if vertical else (
            (l+u < x+r) if oy >= .45 else (t+v < y+b))
        previous.append((row["row_id"], before and row["row_id"] not in linked))
    prior = [rid for rid, before in previous if before]
    monotone = monotone and [rid for rid, _ in previous[:len(prior)]] == prior
    return {
        "matching_row_ids": linked,
        "after_row_id": prior[-1] if prior and monotone else None,
        "reading_order": ("vertical_rtl" if vertical else "horizontal_ltr") if monotone else "confirm_manually",
        "anchor_status": "confirm_manually" if not monotone or not rows else "suggested",
    }


def attach(pages, marks):
    """Join after automatic evidence is complete, so marks cannot alter recognition."""
    marks = checked_marks(marks)
    by_number = {p["page_number"]: p for p in pages}
    by_hash = defaultdict(list)
    for p in pages:
        by_hash[p["source_sha256"]].append(p)
    groups = defaultdict(list)
    for mark in marks:
        p = locate(mark, by_number, by_hash)
        if p is None:
            raise ValueError(f"原图缺失、已更换或定位不唯一，请重新框选或移除第 {mark['page_number']} 页章标题")
        if any(should_skip_page_ocr(role) for role in p["page_types"].values()):
            raise ValueError(f"第 {p['page_number']} 页为非正文，先修改页类型或移除章标题框")
        groups[p["page_number"]].append(mark)
    for n, selected in groups.items():
        p = by_number[n]
        if len(selected) > 64:
            raise ValueError(f"第 {n} 页章标题框过多，请检查重复标记")
        seen = set()
        ordered = sorted(selected, key=lambda m: (-sum(m["box_xyxy"][::2]), m["box_xyxy"][1], m["id"]))
        for order, m in enumerate(ordered, 1):
            box = m["box_xyxy"]
            if tuple(box) in seen:
                raise ValueError(f"第 {n} 页章标题框重复，请检查")
            seen.add(tuple(box))
            crop_sha = hashlib.sha256(json.dumps([p["source_sha256"], box],
                                                  separators=(",", ":")).encode()).hexdigest()[:32]
            ref = {"id": m["id"], "page_number": n, "source_sha256": p["source_sha256"],
                   "role": "chapter_heading", "page_order": order, "approved": False,
                   "requires_visual_review": True, "crop": f"ai_review/glyphs/{crop_sha}.png",
                   **_positions(p["rows"], box)}
            extra = {"reason": REASON, "crop_box_xyxy": box, "manual_heading": ref, "observations": []}
            extra["review_id"] = stable_sha({"page": p["page"], "source_sha256": p["source_sha256"], "extra": extra})
            p["unassigned"].append(extra)
    return len(marks)



def suggest_detached(image, boxes):
    """Find conservative isolated side slots on a regular Japanese vertical grid.

    This optional, current-page-only hint never creates a mark, performs OCR,
    inspects recognized text, or changes model geometry. No trained detectors.
    """
    import statistics
    import numpy as np
    import cv2

    width, height = image.size
    cols = sorted(((l+r)/2, r-l) for l,t,r,b in boxes
                  if 0 <= l < r <= width and 0 <= t < b <= height
                  and b-t >= .10*height and .009*width <= r-l <= .08*width)
    if len(cols) < 4:
        return []
    cw = statistics.median(v for _,v in cols)
    steps = [c[0]-a[0] for a,c in zip(cols,cols[1:]) if 1.15*cw < c[0]-a[0] < 2.6*cw]
    if len(steps) < 3:
        return []
    pitch = statistics.median(steps)
    if sum(abs(step-pitch) < .15*pitch for step in steps) < 3:
        return []
    def side_band(left, right, edge, lo, hi):
        lower, upper = round(lo*height), round(hi*height)
        ink = (np.asarray(image.crop((left,lower,right,upper)).convert("L")) < 160).astype("uint8")
        _,_,stats,_ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        found = []
        for x,y,w,h,area in stats[1:]:
            x,y,w,h,area = map(int,(x,y,w,h,area))
            if not (.27*cw <= w <= .95*cw and .55*cw <= h <= 1.25*cw
                    and .055*cw*cw <= area < .79*w*h):
                continue
            cx = left+x+w/2
            step = abs(edge-cx)/pitch
            if step < 1.6 or abs(step-round(step)) > .23:
                continue
            pad = round(.40*cw)
            if x < pad or y < pad or x+w+pad > ink.shape[1] or y+h+pad > ink.shape[0]:
                continue
            if int(ink[y-pad:y+h+pad,x-pad:x+w+pad].sum()) > area + max(2, round(.012*area)):
                continue
            a,t,r,b = left+x, lower+y, left+x+w, lower+y+h
            if any(a < X and r > x0 and t < Y and b > y0 for x0,y0,X,Y in boxes):
                continue
            found.append([a,t,r,b])
        return found

    candidates = []
    # Preserve the established top band; only try mid-page if the original
    # search on that side had no qualified mark. No OCR or new project marks.
    for left, right, edge in [(round(.035*width), round(cols[0][0]-.65*cw), cols[0][0]),
                              (round(cols[-1][0]+.65*cw), round(.965*width), cols[-1][0])]:
        if right-left < cw:
            continue
        found = side_band(left,right,edge,.06,.35)
        if not found:
            found = side_band(left,right,edge,.40,.60)
        if len(found) == 1:
            candidates.extend(found)
    return candidates


def section_number_checks(image, page):
    """Review an isolated *marked* side glyph even when OCR already has a box.

    No text prediction, page number, or next-number assumption. Keep the
    original manual evidence, row hashes, and review decisions untouched.
    """
    import math

    width, height = image.size
    if list(image.size) != page["size"]:
        raise ValueError("章框复核原图尺寸不一致")
    body = [row["box_xyxy"] for row in page["rows"] if row.get("box_xyxy")
            and row["box_xyxy"][3] - row["box_xyxy"][1] >= .10 * height]
    if len(body) < 4:
        return {}
    # Use the existing grid/quiet-zone guard but omit short native boxes:
    # detection of a glyph does not prove that its reading is correct.
    try:
        slots = suggest_detached(image, body)
    except ImportError:  # Original marks remain usable without the optional CV runtime.
        return {}
    checks = {}
    for l, t, r, b in slots:
        w, h = r-l, b-t
        if not (.40*height < (t+b)/2 < .60*height and .3*h <= w <= .95*h):
            continue
        # Section numbers precede the body in right-to-left reading order.
        if any(box[2] > l for box in body):
            continue
        matches = []
        for item in page["unassigned"]:
            if "manual_heading" not in item:
                continue
            x, y, end, bottom = item["crop_box_xyxy"]
            if (x <= l and r <= end and y <= t and b <= bottom
                    and max(end-x, bottom-y) <= 4*h):
                matches.append(item["manual_heading"]["id"])
        if len(matches) != 1:
            continue

        # Keep the native ink rectangle plus a short, landscape alternative
        # with real paper margins. No rotation/resampling or synthetic pixels.
        ink = image.crop((l,t,r,b)).convert("L").point(lambda v: 255 if v < 128 else 0).getbbox()
        if not ink:
            continue
        x, y, end, bottom = ink
        y0, y1 = min(t, t+y-2), max(b, t+bottom+2)
        span = math.ceil(1.6*(y1-y0))
        x0 = l + (x+end-span)//2
        x1 = x0 + span
        if not (0 <= x0 <= l and r <= x1 <= width and 0 <= y0 < y1 <= height):
            continue
        alternative = [x0, y0, x1, y1]
        outside = image.crop(alternative).convert("L")
        outside.paste(255, (l-x0,t-y0,r-x0,b-y0))
        if sum(outside.histogram()[:128]) > 2:
            continue

        refs = []
        for item in (*page["rows"], *page["unassigned"]):
            for obs in item["observations"]:
                rect = obs.get("box_xyxy")
                if (not rect or obs.get("seeded_reuse") or obs.get("recognition_status") != "recognized"):
                    continue
                a, c, e, f = rect
                if (max(e-a, f-c) > 2*h or min(e,r)-max(a,l) < .7*w or min(f,b)-max(c,t) < .7*h):
                    continue
                text = ''.join(obs["raw_text"].split())
                if text:
                    refs.append({"engine":obs["engine"], "index":obs["index"],
                                 "decimal_digits":len(text) if text.isdecimal() else None})
        if not refs:
            reason = "no_compact_ocr"
        elif any((ref["decimal_digits"] or 0) > 1 for ref in refs):
            reason = "narrow_ink_multiple_digits"
        else:
            reason = "inspect_isolated_glyph"
        checks[matches[0]] = {
            "kind":"detached_section_number_candidate", "reason":reason, "source_refs":refs,
            "ink_box_xyxy":[l,t,r,b], "landscape_box_xyxy":alternative,
            "source_sha256":page["source_sha256"], "requires_visual_review":True,
            "independent_vote":False, "auto_apply":False,
        }
    return checks
