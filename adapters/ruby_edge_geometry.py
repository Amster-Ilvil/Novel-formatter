"""Shared geometric evidence for compact side-Ruby runs; no recognition dependency."""
from typing import Sequence

def compact_ruby_runs(
    boxes: Sequence[tuple[int, int, int, int]], *, side: str,
    body_left: int, body_right: int, body_width: int, row_sequence_gap: int,
) -> list[tuple[int, int, tuple[tuple[int, int, int, int], ...]]]:
    """Collapse side boxes into compact 3+-row vertical Ruby sequences."""
    if not boxes:
        return []
    # First merge only boxes that occupy the same printed mini-glyph row.
    rows: list[dict[str, object]] = []
    for box in sorted(boxes, key=lambda item: (item[1], item[3], item[0])):
        if rows and box[1] <= int(rows[-1]["bottom"]) + 1:
            rows[-1]["top"] = min(int(rows[-1]["top"]), box[1])
            rows[-1]["bottom"] = max(int(rows[-1]["bottom"]), box[3])
            cast_boxes = rows[-1]["boxes"]
            assert isinstance(cast_boxes, list)
            cast_boxes.append(box)
        else:
            rows.append({"top": box[1], "bottom": box[3], "boxes": [box]})

    sequences: list[list[dict[str, object]]] = []
    for row in rows:
        if (
            sequences
            and int(row["top"]) - int(sequences[-1][-1]["bottom"]) <= row_sequence_gap
        ):
            sequences[-1].append(row)
        else:
            sequences.append([row])

    result: list[tuple[int, int, tuple[tuple[int, int, int, int], ...]]] = []
    for sequence in sequences:
        if len(sequence) < 3:
            continue
        flat: list[tuple[int, int, int, int]] = []
        for row in sequence:
            row_boxes = row["boxes"]
            assert isinstance(row_boxes, list)
            flat.extend(row_boxes)
        top = min(box[1] for box in flat)
        bottom = max(box[3] for box in flat)
        if bottom - top < max(18, round(body_width * 0.90)):
            continue
        # The run must actually hug this column edge.  This rejects distant
        # annotations belonging to another physical column.
        if side == "left":
            nearest_gap = body_left - max(box[2] for box in flat)
        else:
            nearest_gap = min(box[0] for box in flat) - body_right
        if nearest_gap > max(6, round(body_width * 0.35)):
            continue
        result.append((top, bottom, tuple(flat)))
    return result
