"""Headless bounded OCR review scheduling; no GUI dependencies."""
from __future__ import annotations
import os

def _bounded_review_rows(rows, review_engine: str, *, column_budget: int | None = None, policy: str | None = None):
    """Select high-value disagreement rows under an explicit physical-column budget.

    Returned rows remain ordinary unresolved conflicts. This helper only decides
    where an expensive reviewer is allowed to acquire extra OCR evidence.
    """
    # Publication mode is explicit opt-in. It includes one-character lexical
    # conflicts that the fast structural filter excludes, but never accepts
    # the extra vote or changes any existing OCR candidate.
    publication = str(policy or os.environ.get("NOVEL_FORMATTER_REVIEW_POLICY", "fast")).strip().lower() == "publication"
    high_value_rows = [row for row in rows if (
        row.needs_more_local_evidence if publication else row.high_value_review_evidence
    ) and any(str(value) for value in (row.column_ids or ()))]
    if column_budget is None:
        default_budget = (len({str(cid) for row in high_value_rows for cid in (row.column_ids or ()) if str(cid)})
                          if publication else (80 if str(review_engine) == "manga_48px" else 256))
        try:
            column_budget = max(0, int(os.environ.get(
                "NOVEL_FORMATTER_REVIEW_MAX_COLUMNS", str(default_budget)
            ) or default_budget))
        except (TypeError, ValueError):
            column_budget = default_budget
    column_budget = max(0, int(column_budget))
    ranked_rows = sorted(
        high_value_rows,
        key=lambda row: (-float(row.local_review_priority), int(row.index)),
    )
    selected = []
    column_ids: set[str] = set()
    for row in ranked_rows:
        row_ids = {str(value) for value in (row.column_ids or ()) if str(value)}
        added = row_ids - column_ids
        if column_budget <= 0:
            break
        if len(column_ids) + len(added) > column_budget:
            continue
        selected.append(row)
        column_ids.update(row_ids)
        if len(column_ids) >= column_budget:
            break
    return selected, column_ids, column_budget

