from __future__ import annotations

from functools import partial

from PySide6.QtCore import Qt, QModelIndex, QTimer
from PySide6.QtGui import QColor, QKeySequence, QShortcut, QTextCursor, QTextCharFormat
from PySide6.QtWidgets import QAbstractItemView, QPlainTextEdit, QTextEdit

from models.document import UnifiedDocument
from ui.ocr.compare_widgets import _FusionDecisionRow
from ui.ocr.review_flow import candidate_for_key, step_pending


def re_sub_font_size(style: str, size: int) -> str:
    import re
    if re.search(r'font-size:\s*\d+px', style):
        return re.sub(r'font-size:\s*\d+px', f'font-size:{int(size)}px', style)
    return style + f'QPlainTextEdit{{font-size:{int(size)}px;}}'


class OCRCompareViewMixin:

    def _review_font_size_changed(self, _index: int = -1) -> None:
        size = int(self._review_font_size_combo.currentData() or 16)
        for widget in list(getattr(self, '_fusion_widgets', {}).values()) + list(getattr(self, '_fusion_widget_cache', {}).values()):
            for card in getattr(widget, '_cards', ()):
                # Qt stylesheet font-size has precedence over setFont; edit the
                # narrow QPlainTextEdit rule only, leaving diff highlights alone.
                original = card.editor.styleSheet()
                import re
                card.editor.setStyleSheet(re.sub(r'font-size:\s*\d+px', f'font-size:{size}px', original))
                card._fit_editor_height()
        editor = getattr(self, '_manual_decision_editor', None)
        if editor is not None:
            editor.setStyleSheet(re_sub_font_size(editor.styleSheet(), size))
            self._schedule_manual_decision_editor_fit()

    def _toggle_page_column_view(self) -> None:
        self._page_nav_preferred = not bool(getattr(self, '_page_nav_preferred', False))
        self._sync_page_column_visibility()

    def _sync_page_column_visibility(self) -> None:
        page = getattr(self, '_page_nav_view', None)
        if page is None:
            return
        decision = getattr(self, '_review_mode', '') == 'decision'
        full_available = bool(page.image_path)
        full_active = bool(getattr(self, '_page_nav_preferred', False) and decision and full_available)
        page.setVisible(full_active)
        info = getattr(self, '_page_nav_info', None)
        if info is not None:
            info.setVisible(full_active)
        zoom = getattr(self, '_page_nav_zoom_btn', None)
        if zoom is not None:
            zoom.setVisible(full_active)
            zoom.setEnabled(full_active and bool(page.active_regions))
        controls = getattr(self, '_page_nav_zoom_controls', None)
        if controls is not None:
            controls.setVisible(full_active)
        toggle = getattr(self, '_page_nav_toggle', None)
        if toggle is not None:
            toggle.setVisible(decision and full_available)
            toggle.setText('切到裁片' if full_active else '切到全页')
        mounted = getattr(self, '_mounted_reference_row', None)
        if mounted is not None:
            # A delayed crop may arrive after a page or mode change. Keep
            # only one evidence pane visible even after that async callback.
            mounted._reference_preview.setProperty("nfPageEvidenceActive", full_active)
            mounted._reference_preview.setVisible(decision and not full_active and bool(mounted._reference_path))

    def _step_page_column(self, direction: int) -> None:
        index = getattr(self, '_page_nav_index', None)
        if index is None:
            return
        pages = index.pages_by_row.get(self._current_row(), ())
        page = getattr(self, '_page_nav_current_page', 0)
        if page not in pages:
            return
        position = pages.index(page) + int(direction)
        if 0 <= position < len(pages):
            self._page_nav_forced_page = pages[position]
            self._refresh_page_column_link()

    def _refresh_page_column_link(self) -> None:
        view = getattr(self, '_page_nav_view', None)
        comparison = getattr(self, '_comparison', None)
        if view is None:
            return
        if comparison is None or not getattr(comparison, 'rows', ()):
            view.set_page('')
            self._sync_page_column_visibility()
            return
        from ui.ocr.page_column_navigator import PageColumnIndex
        document = getattr(self, '_reference_doc', None) or getattr(self, '_primary_doc', None)
        provider = getattr(self, '_recovery_page_image_provider', None)
        try:
            fallback = tuple(provider() or ()) if callable(provider) else ()
        except Exception:
            fallback = ()
        key = (id(document), id(comparison), len(comparison.rows), fallback)
        if key != getattr(self, '_page_nav_index_key', None):
            self._page_nav_index = PageColumnIndex(document, comparison.rows, fallback)
            self._page_nav_index_key = key
        index = self._page_nav_index
        row_number = self._current_row()
        row = comparison.rows[row_number]
        if row_number != getattr(self, '_page_nav_last_row', -1):
            self._page_nav_forced_page = 0
        preferred = (getattr(self, '_page_nav_forced_page', 0)
                     or int(getattr(row, 'page', 0) or 0))
        page, regions = index.location_for_row(row_number, preferred)
        self._page_nav_current_page = page
        self._page_nav_last_row = row_number
        pages_for_row = index.pages_by_row.get(row_number, ())
        position = pages_for_row.index(page) if page in pages_for_row else -1
        for name, enabled in (('_page_nav_prev_btn', position > 0),
                              ('_page_nav_next_btn', 0 <= position < len(pages_for_row) - 1)):
            button = getattr(self, name, None)
            if button is not None:
                button.setEnabled(enabled)
        path = index.paths.get(page, '')
        view.set_page(path, index.regions_by_page.get(page, ()), (r.column_id for r in regions))
        info = getattr(self, '_page_nav_info', None)
        if info is not None:
            if path and regions:
                total_pages = len(index.paths)
                info.setText(f'原图第 {page} 页（已载入 {total_pages} 页）· 句 {row_number + 1}/{len(comparison.rows)} · '
                             f'定位 {len(regions)} 个物理列；点击列框切换候选')
            elif path:
                info.setText(f'第 {page} 页 · 无可确认的物理列几何坐标')
            else:
                info.setText('当前句缺少完整的原图/列框映射；已保留原有裁片入口')
        self._sync_page_column_visibility()
        progress = getattr(self, '_review_progress_label', None)
        if progress is not None:
            total = len(comparison.rows)
            completed = sum(not bool(getattr(s, 'unresolved', False)) for s in self._fusion_states)
            progress.setText(f'第 {row_number + 1:,} / {total:,} 句 · 已裁决 {completed:,}（{100 * completed / max(1, total):.1f}%）')

    def _on_full_page_column_clicked(self, column_id: str) -> None:
        index = getattr(self, '_page_nav_index', None)
        if index is None:
            return
        target = index.row_for_column(column_id, self._current_row(), self._fusion_states)
        if target is None:
            return
        # If one column belongs to a sentence continuing across two physical
        # pages, preserve the clicked page rather than jumping back to the
        # first page simply because the row identity changed.
        clicked_page = getattr(self, '_page_nav_current_page', 0)
        if clicked_page in index.pages_by_row.get(target, ()):
            self._page_nav_forced_page = clicked_page
        if getattr(self, '_show_resolved_history', False) and target not in self._resolved_history_rows():
            self._resolved_history_check.setChecked(False)
        self._select_row(target)
        if clicked_page in index.pages_by_row.get(target, ()) and getattr(self, '_page_nav_current_page', 0) != clicked_page:
            self._page_nav_forced_page = clicked_page
            self._refresh_page_column_link()
        view = getattr(self, '_page_nav_view', None)
        if view is not None:
            view.focus_column(column_id)
            self._sync_page_column_visibility()

    def _zoom_active_physical_column(self) -> None:
        view = getattr(self, '_page_nav_view', None)
        if view is None or not view.image_path or not view.active_regions:
            return
        from ui.ocr.reference_zoom_dialog import ReferenceZoomDialog
        regions = view.active_regions
        # Combine selected columns on the same page into one fitted ROI.
        left = min(r.bbox[0] for r in regions)
        top = min(r.bbox[1] for r in regions)
        right = max(r.bbox[0] + r.bbox[2] for r in regions)
        bottom = max(r.bbox[1] + r.bbox[3] for r in regions)
        ReferenceZoomDialog(view.image_path, self, normalized_bbox=(left, top, right - left, bottom - top)).exec()

    def _set_compare_task_progress(
        self,
        visible: bool,
        *,
        value: int | None = None,
        text: str = "",
        indeterminate: bool = False,
    ) -> None:
        """Mirror long-running AI/exchange work into the visible compact toolbar.

        Batch 37 deliberately hides the legacy dense header.  Its historical
        source-correction/AI progress bars therefore became invisible even
        though the worker signals still fired.  This is the single user-visible
        progress authority for AI adjudication and package exchange.
        """
        bar = getattr(self, "_compact_task_progress", None)
        if bar is None:
            return
        if indeterminate:
            bar.setRange(0, 0)
        else:
            if bar.minimum() == 0 and bar.maximum() == 0:
                bar.setRange(0, 100)
            if value is not None:
                bar.setValue(max(0, min(100, int(value))))
        if text:
            bar.setFormat(str(text))
        bar.setVisible(bool(visible))

    def _set_advanced_actions_visible(self, visible: bool):
        self._advanced_actions_panel.setVisible(bool(visible))
        self._more_actions_btn.setText("收起操作 ▴" if visible else "更多操作 ▾")


    def _sync_compact_compare_controls(self) -> None:
        """Mirror backend state into the full-overview command bar."""
        full = getattr(self, "_compact_full_compare_btn", None)
        backend = getattr(self, "_full_text_compare_check", None)
        if full is not None:
            enabled = bool(backend is not None and backend.isEnabled())
            full.setEnabled(enabled)
            full.setText("显示全文")
            full.setVisible(getattr(self, "_review_mode", "full") == "decision")
        image_review = getattr(self, "_compact_image_review_btn", None)
        if image_review is not None:
            # The visible button is the action authority.  Do not proxy-click the
            # hidden reference-card button: restored sessions can leave that
            # compatibility widget stale even though a valid multi-model session
            # is active.
            image_review.setEnabled(self._multi_review_controls_available())
            image_review.setVisible(getattr(self, "_review_mode", "full") != "decision")
        apply_all = getattr(self, "_compact_apply_all_btn", None)
        backend_apply = getattr(self, "_apply_btn", None)
        if apply_all is not None:
            apply_all.setEnabled(bool(backend_apply is not None and backend_apply.isEnabled()))
        ai = getattr(self, "_compact_ai_btn", None)
        backend_ai = getattr(self, "_ai_adjudicate_btn", None)
        if ai is not None:
            ai.setEnabled(bool(backend_ai is not None and backend_ai.isEnabled()))
        status = getattr(self, "_compact_compare_state", None)
        if status is not None:
            detail = getattr(self, "_detail", None)
            summary = getattr(self, "_summary", None)
            value = ""
            if detail is not None and detail.text().strip() and detail.text().strip() != "当前句：—":
                value = detail.text().strip()
            elif summary is not None:
                value = summary.text().strip()
            status.setText(value or "等待 OCR 结果")


    def _refresh_full_only_text(self) -> None:
        """Use the complete aligned three-model rows, never the single-card editors.

        The table is read-only and virtualized. A single scrollbar synchronizes
        OCR models and the fused result. No source model or decision is changed.
        """
        target = getattr(self, "_full_comparison_table", None)
        if target is None:
            return
        rows = getattr(getattr(self, "_comparison", None), "rows", ())
        reset = target.set_comparison(self._comparison, self._fusion_states, self._labels)
        if reset and getattr(self, '_full_search_input', None) is not None:
            self._apply_full_book_search()
        if reset and rows:
            from PySide6.QtCore import QItemSelectionModel
            current = min(max(0, int(getattr(self, "_current_row_index", 0))), len(rows) - 1)
            idx = target.model().index(current, 0)
            target.selectionModel().select(idx, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
            target.scrollTo(idx, QAbstractItemView.PositionAtCenter)
        note = getattr(self, "_full_overview_note", None)
        if note is not None:
            pending = sum(bool(state.unresolved) for state in self._fusion_states)
            conflicts = sum(target.model().row_disagrees(i) for i in range(len(rows)))
            layout = getattr(self, "_full_overview_layout", "boxes")
            mode = {
                "boxes": "原版多模型框",
                "table": "多模型对齐表格",
                "fusion": "融合全文（只读）",
            }.get(layout, "原版多模型框")
            note.setText(
                f"{mode} · {len(rows)} 行 / {len(self._documents)} 模型 · "
                f"模型不一致 {conflicts} 行 · 待裁决 {pending} 行"
                " · 双击行进入逐句校对；原始 OCR 与人工选择均不变"
            )

    def _apply_full_book_search(self) -> None:
        table = getattr(self, '_full_comparison_table', None)
        entry = getattr(self, '_full_search_input', None)
        if table is None or entry is None:
            return
        query = entry.text().strip()
        all_models = bool(getattr(self, '_full_search_scope').currentData())
        count = table.search_text(query, all_models=all_models)
        status = getattr(self, '_full_search_count', None)
        if status is not None:
            status.setText((f'{count} 处匹配' if count else '未找到') if query else '')
        self._full_find_prev_btn.setEnabled(bool(count))
        self._full_find_next_btn.setEnabled(bool(count))

    def _step_full_book_search(self, *, backward: bool = False) -> None:
        # Force the latest input into the result set, even if the debounce
        # timer has not fired before the user presses Enter.
        if self._full_search_timer.isActive():
            self._full_search_timer.stop()
            self._apply_full_book_search()
        row, ordinal, total = self._full_comparison_table.find_next(backward=backward)
        if row is not None:
            self._full_search_count.setText(f'{ordinal}/{total} · 第 {row + 1} 行')

    def _step_full_book_difference(self, *, backward: bool = False) -> None:
        row, ordinal, total = self._full_comparison_table.jump_difference(backward=backward)
        if row is not None:
            self._full_overview_note.setToolTip(
                f'分歧 {ordinal}/{total} · 正文第 {row + 1} 行；双击进入对应图文裁决'
            )
        else:
            self._full_overview_note.setToolTip('当前全文没有多模型差异')

    def _open_full_comparison_row(self, index) -> None:
        """Jump from a full-book difference to the same editable stable row."""
        if not index.isValid():
            return
        row = index.row()
        self._set_full_only_view(False)
        toggle = getattr(self, "_full_only_check", None)
        if toggle is not None:
            toggle.blockSignals(True)
            toggle.setChecked(False)
            toggle.blockSignals(False)
        self._set_review_mode("decision")
        self._select_row(row)

    def _set_full_only_view(self, checked: bool) -> None:
        """Backward-compatible proxy: checked selects table, off restores default boxes."""
        self._set_full_layout_mode("table" if checked else "boxes")

    def _set_full_layout_mode(self, mode: str) -> None:
        """Switch between fused reading, aligned models and original model boxes.

        In particular the original source editors must not be destroyed or
        replaced by the new table: they are still useful for independent model
        inspection and synchronized per-model scrolling.
        """
        if mode not in {"fusion", "table", "boxes"}:
            return
        if not self._multi_review_controls_available():
            return
        if self._review_mode != "full":
            self._set_review_mode("full")
        self._full_overview_layout = mode
        self._full_overview_multimodel = mode == "table"
        toggle = getattr(self, "_full_only_check", None)
        if toggle is not None:
            toggle.blockSignals(True)
            toggle.setChecked(mode == "table")
            toggle.blockSignals(False)
        self._sync_full_only_visibility()

    def _sync_full_only_visibility(self) -> None:
        panel = getattr(self, "_full_overview_panel", None)
        if panel is None:
            return
        full = bool(self._review_mode == "full" and self._multi_review_controls_available())
        layout = getattr(self, "_full_overview_layout", "boxes")
        if layout not in {"fusion", "table", "boxes"}:
            layout = "boxes"
        self._full_only_enabled = full
        table_visible = full and layout != "boxes"
        if table_visible:
            self._refresh_full_only_text()
            self._full_comparison_table.set_fusion_only(layout == "fusion")
        panel.setVisible(table_visible)
        self._main_splitter.setVisible(not table_visible)
        if full and layout == "boxes":
            # The old independently scrollable per-OCR frames and the fusion
            # candidate area are both present in the original splitter.
            self._source_area.setVisible(True)
            self._result_panel.setVisible(True)
            self._main_splitter.setSizes([390, 610])
        elif self._review_mode == "decision":
            self._source_area.setVisible(False)
        bar = getattr(self, "_full_layout_bar", None)
        if bar is not None:
            bar.setVisible(full)
        for key, button in getattr(self, "_full_layout_buttons", {}).items():
            button.setEnabled(full)
            if button.isChecked() != (key == layout):
                button.setChecked(key == layout)
        toggle = getattr(self, "_full_only_check", None)
        if toggle is not None:
            # Compatibility proxy kept functional for older automation, but
            # three explicit options are now visible in the full mode bar.
            toggle.setEnabled(full)
            toggle.setVisible(False)

    def _multi_review_controls_available(self) -> bool:
        """Return whether a real multi-model comparison is currently active."""
        return bool(
            self._mode == "multi"
            and self._comparison is not None
            and len(self._documents) >= 2
        )


    def _sync_review_mode_controls(self) -> bool:
        """Keep every load/restore path in sync with the visible view switch."""
        available = self._multi_review_controls_available()
        self._decision_mode_btn.setEnabled(available)
        self._full_mode_btn.setEnabled(available)
        self._full_text_compare_check.setEnabled(available)
        if not available:
            self._full_text_compare_check.blockSignals(True)
            self._full_text_compare_check.setChecked(False)
            self._full_text_compare_check.blockSignals(False)
        self._sync_compact_compare_controls()
        return available


    def _show_default_full(self) -> None:
        """Return to the default full overview with original model boxes."""
        if not self._multi_review_controls_available():
            return
        self._full_overview_multimodel = False
        self._full_overview_layout = "boxes"
        toggle = getattr(self, "_full_only_check", None)
        if toggle is not None:
            toggle.blockSignals(True)
            toggle.setChecked(False)
            toggle.blockSignals(False)
        self._set_review_mode("full")
        self._sync_full_only_visibility()

    def _show_fused_full(self) -> None:
        """Explicitly select the fused-text-only full overview."""
        if not self._multi_review_controls_available():
            return
        self._full_overview_multimodel = False
        self._full_overview_layout = "fusion"
        toggle = getattr(self, "_full_only_check", None)
        if toggle is not None:
            toggle.blockSignals(True)
            toggle.setChecked(False)
            toggle.blockSignals(False)
        self._set_review_mode("full")
        self._sync_full_only_visibility()

    def _show_multimodel_full(self) -> None:
        """Explicit full-model comparison remains available on user request."""
        if not self._multi_review_controls_available():
            return
        self._set_review_mode("full")
        toggle = getattr(self, "_full_only_check", None)
        if toggle is not None:
            toggle.setChecked(True)

    def _toggle_full_text_compare(self, checked: bool):
        """Legacy full-text switch returns to the default original model boxes."""
        if not self._sync_review_mode_controls():
            return
        if bool(checked):
            self._show_default_full()
        else:
            self._set_review_mode("decision")

    def _set_review_mode(self, mode: str, _checked=False, *, force: bool = False):
        """Switch view organization only; OCR documents and decisions stay shared."""
        mode = str(mode or "full")
        if mode not in {"decision", "full"}:
            return
        if not self._multi_review_controls_available():
            return
        # “图文对照” is the *original* sentence decision surface, not the
        # deleted independent ImageReview workspace. Both modes own no duplicate
        # OCR documents or adjudication state.
        if not force and mode == self._review_mode:
            return
        if mode == "decision":
            # A later return to full overview always starts from the original
            # model boxes, regardless of the last table/fusion layout.
            self._full_overview_multimodel = False
            self._full_overview_layout = "boxes"
            toggle = getattr(self, "_full_only_check", None)
            if toggle is not None:
                toggle.blockSignals(True)
                toggle.setChecked(False)
                toggle.blockSignals(False)
        self._review_mode = mode
        title = getattr(self, "_compact_title_label", None)
        if title is not None:
            title.setText("图文对照" if mode == "decision" else "全文总览")
        decision_mode = mode == "decision"
        self._decision_mode_btn.setChecked(decision_mode)
        self._full_mode_btn.setChecked(not decision_mode)
        self._full_text_compare_check.blockSignals(True)
        self._full_text_compare_check.setChecked(not decision_mode)
        self._full_text_compare_check.blockSignals(False)
        self._decision_queue_panel.setVisible(True)
        self._auto_advance_check.setVisible(False)
        self._review_only_check.setVisible(False)
        # Phase 20: the default adjudication surface mirrors the redesign mockup:
        # queue on the left, candidate cards on the right.  The six raw OCR source
        # editors remain intact and reappear instantly in Full Text mode; nothing
        # is discarded or re-OCRed when the presentation changes.
        if hasattr(self, "_source_area") and self._mode == "multi":
            self._source_area.setVisible(not decision_mode)
        if hasattr(self, "_result_panel") and self._mode == "multi":
            # Full-text mode retains disagreement candidates and adjudication;
            # only the per-sentence reference imagery is hidden.
            self._result_panel.setVisible(True)
        if hasattr(self, "_main_splitter"):
            self._main_splitter.setSizes([0, 820] if decision_mode else [340, 820])

        self._single_card_check.blockSignals(True)
        self._single_card_check.setChecked(decision_mode)
        self._single_card_check.blockSignals(False)
        self._review_only_check.blockSignals(True)
        self._review_only_check.setChecked(decision_mode)
        self._review_only_check.blockSignals(False)
        self._set_single_card_mode(decision_mode)
        self._set_review_only(decision_mode)

        if decision_mode:
            self._result_title.setText("候选结果")
            self._workspace_title.setText("图文对照 · 逐句裁决")
            self._refresh_decision_queue(force=True)
        else:
            self._result_title.setText("全文融合结果")
            self._workspace_title.setText("OCR 对比 · 全文总览")
            self._refresh_decision_queue(force=True)
        self._sync_full_only_visibility()
        self._sync_compact_compare_controls()
        self._sync_page_column_visibility()
        if self._comparison is not None and self._fusion_states:
            # Navigation only: keep the exact stable row (including a resolved
            # row or unconfirmed draft), never jump to another queue item.
            self._select_row(self._current_row())


    def _request_image_review(self):
        self._set_review_mode("decision")


    @staticmethod
    def _queue_preview_text(state) -> str:
        candidates = list(getattr(state, "candidates", ()) or ())
        text = ""
        if candidates:
            preferred = getattr(state, "preferred_model_index", None)
            for candidate in candidates:
                if preferred is not None and preferred in tuple(getattr(candidate, "model_indices", ()) or ()):
                    text = str(getattr(candidate, "text", "") or "")
                    break
            if not text:
                text = str(getattr(candidates[0], "text", "") or "")
        text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
        return text[:28] + ("…" if len(text) > 28 else "")


    def _resolved_history_rows(self) -> tuple[int, ...]:
        """Return explicitly adjudicated rows matching the active history filter."""
        from engine.ocr_compare_view_model import fusion_decision_origin_group
        wanted = str(getattr(self, "_resolved_history_group", "all") or "all")
        rows: list[int] = []
        for index, state in enumerate(self._fusion_states):
            if state.unresolved or state.selected_index is None:
                continue
            group = fusion_decision_origin_group(str(getattr(state, "selection_origin", "") or ""))
            if not group:
                continue
            if wanted == "all" or group == wanted:
                rows.append(index)
        return tuple(rows)


    def _decision_navigation_rows(self) -> tuple[int, ...]:
        if bool(getattr(self, "_show_resolved_history", False)):
            return self._resolved_history_rows()
        if (
            bool(getattr(getattr(self, "_active_review_check", None), "isChecked", lambda: False)())
            and self._comparison is not None
        ):
            try:
                from engine.ocr_review_priority import prioritized_unresolved_rows
                return prioritized_unresolved_rows(
                    self._comparison.rows, self._fusion_states
                )
            except Exception:
                pass
        return tuple(index for index, state in enumerate(self._fusion_states) if state.unresolved)


    def disagreement_queue_row_order(self) -> tuple[int, ...]:
        """Return exactly the row order currently exposed by the review queue.

        Image Review is a synchronized view of OCR Compare.  When OCR Compare is
        filtered (for example to three-way disagreements, broken candidates, or a
        page/text search), publishing the unfiltered pending order makes switching
        views jump to a different task set.  Prefer the visible queue model whenever
        it is active; fall back to the underlying navigation order before the queue
        has been built.
        """
        if bool(getattr(self, "_show_resolved_history", False)):
            return ()
        model = getattr(self, "_decision_queue_model", None)
        if model is not None and str(getattr(self, "_review_mode", "")) == "decision":
            return tuple(int(value) for value in (getattr(model, "rows", ()) or ()))
        return tuple(self._decision_navigation_rows())


    def _publish_disagreement_queue_order(self, rows=None) -> None:
        if bool(getattr(self, "_show_resolved_history", False)):
            return
        values = self.disagreement_queue_row_order() if rows is None else tuple(
            int(value) for value in rows
        )
        signal = getattr(self, "disagreement_queue_order_changed", None)
        if signal is not None:
            signal.emit(tuple(values))


    def _toggle_active_review_queue(self, checked: bool) -> None:
        self._decision_queue_signature = ()
        self._refresh_decision_queue(force=True)
        if bool(getattr(self, "_show_resolved_history", False)):
            return
        rows = self._decision_navigation_rows()
        if checked and rows and self._single_card_enabled and self._review_only_enabled:
            self._select_row(rows[0])
            self._summary.setText(
                "已启用高风险优先：只调整待判断顺序，不改变任何 OCR 候选或融合结果。"
            )


    @staticmethod
    def _decision_history_label(state) -> str:
        from engine.ocr_compare_view_model import fusion_decision_origin_label
        return fusion_decision_origin_label(str(getattr(state, "selection_origin", "") or ""))


    def _show_no_pending_decisions(self, message: str = "所有待判断句均已裁决") -> None:
        """Clear the one-card workspace so the last resolved sentence never lingers."""
        self._clear_fusion_widgets(dispose=False)
        self._fusion_window_indices = ()
        if self._single_card_enabled:
            self._single_card_preview_row = -1
            self._loading_text = True
            try:
                for editor in self._source_editors[:len(self._documents)]:
                    editor.setUpdatesEnabled(False)
                    try:
                        editor.clear()
                        editor.setReadOnly(True)
                    finally:
                        editor.setUpdatesEnabled(True)
            finally:
                self._loading_text = False
        self._row_state.setText("当前句：—")
        self._detail.setText(str(message or ""))
        self._detail.setToolTip(self._detail.text())
        self._virtual_hint.setText(
            f"待判断 0 句 · 全部 {len(self._fusion_states)} 句"
            if not self._show_resolved_history
            else str(message or "")
        )
        if hasattr(self, "_next_sentence_btn"):
            self._next_sentence_btn.setEnabled(False)


    def _sync_canonical_authority_from_states(self, row_indices=None) -> int:
        """Mirror explicit UI/fusion decisions into the single canonical store.

        Human, local Paddle, local visual-AI and imported cloud-AI selections all
        end here.  Automatic/provisional candidates are deliberately excluded.
        Modern sentence_group_id identity prevents one physical OCR column from
        fanning a decision out to several sentence groups.
        """
        if self._comparison is None or not self._fusion_states:
            return 0
        from engine.multi_ocr_source_correction import (
            canonical_decision_from_fusion_state, canonical_decision_key,
        )
        if row_indices is None:
            indices = range(min(len(self._comparison.rows), len(self._fusion_states)))
        else:
            indices = sorted({
                int(value) for value in row_indices
                if 0 <= int(value) < min(len(self._comparison.rows), len(self._fusion_states))
            })
        changed = 0
        for row_index in indices:
            row = self._comparison.rows[row_index]
            state = self._fusion_states[row_index]
            key = canonical_decision_key(row)
            if not key:
                continue
            decision = canonical_decision_from_fusion_state(row, state, self._labels)
            if decision is not None:
                existing = self._canonical_source_decisions.get(key)
                # Recovery/import may reconstruct the UI candidate from an
                # already richer canonical record.  If text+source are unchanged,
                # keep that record instead of discarding migration/raw-evidence
                # metadata.  Legacy AI overlays intentionally keep their original
                # source record even though the UI marker itself is ``ai_overlay``.
                state_origin = str(getattr(state, "selection_origin", "") or "")
                if (
                    isinstance(existing, dict)
                    and existing.get("status") == "accepted"
                    and str(existing.get("final_text", "") or "") == str(decision.get("final_text", "") or "")
                    and (
                        state_origin == "ai_overlay"
                        or str(existing.get("source", "") or "") == str(decision.get("source", "") or "")
                    )
                ):
                    continue
                if existing != decision:
                    self._canonical_source_decisions[key] = decision
                    changed += 1
            elif bool(getattr(state, "unresolved", False)):
                # Re-opening an explicitly adjudicated row removes its current
                # authority; the next export must therefore return it to pending.
                if key in self._canonical_source_decisions:
                    self._canonical_source_decisions.pop(key, None)
                    changed += 1
        return changed


    def _sync_after_bulk_resolution(self, preferred_row: int | None = None) -> None:
        """Refresh the adjudication workspace after a bulk/local/AI decision pass.

        Review-only mode must never leave a now-resolved sentence visible.  If
        unresolved rows remain, jump to the nearest next one; if none remain,
        clear the current candidate/source preview completely.  History mode is
        read-only and keeps browsing resolved rows instead.
        """
        self._sync_canonical_authority_from_states()
        self._refresh_decision_queue(force=True)
        self._update_unresolved_summary()
        if not self._fusion_states:
            self._show_no_pending_decisions("当前没有 OCR 对比句")
            return
        if self._show_resolved_history:
            rows = self._resolved_history_rows()
            if not rows:
                self._show_no_pending_decisions("当前筛选没有已裁决句")
                return
            current = self._current_row()
            self._select_row(current if current in rows else rows[0])
            return
        if not self._review_only_enabled:
            current = self._current_row()
            self._select_row(max(0, min(current, len(self._fusion_states) - 1)))
            return
        unresolved = tuple(self._decision_navigation_rows())
        if not unresolved:
            self._show_no_pending_decisions()
            return
        # Active-review mode intentionally owns the navigation sequence.  After
        # a bulk/local/AI pass we jump to the highest-risk unresolved sentence
        # rather than falling back to physical row order.  Without priority mode
        # the helper returns the historical document-order sequence.
        if bool(getattr(getattr(self, "_active_review_check", None), "isChecked", lambda: False)()):
            target = unresolved[0]
        else:
            try:
                start = int(self._current_row() if preferred_row is None else preferred_row)
            except (TypeError, ValueError, OverflowError):
                start = self._current_row()
            after = [value for value in unresolved if value >= start]
            target = after[0] if after else unresolved[0]
        self._select_row(target)


    def _toggle_resolved_history(self, checked: bool) -> None:
        self._show_resolved_history = bool(checked)
        self._resolved_history_filter.setEnabled(bool(checked))
        self._resolved_history_filter.setVisible(bool(checked))
        self._review_only_check.setEnabled(not bool(checked))
        for index, button in enumerate(self._choose_buttons):
            visible = index < len(self._documents) and button.isVisible()
            button.setEnabled((not bool(checked)) and visible)
        self._prev_group_btn.setText("← 上一已裁决" if checked else "← 上一分歧")
        self._next_group_btn.setText("下一已裁决 →" if checked else "下一分歧 →")
        self._refresh_decision_queue(force=True)
        if not self._fusion_states:
            return
        if checked:
            rows = self._resolved_history_rows()
            if not rows:
                self._show_no_pending_decisions("当前筛选没有已裁决句")
                self._update_unresolved_summary()
                return
            target = self._current_row() if self._current_row() in rows else rows[0]
            self._select_row(target)
            self._summary.setText(
                f"已进入裁决历史：显示 {len(rows)} 句；仅浏览，不会改动任何裁决结果。"
            )
        else:
            unresolved = tuple(self._decision_navigation_rows())
            if self._review_only_enabled:
                if unresolved:
                    self._select_row(unresolved[0])
                else:
                    self._show_no_pending_decisions()
            else:
                self._select_row(self._current_row())
        self._update_unresolved_summary()


    def _resolved_history_filter_changed(self, _index: int = -1) -> None:
        self._resolved_history_group = str(self._resolved_history_filter.currentData() or "all")
        if not self._show_resolved_history:
            return
        rows = self._resolved_history_rows()
        self._refresh_decision_queue(force=True)
        if rows:
            target = self._current_row() if self._current_row() in rows else rows[0]
            self._select_row(target)
        else:
            self._show_no_pending_decisions("当前筛选没有已裁决句")
        self._update_unresolved_summary()


    def _decision_queue_display_text(self, row_index: int) -> str:
        if not 0 <= int(row_index) < len(self._fusion_states):
            return ""
        row_index = int(row_index)
        state = self._fusion_states[row_index]
        history_mode = bool(getattr(self, "_show_resolved_history", False))
        active_priority = bool(
            not history_mode
            and getattr(self, "_active_review_check", None) is not None
            and self._active_review_check.isChecked()
        )
        badge = ""
        if history_mode:
            badge = self._decision_history_label(state) or "已裁决"
        elif active_priority and self._comparison is not None:
            try:
                from engine.ocr_review_priority import review_priority
                priority = review_priority(self._comparison.rows[row_index], state)
                badge = {"critical": "紧急", "high": "高风险", "medium": "待复核", "normal": "待裁决"}.get(priority.level, "待裁决")
            except Exception:
                badge = "待裁决"
        else:
            badge = "待裁决"
        if not history_mode and row_index in getattr(self, "_manual_decision_drafts", {}):
            badge = "未确认草稿"

        page_label = f"第 {row_index + 1} 句"
        column_label = ""
        row = None
        if self._comparison is not None and row_index < len(self._comparison.rows):
            row = self._comparison.rows[row_index]
            page = int(getattr(row, "page", 0) or 0)
            if page > 0:
                page_label = f"p{page:03d}"
            column_ids = tuple(str(value) for value in (getattr(row, "column_ids", ()) or ()) if str(value))
            if len(column_ids) == 1:
                token = column_ids[0].replace("_", ":").split(":")[-1].lower()
                if token.startswith("c") and token[1:].isdigit():
                    column_label = f"列{int(token[1:])}"
                else:
                    column_label = token
            elif column_ids:
                column_label = f"{len(column_ids)} 列"

        candidates = list(getattr(state, "candidates", ()) or ())
        unique_texts = []
        for candidate in candidates:
            value = " ".join(str(getattr(candidate, "text", "") or "").replace("\r", " ").replace("\n", " ").split())
            if value and value not in unique_texts:
                unique_texts.append(value)
        preview = " / ".join(value[:12] + ("…" if len(value) > 12 else "") for value in unique_texts[:2])
        if not preview:
            preview = self._queue_preview_text(state) or "—"
        where = f"{page_label} · {column_label}" if column_label else page_label
        return f"{where}    {badge}\n{preview}  ·  {max(1, len(unique_texts))} 个候选"


    def _decision_queue_tooltip(self, row_index: int) -> str:
        if not 0 <= int(row_index) < len(self._fusion_states):
            return ""
        row_index = int(row_index)
        state = self._fusion_states[row_index]
        if bool(getattr(self, "_show_resolved_history", False)):
            suffix = self._decision_history_label(state) or "已裁决"
        elif (
            getattr(self, "_active_review_check", None) is not None
            and self._active_review_check.isChecked()
            and self._comparison is not None
        ):
            try:
                from engine.ocr_review_priority import review_priority
                priority = review_priority(self._comparison.rows[row_index], state)
                suffix = "风险优先 · " + ("、".join(priority.reasons) if priority.reasons else "普通分歧")
            except Exception:
                suffix = "点击定位"
        else:
            suffix = "点击定位"
        return f"第 {row_index + 1} 句 · {suffix}"


    def _decision_queue_scope_changed(self, _index: int = -1) -> None:
        """Synchronize the visible queue scope with the existing backend toggles."""
        if bool(getattr(self, "_syncing_queue_scope", False)):
            return
        combo = getattr(self, "_decision_queue_scope", None)
        scope = str(combo.currentData() or "pending") if combo is not None else "pending"
        self._syncing_queue_scope = True
        try:
            history = scope == "history"
            risk = scope == "risk"
            if getattr(self, "_resolved_history_check", None) is not None:
                self._resolved_history_check.setChecked(history)
            if getattr(self, "_active_review_check", None) is not None:
                self._active_review_check.setChecked(risk)
        finally:
            self._syncing_queue_scope = False
        self._refresh_decision_queue(force=True)

    def _decision_queue_search_changed(self, _text: str = "") -> None:
        self._decision_queue_signature = ()
        self._refresh_decision_queue(force=True)

    def _decision_queue_search_blob(self, row_index: int) -> str:
        """Cheap searchable text for the virtual queue; never builds tooltips."""
        if not 0 <= int(row_index) < len(self._fusion_states):
            return ""
        index = int(row_index)
        state = self._fusion_states[index]
        fields = [str(index + 1)]
        if self._comparison is not None and index < len(self._comparison.rows):
            row = self._comparison.rows[index]
            page = int(getattr(row, "page", 0) or 0)
            if page > 0:
                fields.extend((f"p{page:03d}", f"p{page:05d}", str(page)))
            fields.extend(str(value) for value in (getattr(row, "column_ids", ()) or ()))
            fields.extend(str(value or "") for value in (getattr(row, "texts", ()) or ()))
        for candidate in (getattr(state, "candidates", ()) or ()):
            fields.append(str(getattr(candidate, "text", "") or ""))
            fields.append(str(getattr(candidate, "display_label", "") or ""))
        draft = getattr(self, "_manual_decision_drafts", {}).get(index)
        if draft is not None:
            fields.append("未确认草稿")
            fields.append(str(getattr(self, "_manual_decision_draft_sources", {}).get(index, "") or ""))
            fields.append(str(draft or ""))
        return " ".join(fields).casefold()

    def _row_is_threeway_disagreement(self, row_index: int) -> bool:
        if self._comparison is None or not 0 <= int(row_index) < len(self._comparison.rows):
            return False
        row = self._comparison.rows[int(row_index)]
        seeded = set(getattr(row, "consensus_seeded_models", ()) or ())
        values = {
            str(value or "").strip()
            for index, value in enumerate(getattr(row, "texts", ()) or ())
            if index not in seeded and str(value or "").strip()
        }
        return len(values) >= 3

    def _row_has_broken_candidate(self, row_index: int) -> bool:
        if self._comparison is None or not 0 <= int(row_index) < len(self._comparison.rows):
            return False
        texts = tuple(str(value or "") for value in (getattr(self._comparison.rows[int(row_index)], "texts", ()) or ()))
        return any((not value.strip()) or ("□" in value) or ("�" in value) for value in texts)

    def _refresh_decision_queue_stats(self) -> None:
        label = getattr(self, "_decision_queue_stats", None)
        if label is None:
            return
        unresolved = tuple(index for index, state in enumerate(self._fusion_states) if state.unresolved)
        threeway = sum(1 for index in unresolved if self._row_is_threeway_disagreement(index))
        broken = sum(1 for index in unresolved if self._row_has_broken_candidate(index))
        resolved = len(self._resolved_history_rows())
        drafts = sum(1 for index in unresolved if index in getattr(self, "_manual_decision_drafts", {}))
        draft_note = f" · 草稿 {drafts}" if drafts else ""
        label.setText(f"待判 {len(unresolved)} · 三方 {threeway} · 空/占位 {broken}{draft_note} · 已裁决 {resolved}")

    def _refresh_compare_overview_strip(self) -> None:
        strip = getattr(self, "_compare_sentence_strip", None)
        if strip is None:
            return
        explicit_origins = {
            "human_ocr_compare", "human_image_review", "human_manual_edit",
            "restored_human", "external_ai_package", "ai_adjudication_result",
            "ai_visual_batch_adjudication", "ai_gpt_grade_adjudication",
            "ai_overlay", "local_targeted_retry_majority_adjudication",
        }
        states = []
        for state in self._fusion_states:
            if state.unresolved:
                states.append("judge")
            elif state.selected_index is not None:
                states.append("changed" if str(getattr(state, "selection_origin", "") or "") in explicit_origins else "reviewed")
            else:
                states.append("pending")
        strip.set_states(states, self._current_row_index)

    def _refresh_decision_queue(self, *, force: bool = False):
        if not hasattr(self, "_decision_queue") or self._decision_queue_model is None:
            return
        history_mode = bool(getattr(self, "_show_resolved_history", False))
        rows = self._resolved_history_rows() if history_mode else self._decision_navigation_rows()
        scope_combo = getattr(self, "_decision_queue_scope", None)
        visible_scope = str(scope_combo.currentData() or "pending") if scope_combo is not None else "pending"
        if not history_mode and visible_scope == "threeway":
            rows = tuple(row for row in rows if self._row_is_threeway_disagreement(row))
        elif not history_mode and visible_scope == "broken":
            rows = tuple(row for row in rows if self._row_has_broken_candidate(row))
        elif not history_mode and visible_scope in {"numeric", "rejection"}:
            from ui.ocr.review_filters import has_numeric_date_disagreement, has_rejection_evidence
            if visible_scope == "numeric":
                rows = tuple(i for i in rows if has_numeric_date_disagreement(self._comparison.rows[i]))
            else:
                rows = tuple(i for i in rows if has_rejection_evidence(self._comparison.rows[i], self._fusion_states[i]))
        query_widget = getattr(self, "_decision_queue_search", None)
        query = str(query_widget.text() if query_widget is not None else "").strip().casefold()
        if query:
            rows = tuple(row for row in rows if query in self._decision_queue_search_blob(row))
        active_priority = bool(
            not history_mode
            and getattr(self, "_active_review_check", None) is not None
            and self._active_review_check.isChecked()
        )
        mode_key = (
            "history" if history_mode else "pending",
            str(getattr(self, "_resolved_history_group", "all") or "all") if history_mode else "",
            "priority" if active_priority else "source_order",
        )
        self._set_decision_queue_count(len(rows))
        scope_combo = getattr(self, "_decision_queue_scope", None)
        if scope_combo is not None and not bool(getattr(self, "_syncing_queue_scope", False)):
            current_scope = str(scope_combo.currentData() or "pending")
            wanted = "history" if history_mode else ("risk" if active_priority else (current_scope if current_scope in {"threeway", "broken", "numeric", "rejection"} else "pending"))
            pos = scope_combo.findData(wanted)
            if pos >= 0 and scope_combo.currentIndex() != pos:
                self._syncing_queue_scope = True
                try:
                    scope_combo.setCurrentIndex(pos)
                finally:
                    self._syncing_queue_scope = False
        # Qt's item model makes a full row reset cheap and lazy.  Single-row
        # adjudication normally never reaches this branch because the resolved
        # row is removed incrementally by _remove_decision_queue_rows().
        if force or mode_key != self._decision_queue_signature or self._decision_queue_model.rows != tuple(rows):
            self._syncing_decision_queue = True
            try:
                self._decision_queue_model.set_rows(rows)
            finally:
                self._syncing_decision_queue = False
            self._decision_queue_signature = mode_key
        self._select_current_queue_item()
        if not history_mode:
            self._publish_disagreement_queue_order(rows)
        self._refresh_compare_overview_strip()
        self._refresh_decision_queue_stats()


    def _set_decision_queue_count(self, count: int) -> None:
        self._decision_queue_count.setText(str(count))
        title = "已裁决历史" if self._show_resolved_history else "分歧队列"
        self._decision_queue_title.setText(f"{title} · {count}")

    def _remove_decision_queue_rows(self, row_indices) -> int:
        if self._decision_queue_model is None or self._show_resolved_history:
            return 0
        removed = self._decision_queue_model.remove_row_indices(row_indices)
        if removed:
            self._set_decision_queue_count(self._decision_queue_model.rowCount())
            self._publish_disagreement_queue_order(self._decision_queue_model.rows)
        return removed


    def _select_current_queue_item(self):
        if (
            not hasattr(self, "_decision_queue")
            or self._syncing_decision_queue
            or self._decision_queue_model is None
        ):
            return
        model_index = self._decision_queue_model.model_index_for_row(self._current_row())
        self._syncing_decision_queue = True
        try:
            selection = self._decision_queue.selectionModel()
            if selection is not None:
                selection.clearSelection()
            if model_index.isValid():
                self._decision_queue.setCurrentIndex(model_index)
                self._decision_queue.scrollTo(
                    model_index, QAbstractItemView.ScrollHint.PositionAtCenter
                )
        finally:
            self._syncing_decision_queue = False


    def _decision_queue_item_clicked(self, model_index):
        if self._syncing_decision_queue or model_index is None or self._decision_queue_model is None:
            return
        try:
            row_index = int(self._decision_queue_model.data(model_index, Qt.UserRole))
        except (TypeError, ValueError, OverflowError):
            return
        self._select_row(row_index)


    @staticmethod
    def _editor_lines(editor: QPlainTextEdit) -> list[str]:
        return editor.toPlainText().replace("\r\n", "\n").replace("\r", "\n").split("\n")


    @staticmethod
    def _line_text(editor: QPlainTextEdit, row: int) -> str:
        block = editor.document().findBlockByNumber(row)
        return block.text() if block.isValid() else ""


    @staticmethod
    def _split_source_lines(text: str) -> list[str]:
        return str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")


    def _invalidate_highlight_cache(self) -> None:
        self._highlight_source_revision += 1
        self._highlight_mask_cache.clear()
        self._last_highlight_signature = None


    def _set_full_source_texts(self, texts) -> None:
        values = [str(value or "") for value in (texts or [])]
        self._full_source_texts = values
        self._full_source_lines = [self._split_source_lines(value) for value in values]
        self._invalidate_highlight_cache()


    def _set_full_source_text(self, model_index: int, text: str) -> None:
        index = max(0, int(model_index))
        while len(self._full_source_texts) <= index:
            self._full_source_texts.append("")
            self._full_source_lines.append([""])
        value = str(text or "")
        if self._full_source_texts[index] == value:
            return
        self._full_source_texts[index] = value
        self._full_source_lines[index] = self._split_source_lines(value)
        self._invalidate_highlight_cache()


    def _sync_full_source_cache_from_editors(self) -> None:
        """Persist full editor text before entering the one-card preview mode."""
        if self._single_card_enabled or self._loading_text:
            return
        count = len(self._documents)
        self._set_full_source_texts([
            self._source_editors[index].toPlainText()
            for index in range(min(count, len(self._source_editors)))
        ])


    def _source_text(self, model_index: int) -> str:
        if 0 <= model_index < len(self._full_source_texts):
            return str(self._full_source_texts[model_index] or "")
        if 0 <= model_index < len(self._source_editors):
            return self._source_editors[model_index].toPlainText()
        return ""


    def _source_line_text(self, model_index: int, row: int) -> str:
        if 0 <= model_index < len(self._full_source_lines):
            lines = self._full_source_lines[model_index]
        else:
            lines = self._split_source_lines(self._source_text(model_index))
        return lines[row] if 0 <= row < len(lines) else ""


    def _source_line_count(self, model_index: int) -> int:
        if 0 <= model_index < len(self._full_source_lines):
            return len(self._full_source_lines[model_index])
        return len(self._split_source_lines(self._source_text(model_index)))


    def _set_source_labels_for_mode(self) -> None:
        for index in range(min(len(self._documents), len(self._source_labels))):
            label = self._labels[index] if index < len(self._labels) else f"模型{index + 1}"
            suffix = "（结构底稿）" if index == 0 else "（文字候选）"
            if self._single_card_enabled:
                suffix = "（当前句只读）"
            self._source_labels[index].setText(f"模型{index + 1} · {label} {suffix}")


    def _update_single_card_source_preview(self, row: int, *, force: bool = False) -> None:
        if not self._single_card_enabled or self._comparison is None:
            return
        row = max(0, min(int(row), max(0, len(self._comparison.rows) - 1)))
        if not force and getattr(self, "_single_card_preview_row", -1) == row:
            return
        self._single_card_preview_row = row
        self._loading_text = True
        try:
            for index, editor in enumerate(self._source_editors[:len(self._documents)]):
                editor.setUpdatesEnabled(False)
                try:
                    editor.setReadOnly(True)
                    editor.setPlainText(self._source_line_text(index, row))
                    editor.moveCursor(QTextCursor.Start)
                finally:
                    editor.setUpdatesEnabled(True)
        finally:
            self._loading_text = False
        self._set_source_labels_for_mode()


    def _restore_full_source_editors(self) -> None:
        self._single_card_preview_row = -1
        self._loading_text = True
        try:
            for index, editor in enumerate(self._source_editors[:len(self._documents)]):
                editor.setUpdatesEnabled(False)
                try:
                    editor.setReadOnly(False)
                    editor.setPlainText(self._source_text(index))
                    block = editor.document().findBlockByNumber(self._current_row())
                    if block.isValid():
                        editor.setTextCursor(QTextCursor(block))
                finally:
                    editor.setUpdatesEnabled(True)
        finally:
            self._loading_text = False
        self._set_source_labels_for_mode()


    @staticmethod
    def _single_document_preview_text(doc: UnifiedDocument) -> str:
        lines = []
        for block in doc.text_blocks():
            if isinstance(block.metadata, dict) and block.metadata.get("consumed"):
                continue
            lines.append(str(block.text or ""))
        return "\n".join(lines)


    def _clear_fusion_widgets(self, *, dispose: bool = True):
        mounted = getattr(self, "_mounted_reference_row", None)
        if mounted is not None:
            mounted._reference_preview.hide()
            self._proof_reference_layout.removeWidget(mounted._reference_preview)
            mounted._reference_preview.setParent(mounted)
            mounted._body_layout.insertWidget(0, mounted._reference_preview)
            self._mounted_reference_row = None
        active = dict(self._fusion_widgets)
        for widget in active.values():
            cancel = getattr(widget, "cancel_pending_reference_load", None)
            if callable(cancel):
                cancel()
        while self._fusion_layout.count() > 1:
            item = self._fusion_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
        self._fusion_widgets = {}
        self._fusion_window_indices = ()
        if dispose:
            for widget in active.values():
                widget.deleteLater()
            for widget in self._fusion_widget_cache.values():
                widget.deleteLater()
            self._fusion_widget_cache.clear()
            return
        for row_index, widget in active.items():
            self._fusion_widget_cache[row_index] = widget
            self._fusion_widget_cache.move_to_end(row_index)
        while len(self._fusion_widget_cache) > self._fusion_widget_cache_limit:
            _old_row, old_widget = self._fusion_widget_cache.popitem(last=False)
            old_widget.deleteLater()


    def _obtain_fusion_widget(self, row_index: int, state) -> _FusionDecisionRow:
        widget = self._fusion_widget_cache.pop(int(row_index), None)
        if widget is not None and not widget.is_compatible_with(state, self._labels):
            # Never reuse a row whose check box is bound to an old decision
            # object or an older candidate list.  That stale-widget bug could
            # show “✓ 选择” while export still saw the row as unresolved.
            widget.hide()
            widget.deleteLater()
            widget = None
        if widget is None:
            widget = _FusionDecisionRow(
                row_index,
                [candidate.text for candidate in state.candidates],
                self._labels,
                self._fusion_content,
                preferred_model_index=state.preferred_model_index,
                decision_state=state,
            )
            widget.focused.connect(lambda index, self=self: self._select_row(index))
            if hasattr(self, "_history_service"):
                widget.about_to_resolve.connect(self._history_service.prepare_resolution)
                widget.about_to_reopen.connect(self._history_service.prepare_reopen)
            # Publish selected-candidate edits without rebuilding the editor
            # under the user's cursor or advancing to another sentence.
            widget.manual_text_changed.connect(self._publish_fusion_decision)
            widget.draft_requested.connect(self._stage_manual_candidate)
            widget.resolved.connect(self._fusion_row_resolved)
            widget.reopened.connect(self._fusion_row_reopened)
            # Async single-crop loads must not surface over the active full-page
            # navigator after a sentence switch.
            widget.reference_ready.connect(lambda _key, _path: QTimer.singleShot(0, self._sync_page_column_visibility))
            if hasattr(self, "_history_service"):
                widget.resolved.connect(self._history_service.commit_resolution)
                widget.reopened.connect(self._history_service.commit_reopen)
        else:
            widget.sync_from_state()
        show_reference = bool(self._single_card_enabled and getattr(self, "_review_mode", "decision") != "full")
        widget.set_reference_visible(show_reference)
        if show_reference and row_index == int(getattr(self, "_current_row_index", -1)):
            viewport = self._fusion_scroll.viewport()
            widget.set_reference_target_height(max(380, viewport.height() - 26))
        else:
            widget.setMinimumHeight(0)
        if show_reference and self._comparison is not None and 0 <= row_index < len(self._comparison.rows):
            provider = getattr(self, "_recovery_page_image_provider", None)
            try:
                page_images = tuple(provider() or ()) if callable(provider) else ()
            except Exception:
                page_images = ()
            reference_doc = getattr(self, "_reference_doc", None) or self._primary_doc
            widget.set_reference_source(reference_doc, self._comparison.rows[row_index], page_images)
        # Keep the chosen UI reading size when a virtual candidate row is rebuilt.
        chosen_font = int(getattr(getattr(self, '_review_font_size_combo', None), 'currentData', lambda: 16)() or 16)
        for card in getattr(widget, '_cards', ()):
            card.editor.setStyleSheet(re_sub_font_size(card.editor.styleSheet(), chosen_font))
            card._fit_editor_height()
        widget.set_review_only_candidates(self._review_only_enabled)
        widget.set_history_mode(bool(getattr(self, "_show_resolved_history", False)))
        locked = bool(self._comparison is not None and len(self._documents) >= 2
                      and not self._comparison.rows[row_index].is_conflict)
        widget.set_consensus_locked(locked)
        host = getattr(self, "_proof_reference_host", None)
        if host is not None:
            host.setVisible(show_reference)
            if show_reference:
                widget._body_layout.removeWidget(widget._reference_preview)
                # The crop host has a bounded width; without explicit
                # alignment Qt leaves it at the left of the evidence panel.
                # Center the *whole crop image container* horizontally while
                # retaining its expanding vertical space and fit-to-view rule.
                self._proof_reference_layout.addWidget(
                    widget._reference_preview, 1, Qt.AlignHCenter
                )
                widget.set_reference_visible(True)
                self._mounted_reference_row = widget
                self._sync_page_column_visibility()
            else:
                # Full-text mode is for comparing complete OCR documents; its
                # per-sentence source crop would only consume horizontal space.
                widget._reference_preview.hide()
        widget.show()
        return widget


    def _rebuild_fusion_rows(self, *, auto_choose: bool):
        getattr(self, "_manual_decision_draft_candidates", {}).clear()
        from engine.ocr_compare_view_model import build_fusion_states
        if hasattr(self, "_history_service"):
            self._history_service.clear()
        self._clear_fusion_widgets()
        if self._comparison is None:
            self._fusion_states = []
            return
        # The comparison rows already contain exactly the text loaded into the
        # source editors.  Reading every QTextBlock back here would add another
        # O(rows × models) GUI-thread pass for no benefit.
        self._fusion_states = build_fusion_states(
            self._comparison.rows,
            auto_choose=auto_choose,
        )
        self._reapply_image_review_overrides()
        self._render_fusion_window(self._current_row_index, force=True)
        self._refresh_decision_queue(force=True)
        self._update_unresolved_summary()


    def _render_fusion_window(self, current_row: int, *, force: bool = False):
        if self._comparison is None or not self._fusion_states:
            self._clear_fusion_widgets()
            self._virtual_hint.setText("")
            return
        from engine.ocr_compare_view_model import windowed_row_indices
        full_mode = getattr(self, "_review_mode", "decision") == "full"
        history_mode = bool(getattr(self, "_show_resolved_history", False))
        if history_mode:
            eligible_rows = list(self._resolved_history_rows())
            if not eligible_rows:
                self._clear_fusion_widgets(dispose=False)
                self._fusion_window_indices = ()
                self._virtual_hint.setText("当前筛选没有已裁决句")
                return
            current_row = int(current_row)
            if current_row not in eligible_rows:
                current_row = eligible_rows[0]
            if full_mode or self._single_card_enabled:
                indices = (current_row,)
            else:
                position = eligible_rows.index(current_row)
                radius = max(1, self._fusion_window_size // 2)
                start_at = max(0, position - radius)
                end_at = min(len(eligible_rows), start_at + self._fusion_window_size)
                start_at = max(0, end_at - self._fusion_window_size)
                indices = tuple(eligible_rows[start_at:end_at])
            eligible = len(eligible_rows)
        elif full_mode:
            # The 924-style full-text workspace keeps the complete model texts
            # above, while the lower-right pane follows the selected conflict
            # and shows only that row's per-model candidates.
            current_row = max(0, min(int(current_row), len(self._fusion_states) - 1))
            indices = (current_row,)
            eligible = sum(1 for state in self._fusion_states if state.unresolved)
        elif self._single_card_enabled:
            current_row = max(0, min(int(current_row), len(self._fusion_states) - 1))
            indices = (current_row,)
            eligible = sum(1 for state in self._fusion_states if (state.unresolved if self._review_only_enabled else True))
        else:
            indices = tuple(windowed_row_indices(
                self._fusion_states,
                current_row,
                review_only=self._review_only_enabled,
                window_size=self._fusion_window_size,
            ))
            eligible = sum(1 for state in self._fusion_states if (state.unresolved if self._review_only_enabled else True))
        if not force and indices == self._fusion_window_indices:
            viewport_height = self._fusion_scroll.viewport().height() - 26
            for visible_index, visible_widget in self._fusion_widgets.items():
                visible_widget.set_reference_target_height(
                    viewport_height if visible_index == int(self._current_row_index) else 0
                )
            return
        self._clear_fusion_widgets(dispose=False)
        self._fusion_window_indices = indices
        for row_index in indices:
            state = self._fusion_states[row_index]
            widget = self._obtain_fusion_widget(row_index, state)
            self._fusion_layout.insertWidget(self._fusion_layout.count() - 1, widget, 1 if len(indices) == 1 else 0)
            self._fusion_widgets[row_index] = widget
        self._fusion_layout.setStretch(self._fusion_layout.count() - 1, 0 if len(indices) == 1 else 1)
        total = len(self._fusion_states)
        if history_mode:
            self._virtual_hint.setText(
                f"裁决历史 {eligible} 句 · 当前 {indices[0] + 1}/{total}" if indices else "当前筛选没有已裁决句"
            )
        elif indices and full_mode:
            self._virtual_hint.setText(f"全文 + 当前分歧 · 第 {indices[0] + 1}/{total} 句")
        elif indices and self._single_card_enabled:
            self._virtual_hint.setText(f"单框逐句 · 当前 {indices[0] + 1}/{total} 句")
        elif indices:
            self._virtual_hint.setText(f"按需显示 {len(indices)}/{eligible} 句 · 全部 {total} 句")
        elif self._review_only_enabled:
            self._virtual_hint.setText(f"待判断 0 句 · 全部 {total} 句")
        else:
            self._virtual_hint.setText(f"全部 {total} 句")


    def clear(self, *, preserve_available_single: bool = True):
        if hasattr(self, "_batch_service"):
            self._batch_service.invalidate_restore()
        if hasattr(self, "_history_service"):
            self._history_service.clear()
        self._result_load_generation += 1
        self._ai_import_generation.invalidate()
        self._ai_import_signal_refs.clear()
        self._pending_ai_import_apply = None
        self._ai_import_busy = False
        # Source-correction export/import/restore workers may still be finishing
        # in background.  A clear, book switch, or mode replacement makes every
        # prior callback stale so old-book decisions can never land in the new
        # OCR workspace.  The worker may finish naturally; GenerationGuard drops it.
        self._source_correction_generation.invalidate()
        self._source_correction_signal_refs.clear()
        self._source_correction_busy = False
        self._source_correction_lock_workspace = False
        if hasattr(self, "_source_correction_progress"):
            self._source_correction_progress.setVisible(False)
        if hasattr(self, "_restore_source_session_btn"):
            self._restore_source_session_btn.setEnabled(True)
        self._full_source_texts = []
        self._full_source_lines = []
        self._single_card_preview_row = -1
        if hasattr(self, "_source_area"):
            self._source_area.setEnabled(True)
        if hasattr(self, "_result_panel"):
            self._result_panel.setEnabled(True)
        self._mode = "empty"
        self._single_doc = None
        self._single_original_doc = None
        self._loaded_single_generation = -1
        self._documents = []
        self._labels = []
        self._comparison = None
        self._primary_doc = None
        self._reference_doc = None
        self._initial_payload = None
        # A true clear/new-book boundary must never retain Ruby annotations
        # from the previous multi-model session. Temporary multi -> single
        # switching saves/restores this overlay explicitly in _capture_multi_state.
        self._ruby_overlay_doc = None
        self._fusion_states = []
        self._full_only_enabled = False
        self._full_overview_multimodel = False
        self._full_overview_layout = "boxes"
        if hasattr(self, "_full_layout_bar"):
            self._full_layout_bar.setVisible(False)
        if hasattr(self, "_full_only_refresh_timer"):
            self._full_only_refresh_timer.stop()
        if hasattr(self, "_full_only_check"):
            self._full_only_check.blockSignals(True)
            self._full_only_check.setChecked(False)
            self._full_only_check.blockSignals(False)
        if hasattr(self, "_full_overview_panel"):
            self._full_overview_panel.setVisible(False)
            self._main_splitter.setVisible(True)
            self._full_comparison_table.set_comparison(None, (), ())
        self._show_resolved_history = False
        self._resolved_history_group = "all"
        if hasattr(self, "_resolved_history_check"):
            self._resolved_history_check.blockSignals(True)
            self._resolved_history_check.setChecked(False)
            self._resolved_history_check.blockSignals(False)
        if hasattr(self, "_resolved_history_filter"):
            self._resolved_history_filter.blockSignals(True)
            self._resolved_history_filter.setCurrentIndex(0)
            self._resolved_history_filter.setVisible(False)
            self._resolved_history_filter.setEnabled(False)
            self._resolved_history_filter.blockSignals(False)
        if hasattr(self, "_review_only_check"):
            self._review_only_check.setEnabled(True)
        if hasattr(self, "_prev_group_btn"):
            self._prev_group_btn.setText("← 上一分歧")
        if hasattr(self, "_next_group_btn"):
            self._next_group_btn.setText("下一分歧 →")
        self._image_review_overrides = {}
        self._manual_headings = []
        from ui.ocr.manual_chapter_dialog import sync_controls
        sync_controls(self, False)
        self._page_nav_index = None
        self._page_nav_index_key = None
        self._page_nav_last_row = -1
        self._page_nav_forced_page = 0
        self._page_nav_current_page = 0
        if hasattr(self, '_page_nav_view'):
            self._page_nav_view.set_page('')
        self._canonical_source_decisions = {}
        self._source_correction_import_history = []
        self._source_correction_imported_package_ids = set()
        self._targeted_retry_local_report = None
        self._loading_text = True
        try:
            for index, editor in enumerate(self._source_editors):
                editor.setUpdatesEnabled(False)
                try:
                    editor.clear()
                    editor.setExtraSelections([])
                finally:
                    editor.setUpdatesEnabled(True)
                self._source_labels[index].setText(f"模型{index + 1} · 未载入")
                self._source_editors[index].setReadOnly(False)
                self._source_panels[index].setVisible(False)
                self._choose_buttons[index].setVisible(False)
                self._choose_buttons[index].setEnabled(False)
        finally:
            self._loading_text = False
        self._clear_fusion_widgets()
        self._decision_queue_signature = ()
        if hasattr(self, "_decision_queue"):
            # QListView has no clear(); clear its model and selection instead.
            # This is also O(1)-ish model reset rather than rebuilding thousands
            # of QListWidget items from the pre-virtualized implementation.
            if self._decision_queue_model is not None:
                self._decision_queue_model.set_rows(())
            selection = self._decision_queue.selectionModel()
            if selection is not None:
                selection.clearSelection()
                selection.clearCurrentIndex()
            self._decision_queue.setCurrentIndex(QModelIndex())
            self._set_decision_queue_count(0)
            self._refresh_decision_queue_stats()
        self._virtual_hint.setText("")
        self._source_area.setVisible(False)
        self._workspace_title.setText("OCR 对比 · 结果收件箱")
        self._summary.setText(
            "单模型 OCR 完成后请手动点击“从 OCR 识别载入”；多模型 OCR 完成后会自动载入。"
        )
        self._choose_label.setVisible(True)
        self._row_state.setVisible(True)
        self._result_panel.setVisible(True)
        self._result_title.setText("逐句裁决 · 当前候选")
        self._apply_btn.setText("✓ 应用融合稿")
        self._row_state.setText("当前句：—")
        self._detail.setText("当前句：—")
        if hasattr(self, "_source_correction_state"):
            self._source_correction_state.setText("尚未导入逐源纠错")
        self._auto_btn.setEnabled(False)
        self._sync_review_mode_controls()
        self._realign_btn.setEnabled(False)
        self._restore_btn.setEnabled(False)
        self._unicode_normalize_btn.setEnabled(False)
        self._export_texts_btn.setEnabled(False)
        self._single_export_btn.setEnabled(False)
        self._export_ai_package_btn.setEnabled(False)
        self._export_source_correction_btn.setEnabled(False)
        self._import_source_correction_btn.setEnabled(False)
        self._export_fusion_skeleton_btn.setEnabled(False)
        self._export_ai_repair_epub_btn.setEnabled(False)
        self._import_ai_repair_result_btn.setEnabled(False)
        self._ai_adjudicate_btn.setEnabled(False)
        self._import_ai_package_btn.setEnabled(False)
        self._apply_btn.setEnabled(False)
        if hasattr(self, "_next_sentence_btn"):
            self._next_sentence_btn.setEnabled(False)
        for button in self._choose_buttons:
            button.setEnabled(False)
        if not preserve_available_single:
            self._available_single_doc = None
            self._available_single_label = ""
            self._available_single_generation = 0
        self._refresh_single_source_controls()


    def reset_for_new_book(self):
        self._suspended_multi_state = None
        self._reference_path = ""
        self._last_source_correction_report = None
        self._source_correction_export_report = None
        self._canonical_source_decisions = {}
        self._source_correction_import_history = []
        self._source_correction_imported_package_ids = set()
        self.clear(preserve_available_single=False)


    def shutdown_cleanup(self) -> None:
        """Cancel late GUI callbacks when the OCR tab or parent window closes.

        Safe to call twice: MainWindow performs workspace cleanup as well, while
        the standalone OCR tab can also be closed by a test or embedding host.
        Qt timer callbacks must not repaint disposed full-book editors after an
        async import/export. No model documents or committed decisions are changed.
        """
        self._result_load_generation += 1
        self._ai_import_generation.invalidate()
        self._ai_import_signal_refs.clear()
        self._source_correction_generation.invalidate()
        self._source_correction_signal_refs.clear()
        self._source_correction_busy = False
        self._source_correction_lock_workspace = False
        self._pending_ai_import_apply = None
        cancel = getattr(self, "_ai_adjudication_cancel_event", None)
        if cancel is not None:
            cancel.set()
        for value in tuple(vars(self).values()):
            if isinstance(value, QTimer):
                value.stop()

    def closeEvent(self, event) -> None:
        """Close the standalone review surface, not just hide its widgets."""
        self.shutdown_cleanup()
        super().closeEvent(event)


    def _current_row(self) -> int:
        return max(0, self._current_row_index)


    def install_keyboard_flow(self) -> None:
        """Diff-editor keyboard flow with explicit draft/final separation.

        Alt+1..9 only stages a candidate into the manual editor.  It never
        resolves the row or navigates away. Ctrl+Alt+1..9 is the deliberate
        fast-path for direct acceptance. The manual draft is confirmed with
        the visible button; Ctrl+Shift+Return confirms and moves to the next conflict.
        """
        self._keyboard_flow_shortcuts = []
        def bind(seq, slot):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
            self._keyboard_flow_shortcuts.append(sc)
        for n in range(1, 10):
            bind(f"Alt+{n}", partial(self._choose_candidate_by_number, n))
            bind(f"Ctrl+Alt+{n}", partial(self._accept_candidate_by_number, n))
        bind("Ctrl+Shift+Return", self._commit_manual_decision_and_next)
        bind("Alt+Down", partial(self._goto_pending_row, True))
        bind("Alt+Up", partial(self._goto_pending_row, False))
        bind("F7", self._jump_next_group)
        bind("Shift+F7", self._jump_previous_group)
        bind("Alt+I", self._request_image_review)

    def _choose_candidate_by_number(self, number: int) -> None:
        """Stage one candidate as manual-edit baseline; do not resolve/navigate."""
        widget = self._fusion_widgets.get(self._current_row())
        if widget is None or getattr(self, "_show_resolved_history", False):
            return
        index = candidate_for_key(number, len(widget._cards))
        if index is None:
            return
        widget.stage_candidate(index)

    def _accept_candidate_by_number(self, number: int) -> None:
        """Explicit fast-path: accept one candidate as final authority."""
        widget = self._fusion_widgets.get(self._current_row())
        if widget is None or getattr(self, "_show_resolved_history", False):
            return
        index = candidate_for_key(number, len(widget._cards))
        if index is None:
            return
        widget.choose(index)

    def _goto_pending_row(self, forward: bool = True) -> None:
        model = getattr(self, "_decision_queue_model", None)
        rows = model.rows if model is not None else ()
        target = step_pending(rows, self._current_row(), forward)
        if target is None:
            if hasattr(self, "_summary"):
                self._summary.setText("已经是最后一个待判断句" if forward else "已经是第一个待判断句")
            return
        self._select_row(target)

    def current_row_index(self) -> int:
        """Return the stable multi-model comparison row currently in view."""
        return self._current_row()


    def select_source_row(self, row_index: int) -> None:
        """Select one stable comparison row from another proofreading view."""
        if self._comparison is None or not self._comparison.rows:
            return
        try:
            target = int(row_index)
        except (TypeError, ValueError, OverflowError):
            return
        target = max(0, min(target, len(self._comparison.rows) - 1))
        if target == self._current_row_index:
            return
        self._select_row(target)


    def _source_cursor_changed(self, source_index: int):
        if self._single_card_enabled:
            return
        if self._loading_text or self._syncing_cursor or self._comparison is None:
            return
        row = self._source_editors[source_index].textCursor().blockNumber()
        self._select_row(row, source_index=source_index)


    def _source_text_changed(self):
        if self._loading_text or self._comparison is None or self._single_card_enabled:
            return
        sender = self.sender()
        if sender in self._source_editors:
            index = self._source_editors.index(sender)
            self._set_full_source_text(index, sender.toPlainText())
        self._sources_dirty = True
        self._highlight_timer.start()
        self._summary.setText(
            "源 OCR 已手动修改。字符红绿会自动刷新；若增删了换行，点击“重新自动对齐”后再裁决或应用。"
        )


    def _select_row(self, row: int, source_index: int | None = None):
        if self._comparison is None or not self._comparison.rows:
            return
        row = max(0, min(row, len(self._comparison.rows) - 1))
        if self._show_resolved_history:
            history_rows = self._resolved_history_rows()
            if not history_rows:
                self._show_no_pending_decisions("当前筛选没有已裁决句")
                return
            if row not in history_rows:
                row = history_rows[0]
        timer = getattr(self, "_manual_decision_commit_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        # Manual text is a per-row draft. Navigating to another row must never
        # silently convert that draft into an authoritative adjudication.
        self._current_row_index = row
        self._active_source_index = source_index
        self._syncing_cursor = True
        self._syncing_scroll = True
        try:
            if self._single_card_enabled:
                self._update_single_card_source_preview(row)
            else:
                editors = self._source_editors[:len(self._documents)]
                if editors:
                    anchor_index = source_index if source_index is not None and 0 <= source_index < len(editors) else 0
                    anchor = editors[anchor_index]
                    block = anchor.document().findBlockByNumber(row)
                    if block.isValid() and anchor.textCursor().blockNumber() != row:
                        anchor.setTextCursor(QTextCursor(block))
                    anchor.ensureCursorVisible()
                    scroll_value = anchor.verticalScrollBar().value()
                    # Keep the three books visually aligned without forcing Qt to
                    # reposition three independent cursors and repaint three full
                    # documents for every navigation click.
                    for index, editor in enumerate(editors):
                        if index != anchor_index and editor.verticalScrollBar().value() != scroll_value:
                            editor.verticalScrollBar().setValue(scroll_value)
        finally:
            self._syncing_scroll = False
            self._syncing_cursor = False

        self._render_fusion_window(row)
        for index, widget in self._fusion_widgets.items():
            widget.set_current(index == row)
        widget = self._fusion_widgets.get(row)
        if widget is not None:
            self._fusion_scroll.ensureWidgetVisible(widget, 0, 70)

        # Character-level painting is intentionally coalesced. Fast repeated
        # next/previous operations now perform one visible-window diff pass.
        self._highlight_timer.start()
        info = self._comparison.rows[row]
        if bool(getattr(info, "is_conflict", False)):
            conflict = "真正分歧"
        elif bool(getattr(info, "provisional_consensus", False)):
            conflict = "两模型共同候选"
        else:
            conflict = "真正一致"
        unresolved = row < len(self._fusion_states) and self._fusion_states[row].unresolved
        state = "待选择" if unresolved else "已确定"
        self._row_state.setText(
            f"当前句：{row + 1}/{len(self._comparison.rows)} · {conflict} · {state}"
        )
        warning = f"；提示：{'、'.join(info.warnings)}" if info.warnings else ""
        self._detail.setText(f"自动分析：{info.reason}{warning}")
        self._detail.setToolTip(self._detail.text())
        if hasattr(self, "_next_sentence_btn"):
            self._next_sentence_btn.setEnabled(row + 1 < len(self._comparison.rows))
        self._select_current_queue_item()
        self._refresh_compare_overview_strip()
        if hasattr(self, "_sync_manual_decision_editor"):
            self._sync_manual_decision_editor()
        self._refresh_page_column_link()
        self.current_row_changed.emit(int(row))


    def _visible_source_rows(self, editors: list[QPlainTextEdit]) -> list[int]:
        if self._comparison is None:
            return []
        row_count = len(self._comparison.rows)
        rows: set[int] = set()
        for editor in editors:
            try:
                first = max(0, editor.firstVisibleBlock().blockNumber())
                line_height = max(12, editor.fontMetrics().height())
                visible_count = max(18, editor.viewport().height() // line_height + 8)
            except Exception:
                first = max(0, self._current_row_index - 24)
                visible_count = 48
            rows.update(range(first, min(row_count, first + visible_count)))
        rows.update(range(
            max(0, self._current_row_index - 4),
            min(row_count, self._current_row_index + 5),
        ))
        return sorted(rows)


    def _refresh_source_highlights(self):
        if not self._workspace_active or self._comparison is None or self._loading_text:
            return
        from engine.multi_ocr_compare import intraline_match_masks

        editors = self._source_editors[:len(self._documents)]
        if not editors:
            return
        if self._single_card_enabled:
            visible_rows = (self._current_row(),)
        else:
            row_count = min(
                [len(self._comparison.rows)]
                + [editor.document().blockCount() for editor in editors]
            )
            visible_rows = tuple(row for row in self._visible_source_rows(editors) if row < row_count)
        signature = (
            bool(self._single_card_enabled), int(self._current_row_index),
            int(self._highlight_source_revision), visible_rows,
        )
        if signature == self._last_highlight_signature:
            return
        selections_by_editor: list[list[QTextEdit.ExtraSelection]] = [[] for _ in editors]

        for source_row in visible_rows:
            texts = tuple(self._source_line_text(index, source_row) for index in range(len(editors)))
            cached = self._highlight_mask_cache.get(source_row)
            if cached is not None and cached[0] == texts:
                masks = cached[1]
            else:
                masks = tuple(tuple(bool(value) for value in mask) for mask in intraline_match_masks(list(texts)))
                self._highlight_mask_cache[source_row] = (texts, masks)
            display_row = 0 if self._single_card_enabled else source_row
            for editor_index, (editor, text, mask) in enumerate(zip(editors, texts, masks)):
                block = editor.document().findBlockByNumber(display_row)
                if not block.isValid() or not text:
                    continue
                block_text = block.text()
                # The single-card preview replaces editor contents while row
                # navigation is in progress. Never apply cached offsets to the
                # previous row (or to text that was edited independently).
                if block_text != text:
                    for target_editor in editors:
                        target_editor.setExtraSelections([])
                    self._last_highlight_signature = None
                    return
                max_block_offset = max(0, block.length() - 1)
                document_max_position = max(0, editor.document().characterCount() - 1)
                start_pos = 0
                while start_pos < len(text):
                    same = bool(mask[start_pos]) if start_pos < len(mask) else False
                    end_pos = start_pos + 1
                    while end_pos < len(text) and (
                        bool(mask[end_pos]) if end_pos < len(mask) else False
                    ) == same:
                        end_pos += 1
                    selection = QTextEdit.ExtraSelection()
                    cursor = QTextCursor(editor.document())
                    start_offset = len(text[:start_pos].encode("utf-16-le")) // 2
                    end_offset = len(text[:end_pos].encode("utf-16-le")) // 2
                    start_position = min(
                        document_max_position, block.position() + start_offset,
                        block.position() + max_block_offset,
                    )
                    end_position = min(
                        document_max_position, block.position() + end_offset,
                        block.position() + max_block_offset,
                    )
                    if end_position <= start_position:
                        start_pos = end_pos
                        continue
                    cursor.setPosition(start_position)
                    cursor.setPosition(end_position, QTextCursor.KeepAnchor)
                    selection.cursor = cursor
                    fmt = QTextCharFormat()
                    fmt.setBackground(QColor("#BDEFC9" if same else "#FFC7C7"))
                    fmt.setForeground(QColor("#14202E"))
                    selection.format = fmt
                    selections_by_editor[editor_index].append(selection)
                    start_pos = end_pos

        if not self._single_card_enabled:
            row_count = min([len(self._comparison.rows)] + [editor.document().blockCount() for editor in editors])
            if 0 <= self._current_row_index < row_count:
                for editor_index, editor in enumerate(editors):
                    if self._active_source_index is not None and editor_index == self._active_source_index:
                        continue
                    block = editor.document().findBlockByNumber(self._current_row_index)
                    if not block.isValid():
                        continue
                    selection = QTextEdit.ExtraSelection()
                    cursor = QTextCursor(block)
                    cursor.select(QTextCursor.BlockUnderCursor)
                    selection.cursor = cursor
                    fmt = QTextCharFormat()
                    fmt.setFontUnderline(True)
                    fmt.setUnderlineColor(QColor("#2F6BFF"))
                    selection.format = fmt
                    selections_by_editor[editor_index].append(selection)

        for editor, selections in zip(editors, selections_by_editor):
            editor.setExtraSelections(selections)
        self._last_highlight_signature = signature


    def _source_scroll_changed(self, source_index: int, value: int):
        if self._single_card_enabled:
            return
        if self._loading_text or self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            for index, editor in enumerate(self._source_editors[:len(self._documents)]):
                if index != source_index:
                    editor.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False
        if self._workspace_active:
            self._highlight_timer.start()


    def set_workspace_active(self, active: bool) -> None:
        active = bool(active)
        if active == self._workspace_active:
            return
        self._workspace_active = active
        if not active:
            self._highlight_timer.stop()
            return
        # Keep the previous highlight signature across hide/show.  It already
        # includes source revision, current row and visible rows, so unchanged
        # text/geometry can skip an expensive QTextEdit ExtraSelection rebuild.
        # Real source edits call _invalidate_highlight_cache(), and a changed
        # viewport naturally changes visible_rows in the signature.
        if self._comparison is not None:
            self._highlight_timer.start()
