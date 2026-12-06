from __future__ import annotations

import queue
import re
import threading
import time
from collections import Counter, OrderedDict
from functools import partial
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFrame, QGridLayout, QScrollArea,
    QLabel, QPushButton, QLineEdit, QProgressBar, QMenu, QDialog, QFileDialog,
    QMessageBox, QInputDialog, QSizePolicy, QRubberBand, QApplication, QProgressDialog,
)
from PySide6.QtCore import Qt, Signal, QTimer, QRect, QPoint, QUrl, QSettings, QEvent
from PySide6.QtGui import QCursor, QDesktopServices, QImage, QImageReader, QImageIOHandler, QPixmap, QKeySequence, QShortcut, QPainter, QPen, QColor

from core.project_workspace import ProjectWorkspaceManager
from ui.flow_layout import FlowLayout
from ui.localized_dialogs import LocalizedFileDialog, ui_message
from ui.responsive import preserve_button_text
from ui.dialogs import show_error_dialog
from utils.clear_manager import ClearManager, create_workspace_clear_button
from ui.common.editor_controls import NoWheelComboBox
from ui.common.signals import WorkerSignals
from ui.common.toast import notify
from ui.pages.import_sources import collect_sources, folder_sources, import_label
from ui.common.styling import (
    BG,
    ACC, ACC_BG, BORDER, CARD, DANGER, INK, MUTED, blend, accent_button, make_separator, wrap_in_card,
)
from ui.pages.preview import PageImagePreviewDialog
from ui.pages.types import PAGE_TYPES, TYPE_COLOR, TYPE_LABEL

class _FolderImportProgress(QProgressDialog):
    """A save transaction cannot be dismissed by Escape or a window close."""
    def reject(self):
        pass

    def closeEvent(self, event):
        event.ignore()


_PAGE_FILTER_LABELS = {"all": "全部", **{key: label for key, label, _ in PAGE_TYPES}}

_STRONG_PAGE_TYPE_PATTERNS = (
    ("cover", re.compile(r"(?:^|[_\-\s])(cover|frontcover|front_cover)(?:$|[_\-\s])", re.I)),
    ("colophon", re.compile(r"(?:^|[_\-\s])(colophon|copyright|okuduke|okuzuke)(?:$|[_\-\s])", re.I)),
    ("toc_page", re.compile(r"(?:^|[_\-\s])(toc|contents|tableofcontents)(?:$|[_\-\s])", re.I)),
    ("title_page", re.compile(r"(?:^|[_\-\s])(title|titlepage|title_page)(?:$|[_\-\s])", re.I)),
    ("afterword", re.compile(r"(?:^|[_\-\s])(afterword|atogaki)(?:$|[_\-\s])", re.I)),
    ("illustration", re.compile(r"(?:^|[_\-\s])(illustration|illus|insert)(?:$|[_\-\s])", re.I)),
)


def _strong_filename_page_type(
    path: str | Path, page_no: int, *, trust_img_marker: bool = False
) -> str | None:
    """Return only page types that are safe to trust without manual confirmation.

    The importer deliberately avoids visual/text-density guessing.  Strong,
    source-authored filename markers are deterministic and survive book-scale
    imports without sending obvious cover/illustration assets into OCR.  Generic
    names and ``*_txt`` pages remain conservative body suggestions.
    """
    source = Path(path)
    stem = source.stem.casefold()
    for page_type, pattern in _STRONG_PAGE_TYPE_PATTERNS:
        if pattern.search(stem):
            return page_type
    # Common page-export convention used by Novel Formatter and several scanners:
    # *_img is an image-only asset while *_txt is an OCR/body page.  The first
    # image-only physical page is the book cover; later image-only pages are
    # illustrations.  This rule is intentionally filename-only, not heuristic.
    if trust_img_marker and re.search(r"(?:^|[_\-])img(?:$|[_\-])", stem):
        return "cover" if int(page_no) == 1 else "illustration"
    return None


def _uses_txt_img_export_convention(paths) -> bool:
    """Trust ``*_img`` only when the same batch also contains ``*_txt`` pages.

    Some scanners append ``img`` to every page filename; treating those as
    illustrations would suppress the entire book from OCR.  Novel Formatter's
    established export convention is mixed ``*_txt`` body pages plus ``*_img``
    image-only assets, so require both markers before promoting ``*_img`` to a
    trusted non-body classification.
    """
    stems = [Path(value).stem.casefold() for value in (paths or [])]
    has_txt = any(re.search(r"(?:^|[_\-])txt(?:$|[_\-])", stem) for stem in stems)
    has_img = any(re.search(r"(?:^|[_\-])img(?:$|[_\-])", stem) for stem in stems)
    return bool(has_txt and has_img)


def _default_import_page_types(paths) -> tuple[dict[int, str], set[int]]:
    """New imports start entirely as body pages; recognition is opt-in.

    The returned suggested set prevents these unreviewed defaults from being
    mistaken for user-confirmed classifications by downstream OCR admission.
    Stored project page state is deliberately not routed through this helper.
    """
    count = len(paths or [])
    return ({page_no: "paragraph" for page_no in range(1, count + 1)},
            set(range(1, count + 1)))


def _propose_filename_page_types(
    paths, current_types: dict[int, str], suggested_pages: set[int]
) -> tuple[dict[int, str], set[int], tuple[int, ...]]:
    """Apply explicitly requested filename tags to unconfirmed pages only.

    Never overwrite an earlier manual tag / restored trusted classification.
    A strong filename classification becomes trusted; generic body pages
    remain suggestions so that OCR will not silently skip them.
    """
    new_types = dict(current_types)
    unconfirmed = set(suggested_pages)
    changed = []
    trust_img = _uses_txt_img_export_convention(paths)
    for page_no, path in enumerate(paths, start=1):
        if page_no not in unconfirmed:
            continue
        proposed = _strong_filename_page_type(
            path, page_no, trust_img_marker=trust_img
        )
        if proposed is None:
            new_types[page_no] = "paragraph"
            continue
        if new_types.get(page_no) != proposed:
            changed.append(page_no)
        new_types[page_no] = proposed
        unconfirmed.discard(page_no)
    # Explicit auto-tag only: terminal, consecutive high-confidence horizontal
    # text pages are preserved as appendix images, never silently deleted.
    # Do not infer a semantic copyright/afterword type from geometry alone.
    from engine.horizontal_page_asset import is_horizontal_text_page
    tail = []
    for page_no in range(len(paths), max(0, len(paths) - 8), -1):
        if page_no not in unconfirmed:
            break
        if not is_horizontal_text_page(paths[page_no - 1]):
            break
        tail.append(page_no)
    # An entirely horizontal book, a standalone horizontal page, or a long
    # horizontal run is not evidence of a terminal asset. Require the directly
    # preceding page to remain a body page with non-horizontal geometry.
    preceding = min(tail) - 1 if tail else 0
    if (preceding > 0 and new_types.get(preceding) == "paragraph"
            and not is_horizontal_text_page(paths[preceding - 1])):
        for page_no in tail:
            if new_types.get(page_no) != "appendix":
                changed.append(page_no)
            new_types[page_no] = "appendix"
            unconfirmed.discard(page_no)
    return new_types, unconfirmed, tuple(changed)


class _PageThumbnailCard(QWidget):
    """Single self-painted page card.

    Older builds created a QWidget + three QLabel children for every page. A
    400-page novel therefore added ~1,600 QWidgets and triggered thousands of
    style/polish events.  This card paints thumbnail, page number, type badge,
    hover and selection itself while preserving the same mouse/context-menu API.
    """

    CARD_W = 148
    CARD_H = 218
    IMAGE_W = 126
    IMAGE_H = 168

    def __init__(self, page_no: int, page_type: str, parent=None):
        super().__init__(parent)
        self._page_no = int(page_no)
        self._page_type = str(page_type or "unknown")
        self._pixmap: QPixmap | None = None
        self._placeholder = f"第 {self._page_no} 页"
        self._selected = False
        self._hover = False
        self.setFixedSize(self.CARD_W, self.CARD_H)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def set_selected(self, selected: bool) -> None:
        selected = bool(selected)
        if selected != self._selected:
            self._selected = selected
            self.update()

    def set_page_type(self, page_type: str) -> None:
        value = str(page_type or "unknown")
        if value != self._page_type:
            self._page_type = value
            self.update()

    # Compatibility with the old QLabel-based async thumbnail loader.
    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: N802
        self._pixmap = pixmap
        self._placeholder = ""
        self.update()

    def setText(self, text: str) -> None:  # noqa: N802
        self._placeholder = str(text or "")
        if self._placeholder:
            self._pixmap = None
        self.update()

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        outer = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor("#B8D1F1" if self._hover else "#D5E4F7"), 1))
        painter.setBrush(QColor("#FAFAFB" if self._hover else CARD))
        painter.drawRoundedRect(outer, 14, 14)

        image_rect = QRect(11, 11, self.IMAGE_W, self.IMAGE_H)
        painter.setPen(QPen(QColor(BORDER), 1))
        painter.setBrush(QColor("#F3EEDF"))
        painter.drawRoundedRect(image_rect, 9, 9)

        if self._pixmap is not None and not self._pixmap.isNull():
            pix = self._pixmap
            x = image_rect.x() + max(0, (image_rect.width() - pix.width()) // 2)
            y = image_rect.y() + max(0, (image_rect.height() - pix.height()) // 2)
            painter.drawPixmap(x, y, pix)
        elif self._placeholder:
            painter.setPen(QColor(MUTED))
            painter.drawText(image_rect.adjusted(5, 5, -5, -5), Qt.AlignmentFlag.AlignCenter, self._placeholder)

        if self._selected:
            painter.setPen(QPen(QColor(ACC), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(image_rect.adjusted(1, 1, -1, -1), 9, 9)

        footer_y = 190
        font = painter.font()
        font.setPointSizeF(max(8.0, font.pointSizeF() - 1.0 if font.pointSizeF() > 0 else 9.0))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(INK))
        painter.drawText(QRect(11, footer_y, 52, 20), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"p{self._page_no:03d}")

        color = TYPE_COLOR.get(self._page_type, "#AAA")
        compact_color = {
            "cover": "#3478F6",
            "illustration": "#7894B8",
            "paragraph": "#17A46B",
        }.get(self._page_type, color)
        label = TYPE_LABEL.get(self._page_type, "?")
        badge_w = min(78, max(32, painter.fontMetrics().horizontalAdvance(label) + 14))
        badge_rect = QRect(self.width() - 11 - badge_w, footer_y + 1, badge_w, 18)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(blend(compact_color, 0.14, "#FFFFFF")))
        painter.drawRoundedRect(badge_rect, 9, 9)
        painter.setPen(QColor(compact_color))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, label)

class _PageThumbnailLabel(QLabel):
    """Paint selection without re-polishing Qt fonts on every mouse click."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._selected = False

    def set_selected(self, selected: bool) -> None:
        selected = bool(selected)
        if selected != self._selected:
            self._selected = selected
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._selected:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor(ACC), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 9, 9)


class PageManagerTab(QWidget):
    pages_loaded = Signal(list)
    types_changed = Signal()   # 页面分类被改动（标注/删除），OCR 页据此刷新参照图
    project_changed = Signal(object)  # persistent project context dict

    def __init__(self, parent=None, *, embed_workspace_controls: bool = True):
        super().__init__(parent)
        self.setAcceptDrops(True)   # 支持把图片 / PDF / 文件夹直接拖进来
        self._embed_workspace_controls = bool(embed_workspace_controls)
        self.page_images: list[Path] = []
        self.page_overrides: dict[int, str] = {}
        # 哪些页的分类还只是"导入时自动给的建议"，用户没有亲自确认过——
        # 跟 page_overrides 分开跟踪，因为下游 OCR 的"跳过识别"逻辑只应该
        # 信任真人确认过的标注，不能被这里图省事打的默认建议误伤（见
        # _finish_load 的详细说明）。
        # All newly imported pages are unconfirmed body suggestions. Only a
        # manual tag or an explicit "更多 → 自动标记页面类型" action can make
        # a strong filename classification trusted and skippable by OCR.
        self._auto_suggested: set[int] = set()
        self.selected_pages: set[int] = set()
        self.thumb_cache: OrderedDict[str, QPixmap] = OrderedDict()
        self._thumb_cache_limit = 192
        # 异步缩略图：解码放后台线程，主线程只做 QPixmap 转换和贴图，
        # 导入几百页高清扫描时不再冻结界面。
        self._thumb_labels: dict[str, QLabel] = {}
        self._page_frames: dict[int, QLabel] = {}
        self._page_type_labels: dict[int, QLabel] = {}
        self._thumb_queue: queue.Queue = queue.Queue(maxsize=32)
        self._thumb_pending: set[str] = set()
        self._thumb_signals = WorkerSignals()
        self._thumb_signals.finished.connect(self._on_thumb_ready)
        self._thumb_thread: threading.Thread | None = None
        self._thumb_closed = False
        self._grid_build_generation = 0
        self._grid_build_complete = True
        self._grid_build_specs = []
        self._grid_build_cursor = 0
        self._grid_build_cols = 1
        self._current_filter = "all"
        # The page-type filter sidebar was removed from the UI. Keep empty
        # compatibility maps so old helper methods remain harmless if called by
        # restored sessions or third-party automation. Page typing itself is
        # still available from the batch tag bar and thumbnail context menu.
        self._filter_btns: dict[str, QPushButton] = {}
        self._filter_counts: dict[str, QLabel] = {}
        self._search_text = ""
        self._last_loaded_raw_inputs: list[str] | None = None
        # Durable PDF provenance is independent from the current rendered/preprocessed
        # page-image list.  A project may replace/delete logical images while the
        # PDF text-layer workspace must still bind those logical pages back to the
        # immutable original PDF physical pages.
        self._original_pdf_sources: list[str] = []
        self._pdf_physical_page_map: dict[int, int] = {}
        self._pending_pdf_source_for_load: str = ""
        self._load_generation = 0
        self._load_signal_refs: dict[int, WorkerSignals] = {}
        self._folder_import_signals: WorkerSignals | None = None
        # Project page-state writes can include hundreds of fingerprints and an
        # artifact-graph update. Serialize them away from the UI thread; if the
        # user makes several edits quickly, keep only the newest full snapshot.
        self._page_state_save_queue: queue.Queue = queue.Queue()
        self._page_state_save_signals = WorkerSignals()
        self._page_state_save_signals.finished.connect(self._on_page_state_save_finished)
        self._page_state_save_thread: threading.Thread | None = None
        self._page_state_save_closed = False
        self._pending_pdf_cache_cleanup: list[str] = []
        # 独立的、非破坏式扫描件优化页面源层。只保存页面列表与分类的
        # 短历史，不修改原图，也不触碰 OCR 适配器、PDF 缓存或正文数据。
        self._scan_history: list[dict] = []
        self._scan_process_generation = 0
        self._scan_signal_refs: dict[int, WorkerSignals] = {}
        self._project_settings = QSettings("NovelFormatter", "NovelFormatter1")
        stored_root = str(self._project_settings.value("workspace/root", "") or "").strip()
        # Temporary GUI verification paths must not become the durable workspace.
        if (any(part.startswith("novel-native-ui-") for part in Path(stored_root).parts)
                or Path(stored_root).name == "recovered-workspace"):
            stored_root = str(Path.home() / "Documents" / "Novel Formatter Workspace")
            self._project_settings.setValue("workspace/root", stored_root)
            self._project_settings.remove("workspace/last_project")
        self.project_manager = ProjectWorkspaceManager(stored_root or None)
        self._project_combo_sync = False
        self._project_restore_in_progress = False
        self._build()

    def _build(self):
        outer_root = wrap_in_card(self)
        surface = QWidget()
        surface_layout = QVBoxLayout(surface)
        surface_layout.setContentsMargins(28, 7, 28, 22)
        surface_layout.setSpacing(0)
        if self._embed_workspace_controls:
            # Legacy standalone use keeps project controls available, but the
            # main application now exposes project management from Workspace.
            surface_layout.addWidget(self._build_project_workspace_bar())

        card = QFrame()
        card.setObjectName("pageManagerCard")
        card.setStyleSheet(
            f"QFrame#pageManagerCard{{background:{CARD};border:1px solid {BORDER};border-radius:16px;}}"
        )
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 18, 20, 14)
        card_layout.setSpacing(10)
        surface_layout.addWidget(card, 1)
        outer_root.addWidget(surface, 1)

        # ── Primary actions + compact type filters ─────────────────────────
        action_row = QHBoxLayout()
        action_row.setSpacing(10)

        import_images = QPushButton("导入文件")
        import_images.setProperty("role", "primary")
        import_images.setToolTip("选择图片或 PDF（可多选）；也可以直接把文件拖进窗口")
        preserve_button_text(import_images)
        import_images.clicked.connect(self._open_files)
        action_row.addWidget(import_images)

        import_pdf = QPushButton("导入文件夹")
        import_pdf.setToolTip("导入文件夹里的全部图片和 PDF（按文件名自然排序）")
        preserve_button_text(import_pdf)
        import_pdf.clicked.connect(self._open_folder)
        action_row.addWidget(import_pdf)

        batch_type = QPushButton("批量改类型")
        preserve_button_text(batch_type)
        batch_menu = QMenu(batch_type)
        for ttype, label, color in PAGE_TYPES:
            action = batch_menu.addAction(label)
            action.triggered.connect(partial(self._batch_tag, ttype))
            # Keep the established palette contract visible in source and use
            # the same stronger tint in the compact type menu.
            bg = blend(color, 0.22, "#F8FAFC")
            edge = blend(color, 0.58, "#F8FAFC")
            # Legacy toolbar contract is intentionally retained as metadata:
            # b.clicked.connect(partial(self._batch_tag, ttype))
            # f"border: 1px solid {edge}"
            # "font-size: 11px; font-weight: 600;"
            action.setProperty("nfTypeBg", bg)
            action.setProperty("nfTypeEdge", edge)
        batch_type.setMenu(batch_menu)
        action_row.addWidget(batch_type)

        delete_btn = QPushButton("删除所选")
        delete_btn.setProperty("role", "danger")
        preserve_button_text(delete_btn)
        delete_btn.clicked.connect(self._delete_selected)
        action_row.addWidget(delete_btn)

        # The reference keeps the primary toolbar deliberately quiet.  All
        # historical actions remain available from the page-card context menu
        # (and the hidden compatibility button) instead of taking permanent
        # horizontal space.
        more_btn = QPushButton("更多")
        more_menu = QMenu(more_btn)
        more_menu.addAction("打开文件夹…", self._open_folder)
        more_menu.addAction("刷新当前来源", self._refresh_current_source)
        more_menu.addSeparator()
        self._page_auto_tag_action = more_menu.addAction(
            "自动标记页面类型", self._auto_tag_page_types
        )
        self._page_auto_tag_action.setToolTip(
            "仅在点击后按文件名标记封面、插图等；保留已确认的人工标记"
        )
        more_menu.addAction("扫描图文混合页（含已标插图）…", self._review_mixed_pages)
        more_menu.addAction("双页截图无损拆分…", self._split_screenshot_pages)
        more_menu.addAction("扫描件优化", self._open_scan_preprocess_dialog)
        self._scan_restore_action = more_menu.addAction("恢复优化前", self._restore_scan_preprocess)
        self._scan_restore_action.setEnabled(False)
        more_menu.addSeparator()
        more_menu.addAction("全选", self._select_all)
        more_menu.addAction("取消选择", self._clear_sel)
        self._page_more_menu = more_menu
        self._page_more_btn = more_btn
        more_btn.setMenu(more_menu)
        more_btn.setText("⋯  更多")
        more_btn.setStyleSheet(
            f"QPushButton{{background:{CARD};color:{ACC};border:1px solid {ACC};border-radius:10px;padding:5px 12px;font-weight:650;}}"
            f"QPushButton:hover{{background:{ACC_BG};}}"
        )
        more_btn.setVisible(True)   # 扫描件优化 / 打开文件夹 / 刷新 / 全选 / 搜索 / 清空页面 都在这个菜单里
        action_row.addWidget(more_btn)

        action_row.addStretch(1)
        filter_row = FlowLayout(hspacing=6, vspacing=6)
        for ttype, label in _PAGE_FILTER_LABELS.items():
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setProperty("pageFilter", True)
            btn.clicked.connect(partial(self._set_filter, ttype))
            self._filter_btns[ttype] = btn
            filter_row.addWidget(btn)
        self._filter_btns["all"].setChecked(True)

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("搜索页名…")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.setMaximumWidth(190)
        self._search_edit.textChanged.connect(self._on_search_changed)
        self._search_edit.setVisible(False)
        action_row.addWidget(self._search_edit)
        card_layout.addLayout(action_row)
        card_layout.addLayout(filter_row)

        def _show_page_search():
            self._search_edit.setVisible(True)
            self._search_edit.setFocus(Qt.ShortcutFocusReason)
            self._search_edit.selectAll()

        self._page_search_action = more_menu.addAction("搜索页名…", _show_page_search)
        self._page_search_shortcut = QShortcut(QKeySequence.Find, self)
        self._page_search_shortcut.activated.connect(_show_page_search)
        card.setContextMenuPolicy(Qt.ActionsContextMenu)
        for action in more_menu.actions():
            card.addAction(action)

        # Source/selection information remains available without occupying a
        # second legacy toolbar row.
        info_row = QHBoxLayout()
        info_row.setSpacing(8)
        self._file_icon = QLabel("▣")
        self._file_icon.setStyleSheet(f"color:{ACC};font-size:12px;")
        info_row.addWidget(self._file_icon)
        self._file_lbl = QLabel("未添加文件")
        self._file_lbl.setStyleSheet(f"color:{MUTED};font-size:11px;font-weight:600;")
        info_row.addWidget(self._file_lbl)
        self._count_lbl = QLabel("")
        self._count_lbl.setStyleSheet(f"color:{MUTED};font-size:11px;")
        info_row.addWidget(self._count_lbl)
        self._sel_lbl = QLabel("选中 0 页 · 标记为：")
        self._sel_lbl.setStyleSheet(f"color:{MUTED};font-size:11px;")
        info_row.addWidget(self._sel_lbl)
        info_row.addStretch(1)
        self._stat_label = QLabel("")
        self._stat_label.setStyleSheet(f"color:{MUTED};font-size:10px;")
        info_row.addWidget(self._stat_label)
        self._page_info_widgets = (self._file_icon, self._file_lbl, self._count_lbl, self._sel_lbl, self._stat_label)
        for _widget in self._page_info_widgets:
            _widget.setVisible(False)
        card_layout.addLayout(info_row)

        self._prog = QProgressBar()
        self._prog.setVisible(False)
        card_layout.addWidget(self._prog)

        # Keep the historical clear button callable, but expose it through the
        # compact “更多” menu rather than adding a fifth destructive button to
        # the mockup-facing action row.
        hidden_clear_host = QWidget()
        hidden_clear_layout = QHBoxLayout(hidden_clear_host)
        hidden_clear_layout.setContentsMargins(0, 0, 0, 0)
        self._clear_pages_btn = create_workspace_clear_button(
            self, "页面", ClearManager.clear_pages, target_layout=hidden_clear_layout,
        )
        hidden_clear_host.setVisible(False)
        surface_layout.addWidget(hidden_clear_host)
        more_menu.addAction("清空页面", self._clear_pages_btn.click)

        # Existing attributes are kept for scan-preprocess workers.
        self._scan_optimize_btn = QPushButton("扫描件优化")
        self._scan_optimize_btn.setVisible(False)
        self._scan_optimize_btn.clicked.connect(self._open_scan_preprocess_dialog)
        self._scan_restore_btn = QPushButton("恢复优化前")
        self._scan_restore_btn.setVisible(False)
        self._scan_restore_btn.setEnabled(False)
        self._scan_restore_btn.clicked.connect(self._restore_scan_preprocess)

        # ── Thumbnail grid ─────────────────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        scroll.setStyleSheet("background:transparent;border:none;")
        self._page_scroll = scroll
        self._visible_thumb_timer = QTimer(self)
        self._visible_thumb_timer.setSingleShot(True)
        self._visible_thumb_timer.setInterval(30)
        self._visible_thumb_timer.timeout.connect(self._load_visible_thumbnails)
        scroll.verticalScrollBar().valueChanged.connect(lambda _value: self._visible_thumb_timer.start())
        self._rendered_grid_cols = 0
        self._grid_reflow_timer = QTimer(self)
        self._grid_reflow_timer.setSingleShot(True)
        self._grid_reflow_timer.setInterval(80)
        self._grid_reflow_timer.timeout.connect(self._reflow_grid_after_resize)
        self._grid_widget = QWidget()
        self._grid_widget.setStyleSheet(f"background:{CARD};")
        self._grid_layout = QGridLayout(self._grid_widget)
        self._grid_layout.setHorizontalSpacing(16)
        self._grid_layout.setVerticalSpacing(16)
        self._grid_layout.setContentsMargins(8, 8, 8, 8)
        self._grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll.setWidget(self._grid_widget)
        card_layout.addWidget(scroll, 1)

        self._rubber_band = QRubberBand(QRubberBand.Rectangle, self._grid_widget)
        self._rubber_band.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._rubber_origin: Optional[QPoint] = None
        self._rubber_press_global: Optional[QPoint] = None
        self._rubber_last_global: Optional[QPoint] = None
        self._rubber_page: Optional[int] = None
        self._rubber_dragging = False
        self._rubber_modifiers = Qt.NoModifier
        self._rubber_base: set[int] = set()
        self._rubber_scroll_timer = QTimer(self)
        self._rubber_scroll_timer.setInterval(30)
        self._rubber_scroll_timer.timeout.connect(self._rubber_autoscroll)
        self._grid_widget.installEventFilter(self)
        scroll.viewport().installEventFilter(self)

        self._empty_label = QLabel("点击「导入文件」或「导入文件夹」开始\n\n也可以把图片、PDF、文件夹直接拖到这里")
        self._empty_label.setAlignment(Qt.AlignCenter)
        self._empty_label.setStyleSheet(f"color:{MUTED};font-size:14px;padding:60px;")
        # Empty-state copy belongs in the visual centre of the entire page
        # canvas, not at the first grid cell. _render() restores top-left
        # alignment as soon as real page thumbnails exist.
        self._grid_layout.setAlignment(Qt.AlignCenter)
        self._grid_layout.addWidget(self._empty_label, 0, 0, 1, 7, Qt.AlignCenter)
        self._update_counts()

    # ── 持久化项目工作区 ─────────────────────────────────────────────────

    def _build_project_workspace_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("projectWorkspaceBar")
        bar.setStyleSheet(
            f"QFrame#projectWorkspaceBar{{background:#F7F8FA;border-bottom:1px solid {BORDER};}}"
        )
        layout = QVBoxLayout(bar)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(6)

        top = QHBoxLayout()
        title = QLabel("工作区")
        title.setStyleSheet("font-size:12px;font-weight:700;")
        top.addWidget(title)
        self._workspace_root_edit = QLineEdit(str(self.project_manager.workspace_root))
        self._workspace_root_edit.setReadOnly(True)
        self._workspace_root_edit.setToolTip("项目、OCR、裁决、导出和运行记录的持久化根目录")
        top.addWidget(self._workspace_root_edit, 1)
        choose = QPushButton("选择位置")
        choose.clicked.connect(self._choose_workspace_root)
        top.addWidget(choose)
        open_root = QPushButton("打开")
        open_root.clicked.connect(self._open_workspace_root)
        top.addWidget(open_root)
        layout.addLayout(top)

        row = QHBoxLayout()
        row.addWidget(QLabel("项目"))
        self._project_combo = NoWheelComboBox()
        self._project_combo.setMinimumWidth(220)
        self._project_combo.currentIndexChanged.connect(self._project_combo_changed)
        row.addWidget(self._project_combo, 1)
        new_btn = accent_button("＋ 新建项目")
        new_btn.clicked.connect(self._new_project)
        row.addWidget(new_btn)
        import_btn = QPushButton("导入项目")
        import_btn.setToolTip("把已有 Novel Formatter 项目文件夹复制进当前工作区并恢复完整状态")
        import_btn.clicked.connect(self._import_project_folder)
        row.addWidget(import_btn)
        restore_btn = QPushButton("导入备份")
        restore_btn.setToolTip("从项目 ZIP 备份安全恢复到当前工作区")
        restore_btn.clicked.connect(self._import_project_backup)
        row.addWidget(restore_btn)
        layout.addLayout(row)

        self._project_status = QLabel("未选择项目：仍可使用临时会话；创建项目后会自动保存页面、OCR、裁决与 EPUB。")
        self._project_status.setStyleSheet(f"color:{MUTED};font-size:11px;")
        self._project_status.setWordWrap(True)
        layout.addWidget(self._project_status)
        self._refresh_project_combo()
        return bar

    def _refresh_project_combo(self, active_path: str = "") -> None:
        if not hasattr(self, "_project_combo"):
            return
        self._project_combo_sync = True
        try:
            self._project_combo.clear()
            self._project_combo.addItem("未选择（临时会话）", "")
            active = str(active_path or (self.project_manager.active_project or ""))
            selected = 0
            for info in self.project_manager.list_projects():
                self._project_combo.addItem(info.name, info.path)
                if active and Path(info.path).resolve() == Path(active).expanduser().resolve():
                    selected = self._project_combo.count() - 1
            self._project_combo.setCurrentIndex(selected)
        finally:
            self._project_combo_sync = False

    def _choose_workspace_root(self):
        path = QFileDialog.getExistingDirectory(
            self, "选择 Novel Formatter 工作区", str(self.project_manager.workspace_root)
        )
        if not path:
            return
        try:
            self.project_manager.set_workspace_root(path, create=True)
            self._project_settings.setValue("workspace/root", str(self.project_manager.workspace_root))
            self._project_settings.remove("workspace/last_project")
            self._workspace_root_edit.setText(str(self.project_manager.workspace_root))
            self._refresh_project_combo()
            self._project_status.setText("已切换工作区；请选择或新建项目。")
            self.project_changed.emit({})
        except Exception as exc:
            show_error_dialog(self, "工作区切换失败", str(exc))

    def _open_workspace_root(self):
        root = self.project_manager.workspace_root
        root.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))

    def _new_project(self):
        name, ok = QInputDialog.getText(self, "新建项目", "项目名称")
        if not ok or not str(name).strip():
            return
        try:
            info = self.project_manager.create_project(str(name).strip())
            self._activate_project(info.path, restore_pages=True)
        except Exception as exc:
            show_error_dialog(self, "创建项目失败", str(exc))

    def _import_project_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "选择已有 Novel Formatter 项目文件夹", str(self.project_manager.workspace_root)
        )
        if not folder:
            return
        try:
            info = self.project_manager.import_project_folder(folder, copy_into_workspace=True)
            self._activate_project(info.path, restore_pages=True)
            self._project_status.setText(f"已导入项目：{info.name} · 已复制到当前工作区。")
        except Exception as exc:
            show_error_dialog(self, "导入项目失败", str(exc))

    def _import_project_backup(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "导入 Novel Formatter 项目备份", str(self.project_manager.workspace_root),
            "Novel Formatter 项目备份 (*.zip);;ZIP 文件 (*.zip)",
        )
        if not path:
            return
        try:
            info = self.project_manager.import_project_archive(path)
            self._activate_project(info.path, restore_pages=True)
            self._project_status.setText(f"已从备份恢复：{info.name} · {info.path}")
        except Exception as exc:
            show_error_dialog(self, "导入项目备份失败", str(exc))

    def _export_project_backup(self):
        project = self.project_manager.active_project
        if project is None:
            notify(self, "请先新建或选择项目。", "warning")
            return
        info = self.project_manager.project_context()
        name = re.sub(r"[\\/:*?\"<>|]+", "_", str(info.get("name") or Path(project).name)).strip() or "project"
        default_dir = self.project_manager.package_export_dir or Path(project)
        default = default_dir / f"{name}_项目备份_{time.strftime('%Y%m%d-%H%M%S')}.zip"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出项目备份", str(default), "Novel Formatter 项目备份 (*.zip)",
        )
        if not path:
            return
        try:
            output = self.project_manager.export_project_archive(path)
            self._project_status.setText(f"项目备份已保存（不含运行日志）：{output}")
            notify(self, f"项目备份已保存：\n{output}", "success")
        except Exception as exc:
            show_error_dialog(self, "项目备份失败", str(exc))

    def _optimize_active_project_storage(self):
        if self.project_manager.active_project is None:
            notify(self, "请先新建或选择项目。", "warning")
            return
        if bool(getattr(self, "_storage_opt_running", False)):
            return
        self._storage_opt_running = True
        if hasattr(self, "_storage_opt_btn"):
            self._storage_opt_btn.setEnabled(False)
            self._storage_opt_btn.setText("优化中…")
        self._project_status.setText("正在无损优化项目存储；原图、OCR、裁决和导出结果均保留。")
        signals = WorkerSignals()
        self._storage_opt_signals = signals

        def worker():
            try:
                signals.finished.emit(self.project_manager.compact_project_storage())
            except Exception as exc:
                signals.error.emit(str(exc))

        def human_mb(value):
            return float(value or 0) / (1024.0 * 1024.0)

        def cleanup():
            self._storage_opt_running = False
            if hasattr(self, "_storage_opt_btn"):
                self._storage_opt_btn.setEnabled(True)
                self._storage_opt_btn.setText("优化存储")
            self._storage_opt_signals = None

        def on_finished(report):
            try:
                before = int((report.get("before") or {}).get("total_bytes") or 0)
                after = int((report.get("after") or {}).get("total_bytes") or 0)
                saved = int(report.get("saved_bytes") or max(0, before - after))
                converted = dict(report.get("converted") or {})
                details = (
                    f"优化前：{human_mb(before):.1f} MB\n"
                    f"优化后：{human_mb(after):.1f} MB\n"
                    f"节省：{human_mb(saved):.1f} MB\n\n"
                    f"阶段文档：{converted.get('stage_documents', 0)}\n"
                    f"OCR 快照：{converted.get('multi_ocr_snapshots', 0)}\n"
                    f"模型缓存：{converted.get('stage_cache_entries', 0)}\n"
                    f"Segment Cache：{converted.get('segment_cache_imported', 0)} 条已合并到 SQLite"
                )
                errors = list(report.get("errors") or [])
                if errors:
                    details += f"\n\n有 {len(errors)} 项未压缩，原文件已保留，不影响使用。"
                self._project_status.setText(
                    f"存储优化完成：{human_mb(before):.1f} MB → {human_mb(after):.1f} MB。"
                )
                notify(self, details, "success")
            finally:
                cleanup()

        def on_error(message):
            try:
                show_error_dialog(self, "项目存储优化失败", message)
                self._project_status.setText("存储优化失败；项目原文件保持不变。")
            finally:
                cleanup()

        signals.finished.connect(on_finished)
        signals.error.connect(on_error)
        threading.Thread(
            target=worker, daemon=True, name="workspace-storage-compaction"
        ).start()

    def _audit_active_project(self):
        if self.project_manager.active_project is None:
            notify(self, "请先新建或选择项目。", "warning")
            return
        try:
            report = self.project_manager.audit_project(deep=True)
            repaired_history = False
            if int(report.get("history_invalid_lines") or 0) > 0:
                self.project_manager.rebuild_run_history_index()
                repaired_history = True
                report = self.project_manager.audit_project(deep=True)
            orphans = self.project_manager.find_orphan_page_files()
            issue_lines = [f"• {v}" for v in report.get("issues", [])]
            warning_lines = [f"• {v}" for v in report.get("warnings", [])]
            summary = [
                "项目完整性：" + ("通过" if report.get("ok") else "发现问题"),
                f"页面：{report.get('page_count', 0)}",
                f"Artifact：{report.get('artifact_nodes', 0)}",
                f"Stage Cache：{report.get('cache_entries', 0)}",
                f"Checkpoint：{report.get('checkpoint_entries', 0)}",
                f"孤儿页面缓存：{len(orphans)}",
            ]
            if repaired_history:
                summary.append("运行历史索引：已自动重建")
            if issue_lines:
                summary += ["", "问题：", *issue_lines]
            if warning_lines:
                summary += ["", "提示：", *warning_lines]
            if orphans:
                summary += ["", "孤儿页面不会直接删除，可移动到 recovery/ 以便需要时找回。"]
                reply = QMessageBox.question(
                    self, "项目检查", "\n".join(summary) + "\n\n是否把孤儿页面缓存移动到 recovery/？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if reply == QMessageBox.Yes:
                    moved = self.project_manager.cleanup_orphan_page_files()
                    self._project_status.setText(f"项目检查完成；已回收 {len(moved)} 个孤儿页面到 recovery/。")
                else:
                    self._project_status.setText("项目检查完成；未清理任何文件。")
            else:
                QMessageBox.information(self, "项目检查", "\n".join(summary))
                self._project_status.setText("项目检查完成。")
        except Exception as exc:
            show_error_dialog(self, "项目检查失败", str(exc))

    def _open_project_run_logs(self):
        if self.project_manager.active_project is None:
            notify(self, "请先新建或选择项目。", "warning")
            return
        try:
            from ui.project_run_log_dialog import ProjectRunLogDialog
            ProjectRunLogDialog(self.project_manager, self).exec()
        except Exception as exc:
            show_error_dialog(self, "运行日志打开失败", str(exc))

    def _project_combo_changed(self, index: int):
        if self._project_combo_sync:
            return
        path = str(self._project_combo.itemData(index) or "")
        if not path:
            self.project_manager.active_project = None
            self._project_settings.remove("workspace/last_project")
            self._project_status.setText("临时会话：当前内容不会自动写入项目目录。")
            self.project_changed.emit({})
            return
        self._activate_project(path, restore_pages=True)

    def _activate_project(self, path: str, *, restore_pages: bool) -> None:
        info = self.project_manager.open_project(path)
        self._project_settings.setValue("workspace/last_project", info.path)
        self._refresh_project_combo(info.path)
        self._project_status.setText(
            f"活动项目：{info.name} · 页面/OCR/裁决/EPUB 将自动写入 {info.path}"
        )
        self.project_changed.emit(self.project_manager.project_context())
        if restore_pages:
            self._restore_project_pages()

    def restore_last_project(self) -> None:
        # Project restoration is independent of restoring the last UI section.
        # Never select an arbitrary project or override an explicit user import.
        if (not self._project_settings.value("workspace/restore_last_project", False, type=bool)
                or self.project_manager.active_project is not None):
            return
        path = str(self._project_settings.value("workspace/last_project", "") or "").strip()
        if any(part.startswith("novel-native-ui-") for part in Path(path).parts):
            path = ""
        if not path or not (Path(path) / "project.json").is_file():
            return
        try:
            if (Path(path) / "project.json").exists():
                self._activate_project(path, restore_pages=True)
        except Exception as exc:
            self._project_status.setText(f"上次项目无法恢复：{exc}")

    def _restore_project_pages(self) -> None:
        try:
            state = self.project_manager.load_page_state()
        except Exception as exc:
            show_error_dialog(self, "项目页面状态读取失败", str(exc))
            return
        images = [Path(p) for p in state.get("page_images", []) if Path(p).exists()]
        self._project_restore_in_progress = True
        try:
            self._load_generation += 1
            self._scan_history.clear()
            self.page_images = images
            self.page_overrides = dict(state.get("page_overrides") or {})
            self._auto_suggested = set(state.get("auto_suggested") or set())
            self._last_loaded_raw_inputs = list(state.get("raw_inputs") or [str(p) for p in images])
            self._original_pdf_sources = [str(value) for value in (state.get("original_pdf_sources") or []) if str(value)]
            self._pdf_physical_page_map = {
                int(k): int(v) for k, v in dict(state.get("pdf_physical_page_map") or {}).items()
                if int(k) > 0 and int(v) > 0
            }
            self.selected_pages.clear()
            self.thumb_cache.clear()
            label = str(state.get("source_label") or "").strip()
            self._file_lbl.setText(label or ("项目页面" if images else "未添加文件"))
            self._count_lbl.setText(f"{len(images)} 页" if images else "")
            self._render()
            self.pages_loaded.emit([str(p) for p in images])
        finally:
            self._project_restore_in_progress = False

    def _delete_active_project(self):
        project = self.project_manager.active_project
        if project is None:
            return
        info = self.project_manager.project_context()
        reply = QMessageBox.question(
            self, "删除项目",
            f"确定删除项目“{info.get('name', Path(project).name)}”及其中的源文件副本、OCR、裁决和导出结果吗？\n\n此操作不可撤销。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        try:
            self.project_manager.delete_project(project)
            self._project_settings.remove("workspace/last_project")
            self.page_images = []
            self.page_overrides.clear()
            self._auto_suggested.clear()
            self._last_loaded_raw_inputs = []
            self._original_pdf_sources = []
            self._pdf_physical_page_map = {}
            self._pending_pdf_source_for_load = ""
            self.selected_pages.clear()
            self.thumb_cache.clear()
            self._file_lbl.setText("未添加文件")
            self._count_lbl.setText("")
            self._render()
            self._refresh_project_combo()
            self._project_status.setText("项目已删除。")
            self.project_changed.emit({})
            self.pages_loaded.emit([])
        except Exception as exc:
            show_error_dialog(self, "删除项目失败", str(exc))

    def _open_active_project_folder(self):
        project = self.project_manager.active_project
        if project is None:
            notify(self, "请先新建或选择项目。", "warning")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(project)))

    def _ensure_project_for_import(self, suggested_name: str) -> None:
        if self.project_manager.active_project is not None:
            return
        info = self.project_manager.create_project(str(suggested_name or "新项目"))
        self._activate_project(info.path, restore_pages=False)

    def _import_sources_into_project(self, paths: list[str], suggested_name: str) -> list[str]:
        if self.folder_import_in_progress():
            notify(self, "正在导入新项目，请等待完成。", "warning")
            return []
        self._ensure_project_for_import(suggested_name)
        try:
            imported = self.project_manager.import_sources(paths)
            self._project_status.setText(
                f"已复制 {len(imported)} 个来源到项目；页面解析完成后将保存持久页面索引。"
            )
            return imported
        except Exception as exc:
            show_error_dialog(self, "来源复制失败", str(exc))
            return []

    def folder_import_in_progress(self) -> bool:
        return self._folder_import_signals is not None

    def _import_folder_as_new_project(self, sources: list[str], name: str) -> None:
        """Prepare a separate book off the GUI thread; activate only after commit."""
        if not sources:
            notify(self, "未找到可用的图片或 PDF。", "warning")
            return
        busy = getattr(self.window(), "_ocr_import_busy", None)
        if (self.folder_import_in_progress() or self._load_signal_refs or self._scan_signal_refs
                or getattr(self, "_storage_opt_running", False)):
            notify(self, "正在处理页面，请等待完成后再导入。", "warning")
            return
        if callable(busy) and busy():
            notify(self, "OCR 正在运行，请先停止或完成后再导入新文件", "warning")
            return
        root = self.project_manager.workspace_root
        previous = self.project_manager.active_project
        generation = self._load_generation
        base = str(name or "新项目").strip() or "新项目"
        raw_sources = list(sources)
        signals = WorkerSignals()
        self._folder_import_signals = signals
        # Keep the same pending-load contract used by page consumers and tests.
        self._load_signal_refs[generation] = signals
        progress = _FolderImportProgress("正在复制原图并保存新项目…", "", 0, 0, self)
        progress.setWindowTitle("导入文件夹")
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.show()

        def worker():
            manager = None
            info = None
            imported = []
            try:
                manager = ProjectWorkspaceManager(root)
                from adapters.pdf_input import expand_inputs, natural_sort_key
                existing_names = {item.name.casefold() for item in manager.list_projects()}
                display = base
                serial = 2
                while display.casefold() in existing_names:
                    display = f"{base} {serial}"
                    serial += 1
                info = manager.create_project(display)
                imported = manager.import_sources(raw_sources)
                images = sorted(set(expand_inputs(imported)), key=natural_sort_key)
                if not images:
                    raise ValueError("未找到可用的图片")
                durable = manager.persist_page_images(images)
                overrides, suggested = _default_import_page_types(images)
                pdfs = [p for p in imported if Path(p).suffix.lower() == ".pdf"]
                # Only a pure single-PDF import has an unambiguous physical map.
                pdfs = pdfs if len(pdfs) == 1 and len(imported) == 1 else []
                manager.save_page_state(
                    durable, overrides, suggested, imported, source_label=display,
                    original_pdf_sources=pdfs,
                    pdf_physical_page_map={i: i for i in range(1, len(durable) + 1)} if pdfs else {},
                )
            except Exception as exc:
                message = str(exc)
                if info is not None:
                    try:
                        manager.delete_project(info.path)
                    except Exception as cleanup_exc:
                        message += f"；临时项目清理失败：{cleanup_exc}"
                signals.error.emit(message)
                return
            signals.finished.emit(info.path)

        def cleanup():
            self._load_signal_refs.pop(generation, None)
            self._folder_import_signals = None
            progress.hide()
            progress.deleteLater()

        def finished(path):
            cleanup()
            if self._page_state_save_closed:
                return
            if (self.project_manager.workspace_root != root
                    or self.project_manager.active_project != previous
                    or self._load_generation != generation
                    or (callable(busy) and busy())):
                self._refresh_project_combo()
                notify(self, "新项目已保存；当前会话未切换。", "success")
                return
            self._pending_pdf_source_for_load = ""
            self._pending_pdf_cache_cleanup = []
            self._activate_project(path, restore_pages=True)

        def failed(message):
            cleanup()
            if not self._page_state_save_closed:
                self._refresh_project_combo()
                show_error_dialog(self, "导入文件夹失败", message)

        signals.finished.connect(finished)
        signals.error.connect(failed)
        # Non-daemon: a normal process exit must not cut a project transaction in half.
        threading.Thread(target=worker, daemon=False, name="folder-project-import").start()

    def _persist_project_page_state(self, *, classification_only: bool = False) -> None:
        project = self.project_manager.active_project
        if project is None or self._page_state_save_closed:
            return
        snapshot = {
            "workspace_root": str(self.project_manager.workspace_root),
            "project_path": str(project),
            "page_images": [str(path) for path in self.page_images],
            "page_overrides": dict(self.page_overrides),
            "auto_suggested": sorted(self._auto_suggested),
            "raw_inputs": list(self._last_loaded_raw_inputs or []),
            "source_label": self._file_lbl.text() if hasattr(self, "_file_lbl") else "",
            "original_pdf_sources": list(self._original_pdf_sources),
            "pdf_physical_page_map": dict(self._pdf_physical_page_map),
            "classification_only": bool(classification_only),
        }
        # Coalesce pending writes to the latest in-memory state. A pending full
        # save must remain full even when the newest event only changed tags,
        # otherwise an older page list could survive a delete.
        preserve_full_save = False
        other_projects = {}
        while True:
            try:
                previous = self._page_state_save_queue.get_nowait()
            except queue.Empty:
                break
            if not isinstance(previous, dict):
                continue
            previous_project = previous["project_path"]
            if previous_project != snapshot["project_path"]:
                earlier = other_projects.get(previous_project)
                if earlier and not earlier.get("classification_only", False):
                    previous["classification_only"] = False
                other_projects[previous_project] = previous
                continue
            if not previous.get("classification_only", False):
                preserve_full_save = True
        if preserve_full_save:
            snapshot["classification_only"] = False
        for pending in other_projects.values():
            self._page_state_save_queue.put_nowait(pending)
        self._page_state_save_queue.put_nowait(snapshot)
        if self._page_state_save_thread is None or not self._page_state_save_thread.is_alive():
            self._page_state_save_thread = threading.Thread(
                target=self._page_state_save_worker,
                daemon=False,
                name="project-page-state-save",
            )
            self._page_state_save_thread.start()

    def _page_state_save_worker(self) -> None:
        while True:
            try:
                snapshot = self._page_state_save_queue.get(timeout=0.2)
            except queue.Empty:
                if self._page_state_save_closed:
                    return
                continue
            if snapshot is None:
                return
            error = ""
            try:
                manager = ProjectWorkspaceManager(snapshot["workspace_root"])
                manager.open_project(snapshot["project_path"])
                if snapshot.get("classification_only"):
                    try:
                        manager.save_page_overrides(
                            snapshot["page_overrides"], snapshot["auto_suggested"],
                            source_label=snapshot["source_label"],
                        )
                    except FileNotFoundError:
                        manager.save_page_state(
                            snapshot["page_images"], snapshot["page_overrides"],
                            snapshot["auto_suggested"], snapshot["raw_inputs"],
                            source_label=snapshot["source_label"],
                            original_pdf_sources=snapshot["original_pdf_sources"],
                            pdf_physical_page_map=snapshot["pdf_physical_page_map"],
                        )
                else:
                    manager.save_page_state(
                        snapshot["page_images"], snapshot["page_overrides"],
                        snapshot["auto_suggested"], snapshot["raw_inputs"],
                        source_label=snapshot["source_label"],
                        original_pdf_sources=snapshot["original_pdf_sources"],
                        pdf_physical_page_map=snapshot["pdf_physical_page_map"],
                    )
            except Exception as exc:
                error = str(exc)
            try:
                self._page_state_save_signals.finished.emit(
                    (snapshot["project_path"], error)
                )
            except RuntimeError:
                pass

    def _on_page_state_save_finished(self, result) -> None:
        project_path, error = result
        active = self.project_manager.active_project
        if active is None or str(active) != str(project_path) or not hasattr(self, "_project_status"):
            return
        if error:
            self._project_status.setText(f"项目页面状态保存失败：{error}")

    def _refresh_current_source(self):
        """重新读取当前书籍来源，不改变用户已经选择的入口语义。"""
        raw = list(self._last_loaded_raw_inputs or [])
        if not raw:
            notify(self, "请先添加图片、PDF 或打开图片文件夹。", "warning")
            return
        display_name = self._file_lbl.text().strip() or Path(raw[0]).name
        self._load_inputs(raw, display_name)

    def _on_search_changed(self, text: str):
        self._search_text = str(text or "").strip().casefold()
        self._render()

    def _open_menu(self):
        menu = QMenu(self)
        menu.addAction("打开文件夹...", self._open_folder)
        menu.addAction("打开图片/PDF文件...", self._open_files)
        menu.exec(QCursor.pos())

    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择包含图片或 PDF 的文件夹")
        if folder:
            name = Path(folder).name
            self._import_folder_as_new_project(folder_sources(folder), name)

    # ── 拖放导入：文件与文件夹共用上面的整理规则 ───────────────────────────
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        dropped = [u.toLocalFile() for u in urls if u.isLocalFile()]
        sources = collect_sources(dropped)
        if not sources:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        name = Path(dropped[0]).name if len(dropped) == 1 and Path(dropped[0]).is_dir() else import_label(sources)
        if any(Path(path).is_dir() for path in dropped):
            self._import_folder_as_new_project(sources, name)
        else:
            imported = self._import_sources_into_project(sources, name)
            if imported:
                self._load_inputs(imported, name)

    def _open_image_files(self):
        paths, _ = LocalizedFileDialog.getOpenFileNames(
            self, "选择图片（可多选）", "",
            "图片 (*.png *.jpg *.jpeg *.heic *.tif *.tiff *.bmp *.gif *.webp);;所有文件 (*)")
        if paths:
            name = Path(paths[0]).stem if len(paths) == 1 else f"{Path(paths[0]).stem} 等 {len(paths)} 个文件"
            imported = self._import_sources_into_project(paths, name)
            if imported:
                self._load_inputs(imported, name)

    def _open_pdf_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择 PDF（可多选）", "", "PDF (*.pdf);;所有文件 (*)")
        if paths:
            name = Path(paths[0]).stem if len(paths) == 1 else f"{Path(paths[0]).stem} 等 {len(paths)} 个文件"
            imported = self._import_sources_into_project(paths, name)
            if imported:
                self._load_inputs(imported, name)

    def _open_files(self):
        paths, _ = LocalizedFileDialog.getOpenFileNames(
            self, "选择图片或 PDF（可多选）", "",
            "图片和PDF (*.png *.jpg *.jpeg *.heic *.tif *.tiff *.bmp *.gif *.pdf);;所有文件 (*)")
        if paths:
            name = Path(paths[0]).stem if len(paths) == 1 else f"{Path(paths[0]).stem} 等 {len(paths)} 个文件"
            imported = self._import_sources_into_project(paths, name)
            if imported:
                self._load_inputs(imported, name)

    def _scan_processing_blocked(self) -> bool:
        ocr_tab = getattr(self.window(), "_tab_ocr", None)
        return bool(getattr(ocr_tab, "_ocr_run_active", False))

    def _review_mixed_pages(self):
        """Scan current sources, including trusted illustration tags; no auto-crop."""
        if self._scan_processing_blocked() or self._load_signal_refs or self._scan_signal_refs:
            notify(self, "请先完成当前 OCR、导入或扫描优化任务。", "warning")
            return
        if not self.page_images or self._original_pdf_sources:
            notify(self, "请先导入独立扫描图片。", "info")
            return
        from PySide6.QtWidgets import QProgressDialog
        from PIL import Image
        from core.mixed_page_suggest import suggest_mixed_page
        from ui.pages.mixed_page_dialog import MixedPageDialog
        paths = tuple(self.page_images)
        targets = sorted(self.selected_pages or range(1, len(paths)+1))
        progress = QProgressDialog("检测图文混合页…", "取消", 0, len(targets), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        found, errors = [], []
        for step, no in enumerate(targets):
            progress.setValue(step)
            if progress.wasCanceled():
                progress.close()
                return
            try:
                with Image.open(paths[no-1]) as im:
                    proposal = suggest_mixed_page(im)
                if proposal:
                    found.append((no, proposal))
            except (OSError, ValueError) as exc:
                errors.append((no, str(exc)))
        progress.setValue(len(targets))
        progress.close()
        if tuple(self.page_images) != paths or self._scan_processing_blocked():
            notify(self, "页面已变化，请重新扫描。", "warning")
            return
        if not found:
            notify(self, f"未找到明确图文混合候选；无法读取 {len(errors)} 页。仍可人工标记。", "info")
            return
        both = sum(p['left_text'] and p['right_text'] for _, p in found)
        if QMessageBox.question(self, "图文混合页复核", f"发现 {len(found)} 页候选，其中左右均有正文 {both} 页。无法读取 {len(errors)} 页。\n逐页确认后才拆分，取消单页不会修改原图。现在复核？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        # Reverse page order preserves lower original page indices after split.
        for no, proposal in reversed(found):
            if self.page_images[no-1] != paths[no-1]:
                break
            dlg = MixedPageDialog(paths[no-1], self, proposal=proposal)
            dlg.setWindowTitle(f"第 {no} 页 · 图文混合页复核")
            if dlg.exec() == QDialog.Accepted:
                try:
                    self._apply_mixed_page_split(no, dlg.options())
                except Exception as exc:
                    show_error_dialog(self, "图文混合页处理失败", str(exc))
                    break

    def _split_mixed_page(self, page_no):
        if self._scan_processing_blocked() or self._load_signal_refs or self._scan_signal_refs:
            notify(self, "请先完成 OCR、导入或扫描优化任务。", "warning")
            return
        if not 1 <= int(page_no) <= len(self.page_images):
            return
        if self._original_pdf_sources:
            notify(self, "图文拆页目前仅支持图片扫描项目。请先将 PDF 转为独立扫描图片项目。", "warning")
            return
        try:
            from ui.pages.mixed_page_dialog import MixedPageDialog
            dlg = MixedPageDialog(self.page_images[page_no-1], self)
            if dlg.exec() != QDialog.Accepted:
                return
            self._apply_mixed_page_split(page_no, dlg.options())
        except Exception as exc:
            show_error_dialog(self, "图文混合页处理失败", str(exc))

    def _apply_mixed_page_split(self, page_no, options):
        import json
        from uuid import uuid4
        from core.mixed_page_split import split_mixed_page
        from utils.atomic_io import atomic_write_text
        from utils.session_temp import session_temp_registry
        page_no = int(page_no)
        if not 1 <= page_no <= len(self.page_images):
            raise ValueError("页码无效")
        old = self._capture_scan_page_state()
        source = Path(old["page_images"][page_no-1])
        project = self.project_manager.active_project
        if project is not None:
            project = Path(project)
            target = project / "pages" / "mixed" / uuid4().hex
        else:
            target = session_temp_registry().make_dir("mixed-page-split")
        parts = split_mixed_page(source, target, **options)
        new_paths, new_types, new_auto = [], {}, set()
        for old_no, path in enumerate(old["page_images"], 1):
            if old_no == page_no:
                for part in parts:
                    new_paths.append(Path(part["path"]))
                    new_types[len(new_paths)] = part["page_type"]
            else:
                new_paths.append(Path(path))
                if old_no in old["page_overrides"]:
                    new_types[len(new_paths)] = old["page_overrides"][old_no]
                if old_no in old["auto_suggested"]:
                    new_auto.add(len(new_paths))
        if project is not None:
            def portable(path):
                path = Path(path).resolve()
                return str(path.relative_to(project.resolve())) if path.is_relative_to(project.resolve()) else str(path)
            atomic_write_text(target / "lineage.json", json.dumps({"schema":1,"source":portable(source),"source_page":page_no,"order":"right_to_left","parts":[dict(part,path=portable(part["path"])) for part in parts]}, ensure_ascii=False, indent=2))
        self._scan_history.append(old)
        self._scan_history = self._scan_history[-5:]
        self.page_images = new_paths
        self.page_overrides = new_types
        self._auto_suggested = new_auto
        self._last_loaded_raw_inputs = list(old["raw_inputs"] or [str(p) for p in old["page_images"]])
        self.selected_pages.clear(); self.thumb_cache.clear(); self._thumb_pending.clear()
        self._count_lbl.setText(f"{len(new_paths)} 页")
        self._render()
        self._persist_project_page_state()
        self.pages_loaded.emit([str(p) for p in new_paths])
        self._scan_restore_btn.setEnabled(True)
        if hasattr(self, "_scan_restore_action"):
            self._scan_restore_action.setEnabled(True)
        notify(self, "图文混合页已按阅读顺序拆分。原图保留；旧 OCR 坐标不可继续使用，可恢复优化前页面。", "success")
        return parts

    def _split_screenshot_pages(self):
        if self._scan_processing_blocked():
            notify(self, "请先停止或完成当前 OCR。", "warning")
            return
        targets = sorted(n for n in (self.selected_pages or set(range(1, len(self.page_images)+1)))
                         if 1 <= n <= len(self.page_images) and self.page_overrides.get(n, "paragraph") in {"paragraph", "afterword"})
        if not targets:
            notify(self, "没有选中可拆分的正文或后记页面。", "warning")
            return
        modes = ["自动检测：仅拆分双侧正文", "已确认是同一双页版式：允许单侧短文或空白"]
        mode, ok = QInputDialog.getItem(self, "双页截图无损拆分", "右页先、左页后；保留原图及封面/插图。\n拆分后须重新 OCR，旧 OCR 坐标不能沿用。", modes, 0, False)
        if not ok:
            return
        from adapters.scan_preprocess import ScanPreprocessOptions
        self._apply_scan_preprocess(targets, ScanPreprocessOptions(auto_crop=False, perspective=False, deskew=False, split_spread=True, spread_policy="screenshot_confirmed" if mode==modes[1] else "screenshot_auto", enhancement="none"))

    def _open_scan_preprocess_dialog(self):
        if not self.page_images:
            notify(self, "请先添加图片、PDF 或打开图片文件夹。", "warning")
            return
        if self._scan_processing_blocked():
            notify(self, "请先停止或完成当前 OCR，再更换页面源。", "warning")
            return
        target_pages = sorted(
            page_no for page_no in self.selected_pages
            if 1 <= int(page_no) <= len(self.page_images)
        )
        selected_only = bool(target_pages)
        if not target_pages:
            target_pages = list(range(1, len(self.page_images) + 1))
        preview_page = target_pages[0]
        try:
            from ui.scan_preprocess_dialog import ScanPreprocessDialog
            dialog = ScanPreprocessDialog(
                str(self.page_images[preview_page - 1]),
                source_count=len(target_pages),
                selected_only=selected_only,
                parent=self,
            )
            if dialog.exec() != QDialog.Accepted:
                return
            options = dialog.options()
        except Exception as exc:
            show_error_dialog(self, "扫描件优化无法打开", str(exc))
            return
        self._apply_scan_preprocess(target_pages, options)

    def _capture_scan_page_state(self) -> dict:
        return {
            "page_images": [Path(path) for path in self.page_images],
            "page_overrides": dict(self.page_overrides),
            "auto_suggested": set(self._auto_suggested),
            "raw_inputs": list(self._last_loaded_raw_inputs or []),
            "original_pdf_sources": list(self._original_pdf_sources),
            "pdf_physical_page_map": dict(self._pdf_physical_page_map),
            "file_label": self._file_lbl.text(),
            "count_label": self._count_lbl.text(),
        }

    def _apply_scan_preprocess(self, target_pages, options) -> None:
        if self._scan_processing_blocked():
            notify(self, "请先停止或完成当前 OCR，再更换页面源。", "warning")
            return
        targets = {
            int(page_no) for page_no in target_pages
            if 1 <= int(page_no) <= len(self.page_images)
        }
        if not targets:
            return
        self._scan_process_generation += 1
        generation = self._scan_process_generation
        source_paths = [str(path) for path in self.page_images]
        previous_state = self._capture_scan_page_state()
        previous_overrides = dict(self.page_overrides)
        previous_auto = set(self._auto_suggested)
        self._scan_optimize_btn.setEnabled(False)
        self._scan_restore_btn.setEnabled(False)
        if hasattr(self, "_scan_restore_action"):
            self._scan_restore_action.setEnabled(False)
        self._prog.setVisible(True)
        self._prog.setRange(0, len(targets))
        self._prog.setValue(0)
        self._prog.setFormat("扫描件优化 0/%d" % len(targets))

        signals = WorkerSignals()
        self._scan_signal_refs[generation] = signals

        def worker():
            try:
                from adapters.scan_preprocess import (
                    ProcessedScanPage,
                    process_scan_page,
                    remap_page_metadata,
                )
                from utils.session_temp import session_temp_registry

                output_dir = session_temp_registry().make_dir("scan-preprocessed-pages")
                output_pages = []
                completed = 0
                split_sources = 0
                geometry_pages = 0
                enhanced_pages = 0
                for source_index, source_path in enumerate(source_paths, start=1):
                    if generation != self._scan_process_generation:
                        raise RuntimeError("扫描件预处理已取消")
                    if source_index in targets:
                        produced = process_scan_page(
                            source_path,
                            output_dir,
                            options,
                            source_index=source_index,
                        )
                        output_pages.extend(produced)
                        split_sources += int(len(produced) > 1)
                        geometry_pages += sum(1 for page in produced if page.geometry_applied)
                        enhanced_pages += sum(
                            1 for page in produced if page.enhancement_applied != "none"
                        )
                        completed += 1
                        signals.progress.emit(completed, len(targets))
                    else:
                        output_pages.append(ProcessedScanPage(
                            source_path=source_path,
                            output_path=source_path,
                            source_index=source_index,
                            part="single",
                            geometry_applied=False,
                            enhancement_applied="none",
                        ))
                remapped_overrides, remapped_auto = remap_page_metadata(
                    output_pages, previous_overrides, previous_auto,
                )
                signals.finished.emit({
                    "generation": generation,
                    "pages": output_pages,
                    "page_overrides": remapped_overrides,
                    "auto_suggested": remapped_auto,
                    "previous_state": previous_state,
                    "target_count": len(targets),
                    "spread_policy": options.spread_policy,
                    "split_sources": split_sources,
                    "geometry_pages": geometry_pages,
                    "enhanced_pages": enhanced_pages,
                })
            except Exception as exc:
                signals.error.emit(str(exc))

        def on_progress(current, total):
            if generation != self._scan_process_generation:
                return
            total = max(1, int(total))
            current = max(0, min(total, int(current)))
            self._prog.setRange(0, total)
            self._prog.setValue(current)
            self._prog.setFormat(f"扫描件优化 {current}/{total}")

        def cleanup_signal():
            self._scan_signal_refs.pop(generation, None)

        def on_finished(payload):
            try:
                if int(payload.get("generation", -1)) != self._scan_process_generation:
                    return
                pages = list(payload.get("pages") or [])
                output_paths = [str(page.output_path) for page in pages]
                if not output_paths:
                    raise RuntimeError("扫描件优化没有生成可用页面")
                if str(payload.get("spread_policy", "")).startswith("screenshot_") and not payload.get("split_sources"):
                    notify(self, "没有检测到可安全拆分的双页；页面与 OCR 状态保持不变。", "warning")
                    return
                self._scan_history.append(payload["previous_state"])
                self._scan_history = self._scan_history[-5:]
                if self.project_manager.active_project is not None:
                    output_paths = self.project_manager.persist_processed_page_images(output_paths)
                    if str(payload.get("spread_policy", "")).startswith("screenshot_"):
                        import json
                        from utils.atomic_io import atomic_write_text
                        from uuid import uuid4
                        project = Path(self.project_manager.active_project)
                        def portable(path):
                            path=Path(path).resolve()
                            return str(path.relative_to(project.resolve())) if path.is_relative_to(project.resolve()) else str(path)
                        lineage_file = project / "metadata" / "spread_lineage" / (uuid4().hex+".json")
                        lineage_file.parent.mkdir(parents=True, exist_ok=True)
                        atomic_write_text(lineage_file, json.dumps({
                            "schema":1, "policy":payload["spread_policy"], "order":"right_to_left",
                            "pages":[{"source_index":page.source_index,"source":portable(page.source_path),"output":portable(path),"part":page.part,"source_box":page.source_box,"blank_half":page.blank_half,"reason":page.split_reason} for page,path in zip(pages,output_paths)]}, ensure_ascii=False, indent=2))
                self.page_images = [Path(path) for path in output_paths]
                self.page_overrides = dict(payload.get("page_overrides") or {})
                self._auto_suggested = set(payload.get("auto_suggested") or set())
                self._last_loaded_raw_inputs = list(output_paths)
                previous_pdf_map = {int(k): int(v) for k, v in dict(payload["previous_state"].get("pdf_physical_page_map") or {}).items()}
                self._original_pdf_sources = list(payload["previous_state"].get("original_pdf_sources") or self._original_pdf_sources)
                self._pdf_physical_page_map = {
                    new_no: previous_pdf_map.get(int(page.source_index), int(page.source_index))
                    for new_no, page in enumerate(pages, start=1)
                    if previous_pdf_map or self._original_pdf_sources
                }
                self.selected_pages.clear()
                self.thumb_cache.clear()
                self._thumb_pending.clear()
                base_label = str(payload["previous_state"].get("file_label") or "书籍")
                base_label = re.sub(r"(?: · 扫描优化)+$", "", base_label)
                self._file_lbl.setText(base_label + " · 扫描优化")
                self._count_lbl.setText(f"{len(output_paths)} 页")
                self._render()
                self._persist_project_page_state()
                self.pages_loaded.emit(output_paths)
                self._scan_restore_btn.setEnabled(bool(self._scan_history))
                if hasattr(self, "_scan_restore_action"):
                    self._scan_restore_action.setEnabled(bool(self._scan_history))
                summary = (
                    f"已优化 {int(payload.get('target_count', 0))} 个源页面，"
                    f"当前共 {len(output_paths)} 页。"
                )
                details = []
                if int(payload.get("split_sources", 0)):
                    details.append(f"拆分双页 {int(payload['split_sources'])} 张")
                if int(payload.get("geometry_pages", 0)):
                    details.append(f"几何校正 {int(payload['geometry_pages'])} 页")
                if int(payload.get("enhanced_pages", 0)):
                    details.append(f"漂白/去阴影 {int(payload['enhanced_pages'])} 页")
                if details:
                    summary += "\n" + "；".join(details) + "。"
                summary += "\n原图未修改，可点击“恢复优化前”回退。"
                notify(self, summary, "success")
            except Exception as exc:
                show_error_dialog(self, "扫描件优化失败", str(exc))
            finally:
                self._prog.setVisible(False)
                self._scan_optimize_btn.setEnabled(True)
                if generation == self._scan_process_generation:
                    self._scan_restore_btn.setEnabled(bool(self._scan_history))
                    if hasattr(self, "_scan_restore_action"):
                        self._scan_restore_action.setEnabled(bool(self._scan_history))
                cleanup_signal()

        def on_error(message):
            try:
                if generation == self._scan_process_generation:
                    self._prog.setVisible(False)
                    show_error_dialog(self, "扫描件优化失败", message)
            finally:
                self._scan_optimize_btn.setEnabled(True)
                self._scan_restore_btn.setEnabled(bool(self._scan_history))
                if hasattr(self, "_scan_restore_action"):
                    self._scan_restore_action.setEnabled(bool(self._scan_history))
                cleanup_signal()

        signals.progress.connect(on_progress)
        signals.finished.connect(on_finished)
        signals.error.connect(on_error)
        threading.Thread(target=worker, daemon=True).start()

    def _restore_scan_preprocess(self) -> None:
        if self._scan_processing_blocked():
            notify(self, "请先停止或完成当前 OCR，再恢复页面源。", "warning")
            return
        if not self._scan_history:
            return
        self._scan_process_generation += 1
        state = self._scan_history.pop()
        self.page_images = [Path(path) for path in state.get("page_images", [])]
        self.page_overrides = dict(state.get("page_overrides") or {})
        self._auto_suggested = set(state.get("auto_suggested") or set())
        self._last_loaded_raw_inputs = list(
            state.get("raw_inputs") or [str(path) for path in self.page_images]
        )
        self._original_pdf_sources = list(state.get("original_pdf_sources") or [])
        self._pdf_physical_page_map = {int(k): int(v) for k, v in dict(state.get("pdf_physical_page_map") or {}).items()}
        self.selected_pages.clear()
        self.thumb_cache.clear()
        self._thumb_pending.clear()
        self._file_lbl.setText(str(state.get("file_label") or "书籍"))
        self._count_lbl.setText(str(state.get("count_label") or f"{len(self.page_images)} 页"))
        self._render()
        self._persist_project_page_state()
        self.pages_loaded.emit([str(path) for path in self.page_images])
        self._scan_restore_btn.setEnabled(bool(self._scan_history))
        if hasattr(self, "_scan_restore_action"):
            self._scan_restore_action.setEnabled(bool(self._scan_history))

    def _load_inputs(self, raw_paths, display_name):
        # 新来源拥有新的页面血统；仅清除内存中的恢复栈。临时优化图片仍由
        # SessionTempRegistry 在退出时统一清理。
        self._scan_history.clear()
        if hasattr(self, "_scan_restore_btn"):
            self._scan_restore_btn.setEnabled(False)
        if hasattr(self, "_scan_restore_action"):
            self._scan_restore_action.setEnabled(False)
        self._scan_process_generation += 1
        self._load_generation += 1
        generation = self._load_generation
        previous_inputs = list(self._last_loaded_raw_inputs or [])
        if previous_inputs and previous_inputs != list(raw_paths):
            def normalized_input(value):
                try:
                    return str(Path(value).expanduser().resolve())
                except Exception:
                    return str(value)
            new_sources = {normalized_input(value) for value in raw_paths}
            self._pending_pdf_cache_cleanup = [
                value for value in previous_inputs
                if normalized_input(value) not in new_sources
            ]
        pdf_inputs = [str(Path(value).expanduser()) for value in raw_paths if Path(str(value)).suffix.lower() == ".pdf"]
        if len(pdf_inputs) == 1:
            self._pending_pdf_source_for_load = pdf_inputs[0]
        elif list(raw_paths) != previous_inputs:
            current_pages = {str(Path(value)) for value in self.page_images}
            requested = {str(Path(value)) for value in raw_paths}
            if not self._original_pdf_sources or requested != current_pages:
                self._original_pdf_sources = []
                self._pdf_physical_page_map = {}
                self._pending_pdf_source_for_load = ""
        self._last_loaded_raw_inputs = list(raw_paths)
        self._file_lbl.setText(display_name)
        self._prog.setVisible(True)
        self._prog.setRange(0, 0)
        self._prog.setFormat("正在读取输入…")

        active_project = self.project_manager.active_project
        persist_in_worker = active_project is not None and not self._project_restore_in_progress
        project_path = str(active_project) if persist_in_worker else ""
        workspace_root = str(self.project_manager.workspace_root)
        pending_pdf_source = str(self._pending_pdf_source_for_load or "")
        original_pdf_sources = (
            [pending_pdf_source] if pending_pdf_source
            else list(self._original_pdf_sources)
        )
        physical_page_map = dict(self._pdf_physical_page_map)

        def worker():
            try:
                from adapters.pdf_input import expand_inputs, natural_sort_key

                def on_pdf_progress(current, total):
                    if generation != self._load_generation:
                        return
                    signals.progress.emit(int(current), int(total))

                images = expand_inputs(
                    raw_paths,
                    progress_callback=on_pdf_progress,
                    cancel_check=lambda: generation != self._load_generation,
                )
                images = sorted(set(images), key=natural_sort_key)
                payload = {"generation": generation, "images": images}
                if persist_in_worker and images and generation == self._load_generation:
                    from core.project_workspace import ProjectWorkspaceManager

                    manager = ProjectWorkspaceManager(workspace_root)
                    manager.open_project(project_path)
                    durable_images = manager.persist_page_images(images)
                    count = len(durable_images)
                    overrides, auto_suggested = _default_import_page_types(images)
                    if pending_pdf_source:
                        pdf_sources = [pending_pdf_source]
                        page_map = {index: index for index in range(1, count + 1)}
                    else:
                        pdf_sources = original_pdf_sources
                        page_map = physical_page_map
                    manager.save_page_state(
                        durable_images, overrides, auto_suggested, raw_paths,
                        source_label=display_name,
                        original_pdf_sources=pdf_sources,
                        pdf_physical_page_map=page_map,
                    )
                    payload.update({
                        "images": durable_images,
                        "page_overrides": overrides,
                        "auto_suggested": auto_suggested,
                        "original_pdf_sources": pdf_sources,
                        "pdf_physical_page_map": page_map,
                        "project_state_saved": True,
                    })
                if generation == self._load_generation:
                    signals.finished.emit(payload)
            except Exception as e:
                if generation == self._load_generation:
                    signals.error.emit(str(e))

        # 绑定在 self 上（而不是局部变量）：Qt 跨线程信号投递是异步的，
        # 工作线程结束后如果没有任何 Python 引用持有 WorkerSignals，
        # 垃圾回收可能在主线程处理排队事件之前就把它回收掉，导致野指针崩溃。
        signals = WorkerSignals()
        self._load_signals = signals
        self._load_signal_refs[generation] = signals

        def on_finished(payload):
            try:
                self._finish_load(payload)
            finally:
                self._load_signal_refs.pop(generation, None)

        def on_error(message):
            try:
                if generation == self._load_generation:
                    self._prog.setVisible(False)
                    QMessageBox.critical(self, "加载失败", message)
            finally:
                self._load_signal_refs.pop(generation, None)

        def on_progress(current, total):
            if generation != self._load_generation:
                return
            total = max(1, int(total))
            current = max(0, min(total, int(current)))
            self._prog.setRange(0, total)
            self._prog.setValue(current)
            self._prog.setFormat(f"PDF 页面准备 {current}/{total} · 页面缩略图将在显示时加载")

        signals.finished.connect(on_finished)
        signals.error.connect(on_error)
        signals.progress.connect(on_progress)
        threading.Thread(target=worker, daemon=True).start()

    def _finish_load(self, payload):
        if isinstance(payload, dict):
            if int(payload.get("generation", -1)) != self._load_generation:
                return
            images = payload.get("images") or []
        else:
            images = payload or []
        project_state_saved = bool(isinstance(payload, dict) and payload.get("project_state_saved"))
        self._prog.setVisible(False)
        if not images:
            QMessageBox.warning(self, "无图片", "未找到可用的图片")
            return
        if (not project_state_saved and self.project_manager.active_project is not None
                and not self._project_restore_in_progress and not isinstance(payload, dict)):
            try:
                images = self.project_manager.persist_page_images(images)
            except Exception as exc:
                self._project_status.setText(f"项目页面持久化失败，暂用当前页面：{exc}")
        self.page_images = [Path(p) for p in images]
        if isinstance(payload, dict) and payload.get("page_overrides") is not None:
            self.page_overrides = {
                int(key): str(value) for key, value in payload.get("page_overrides", {}).items()
            }
            self._auto_suggested = {
                int(value) for value in payload.get("auto_suggested", [])
            }
            self._original_pdf_sources = [
                str(value) for value in payload.get("original_pdf_sources", [])
            ]
            self._pdf_physical_page_map = {
                int(key): int(value)
                for key, value in payload.get("pdf_physical_page_map", {}).items()
            }
            self._pending_pdf_source_for_load = ""
            if project_state_saved and hasattr(self, "_project_status"):
                self._project_status.setText(
                    f"已载入并保存 {len(self.page_images)} 页；页面缩略图按需解码。"
                )
        elif self._pending_pdf_source_for_load:
            self._original_pdf_sources = [str(Path(self._pending_pdf_source_for_load).expanduser())]
            self._pdf_physical_page_map = {index: index for index in range(1, len(self.page_images) + 1)}
            self._pending_pdf_source_for_load = ""
            # Rendered PDF page filenames carry no reliable semantic type. Keep
            # them as conservative body suggestions until the user confirms.
            self.page_overrides = {index: "paragraph" for index in range(1, len(self.page_images) + 1)}
            self._auto_suggested = set(self.page_overrides)
        else:
            self.page_overrides, self._auto_suggested = _default_import_page_types(
                self.page_images
            )
        self.selected_pages.clear()
        self.thumb_cache.clear()
        self._count_lbl.setText(f"{len(images)} 页")
        self._render()
        if not project_state_saved:
            self._persist_project_page_state()
        self.pages_loaded.emit([str(path) for path in self.page_images])
        old_inputs = list(self._pending_pdf_cache_cleanup)
        self._pending_pdf_cache_cleanup = []
        if old_inputs:
            def release_old_pdf_cache():
                try:
                    from adapters.pdf_input import release_pdf_caches
                    release_pdf_caches(old_inputs)
                except Exception:
                    pass
            QTimer.singleShot(0, release_old_pdf_cache)

    def _ptype(self, page_no):
        page_type = self.page_overrides.get(page_no, "unknown")
        return "illustration" if page_type == "color_illus" else page_type

    def _matches_page_filter(self, page_no: int, path: str | Path) -> bool:
        return (
            (self._current_filter == "all" or self._ptype(page_no) == self._current_filter)
            and (not self._search_text or self._search_text in Path(path).name.casefold())
        )

    def _render(self):
        self._cancel_rubber_selection()
        self._grid_build_generation += 1
        generation = self._grid_build_generation
        self._grid_build_complete = False
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()

        filtered_specs = [
            (Path(path), page_no)
            for page_no, path in enumerate(self.page_images, start=1)
            if self._matches_page_filter(page_no, path)
        ]

        self._thumb_labels = {}
        self._page_frames = {}
        self._page_type_labels = {}
        if not filtered_specs:
            self._grid_layout.setAlignment(Qt.AlignCenter)
            empty = QLabel("（此类型暂无页面）" if self.page_images else
                          "点击「导入文件」或「导入文件夹」开始\n\n也可以把图片、PDF、文件夹直接拖到这里")
            empty.setAlignment(Qt.AlignCenter)
            empty.setStyleSheet(f"color:{MUTED}; font-size: 14px; padding: 80px 40px;")
            self._grid_layout.addWidget(empty, 0, 0, 1, 6, Qt.AlignCenter)
            self._grid_build_specs = []
            self._grid_build_cursor = 0
            self._grid_build_complete = True
            self._rendered_grid_cols = 0
            self._update_counts()
            return

        self._grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        cell_w, gap = 148, 16
        scroll = getattr(self, "_page_scroll", None)
        viewport_w = int(scroll.viewport().width()) if scroll is not None else int(self.width())
        if viewport_w < 320:
            viewport_w = max(720, int(self.width()) - 70)
        columns = max(1, min(12, len(filtered_specs), (viewport_w - 16 + gap) // (cell_w + gap)))
        self._rendered_grid_cols = int(columns)
        for column in range(12):
            self._grid_layout.setColumnStretch(column, 1 if column < columns else 0)

        # Create a small batch per event-loop turn. This keeps imports of long
        # books responsive and prevents clicks from reentering a half-built grid.
        self._grid_build_specs = filtered_specs
        self._grid_build_cursor = 0
        self._grid_build_cols = columns
        self._grid_widget.setUpdatesEnabled(True)
        self._update_counts()
        self._sel_lbl.setText(f"选中 {len(self.selected_pages)} 页 · 标记为：")
        self._update_stat_bar()
        self._build_thumbnail_batch(generation)

    def _build_thumbnail_batch(self, generation: int) -> None:
        if generation != self._grid_build_generation:
            return
        specs = self._grid_build_specs
        columns = max(1, int(self._grid_build_cols))
        start = self._grid_build_cursor
        stop = min(len(specs), start + 24)
        self._grid_widget.setUpdatesEnabled(False)
        for index in range(start, stop):
            path, page_no = specs[index]
            self._add_thumbnail_card(path, page_no, index, columns)
        self._grid_widget.setUpdatesEnabled(True)
        self._grid_build_cursor = stop
        if stop < len(specs):
            QTimer.singleShot(0, partial(self._build_thumbnail_batch, generation))
            return
        self._grid_build_complete = True
        self._visible_thumb_timer.start()

    def _add_thumbnail_card(self, path: Path, page_no: int, index: int, columns: int) -> None:
        ptype = self._ptype(page_no)
        cell = _PageThumbnailCard(page_no, ptype)
        key = str(path)
        if path.exists():
            cached = self._thumb_cache_get(key)
            if cached is not None:
                cell.setPixmap(cached)
            else:
                cell.setText(f"第 {page_no} 页")
                self._thumb_labels[key] = cell
        else:
            cell.setText("无法预览")

        # Compatibility maps now point to the same single painted widget.
        self._page_frames[page_no] = cell
        self._page_type_labels[page_no] = cell
        cell.set_selected(page_no in self.selected_pages)
        cell.setProperty("page_no", page_no)
        cell.installEventFilter(self)
        cell.setToolTip("单击选择 · 拖动框选 · 双击打开高清预览 · 右键设置页面类型")
        cell.setContextMenuPolicy(Qt.CustomContextMenu)
        cell.customContextMenuRequested.connect(partial(self._on_thumb_context, page_no))
        self._grid_layout.addWidget(
            cell, index // columns, index % columns, Qt.AlignTop | Qt.AlignLeft,
        )

    def _desired_grid_columns(self) -> int:
        if not self.page_images:
            return 0
        scroll = getattr(self, "_page_scroll", None)
        width = int(scroll.viewport().width()) if scroll is not None else int(self.width())
        if width < 320:
            return int(getattr(self, "_rendered_grid_cols", 0) or 0)
        cell_w, gap = 148, 16
        visible_count = len(self.page_images)
        if self._current_filter != "all" or self._search_text:
            visible_count = sum(
                1 for page_no, path in enumerate(self.page_images, start=1)
                if self._matches_page_filter(page_no, path)
            )
        if visible_count <= 0:
            return 0
        return max(1, min(12, visible_count, (width - 16 + gap) // (cell_w + gap)))

    def _reflow_grid_after_resize(self) -> None:
        if not self.isVisible():
            return
        if self._rubber_origin is not None:
            self._grid_reflow_timer.start()
            return
        desired = self._desired_grid_columns()
        if desired and desired != int(getattr(self, "_rendered_grid_cols", 0) or 0):
            self._render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        timer = getattr(self, "_grid_reflow_timer", None)
        if timer is not None and self.page_images:
            timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        timer = getattr(self, "_visible_thumb_timer", None)
        if timer is not None:
            timer.start()
        if self.page_images:
            self._grid_reflow_timer.start()

    # ── 异步缩略图加载 ────────────────────────────────────────────────────
    #
    # 旧实现：在主线程用 PIL 全量解码 + LANCZOS 缩放每一张高清扫描图，
    # 导入几百页时界面直接冻结数秒到数十秒。
    # 新实现：QImageReader.setScaledSize 按目标尺寸解码（JPEG 走 libjpeg
    # 的快速缩放解码），且放在后台线程；主线程只把结果转 QPixmap 贴上去。

    @staticmethod
    def _decode_thumb(path: str, w: int, h: int) -> QImage:
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            # setScaledSize is applied before autoTransform. Quarter-turn
            # EXIF orientations swap the final dimensions, so fit the raw
            # decoder against transposed bounds rather than clipping the card.
            quarter_turn = bool(reader.transformation() & QImageIOHandler.Transformation.TransformationRotate90)
            raw_w, raw_h = (h, w) if quarter_turn else (w, h)
            reader.setScaledSize(size.scaled(raw_w, raw_h, Qt.KeepAspectRatio))
        image = reader.read()
        # Some image plugins cannot report size/transform until decoding.
        if not image.isNull() and (image.width() > w or image.height() > h):
            image = image.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return image

    def _enqueue_thumb(self, path, w, h):
        if self._thumb_closed:
            return
        key = str(path)
        if key in self._thumb_pending or key not in self._thumb_labels:
            return  # 已在队列里（如快速切换筛选触发的重复渲染）
        try:
            self._thumb_queue.put_nowait((key, w, h))
        except queue.Full:
            return
        self._thumb_pending.add(key)
        if self._thumb_thread is None or not self._thumb_thread.is_alive():
            self._thumb_thread = threading.Thread(
                target=self._thumb_worker, daemon=True, name="thumb-loader")
            self._thumb_thread.start()

    def _thumb_worker(self):
        while True:
            item = self._thumb_queue.get()
            if item is None:
                return
            key, w, h = item
            try:
                img = self._decode_thumb(key, w, h)
            except Exception:
                img = QImage()
            try:
                self._thumb_signals.finished.emit((key, img))
            except RuntimeError:
                return  # 界面已销毁

    def _on_thumb_ready(self, payload):
        key, img = payload
        self._thumb_pending.discard(key)
        if self._thumb_closed:
            return
        label = self._thumb_labels.pop(key, None)
        if img is None or img.isNull():
            if label is not None:
                try:
                    label.setText("无法预览")
                except RuntimeError:
                    self._thumb_labels.pop(key, None)
            self._visible_thumb_timer.start()
            return
        pix = QPixmap.fromImage(img)
        self._thumb_cache_put(key, pix)
        if label is not None:
            try:
                label.setPixmap(pix)
            except RuntimeError:
                self._thumb_labels.pop(key, None)
        self._visible_thumb_timer.start()

    def _load_visible_thumbnails(self) -> None:
        if self._thumb_closed or not self.isVisible() or not self._thumb_labels:
            return
        scrollbar = self._page_scroll.verticalScrollBar()
        top = int(scrollbar.value())
        bottom = top + int(self._page_scroll.viewport().height())
        margin = 2 * 234
        for key, label in list(self._thumb_labels.items()):
            try:
                if not label.isVisible():
                    continue
                y = label.mapTo(self._grid_widget, QPoint(0, 0)).y()
                if y + label.height() < top - margin or y > bottom + margin:
                    continue
                self._enqueue_thumb(
                    key,
                    _PageThumbnailCard.IMAGE_W,
                    _PageThumbnailCard.IMAGE_H,
                )
            except RuntimeError:
                self._thumb_labels.pop(key, None)

    def _thumb_cache_get(self, key: str):
        pixmap = self.thumb_cache.get(str(key))
        if pixmap is not None:
            self.thumb_cache.move_to_end(str(key))
        return pixmap

    def _thumb_cache_put(self, key: str, pixmap: QPixmap) -> None:
        cache_key = str(key)
        self.thumb_cache[cache_key] = pixmap
        self.thumb_cache.move_to_end(cache_key)
        while len(self.thumb_cache) > int(self._thumb_cache_limit):
            self.thumb_cache.popitem(last=False)

    def _refresh_selection_styles(self, page_numbers=None):
        """只用轻量绘制刷新选中边框，避免点击时重套 Qt 样式表。"""
        for page_no in self._page_frames if page_numbers is None else page_numbers:
            frame = self._page_frames.get(page_no)
            if frame is None:
                continue
            try:
                frame.set_selected(page_no in self.selected_pages)
            except RuntimeError:
                continue
        self._sel_lbl.setText(f"选中 {len(self.selected_pages)} 页 · 标记为：")

    def _open_page_preview(self, page_no: int):
        if not self.page_images:
            return
        index = max(0, min(len(self.page_images) - 1, int(page_no) - 1))
        dialog = PageImagePreviewDialog(self.page_images, index, self)
        dialog.exec()

    # One gesture state machine for cards, gutters, and the viewport.
    # Qt delivers subsequent mouse moves/releases to the pressed widget even
    # outside its bounds. Use global coordinates mapped into content space,
    # so scrolling and card-local positions cannot shift the selection box.
    def eventFilter(self, watched, event):
        grid = getattr(self, "_grid_widget", None)
        scroll = getattr(self, "_page_scroll", None)
        card = isinstance(watched, _PageThumbnailCard)
        if grid is None or scroll is None or not (
            card or watched is grid or watched is scroll.viewport()
        ):
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton and card:
            self._cancel_rubber_selection()
            self._open_page_preview(watched._page_no)
            return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            self._cancel_rubber_selection()
            point = event.globalPosition().toPoint()
            self._rubber_origin = grid.mapFromGlobal(point)
            self._rubber_press_global = point
            self._rubber_last_global = point
            self._rubber_page = watched._page_no if card else None
            self._rubber_modifiers = event.modifiers()
            self._rubber_base = set(self.selected_pages)
            return True
        if kind == QEvent.MouseMove and self._rubber_origin is not None:
            if not (event.buttons() & Qt.LeftButton):
                self._cancel_rubber_selection()
                return False
            self._rubber_update(event.globalPosition().toPoint())
            return True
        if kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton and self._rubber_origin is not None:
            self._rubber_update(event.globalPosition().toPoint())
            if self._rubber_dragging:
                self._apply_rubber_selection()
            elif self._rubber_page is not None:
                page = self._rubber_page
                self.selected_pages.symmetric_difference_update({page})
                self._refresh_selection_styles((page,))
            elif not self._rubber_additive():
                self.selected_pages.clear()
                self._refresh_selection_styles()
            self._cancel_rubber_selection()
            return True
        if kind == QEvent.UngrabMouse and self._rubber_origin is not None:
            self._cancel_rubber_selection()
        return super().eventFilter(watched, event)

    def _rubber_additive(self):
        return bool(self._rubber_modifiers & (Qt.ShiftModifier | Qt.MetaModifier | Qt.ControlModifier))

    def _rubber_update(self, point: QPoint):
        self._rubber_last_global = point
        if not self._rubber_dragging:
            if (point - self._rubber_press_global).manhattanLength() < QApplication.startDragDistance():
                return
            self._rubber_dragging = True
            self._rubber_scroll_timer.start()
        self._update_rubber_geometry()

    def _update_rubber_geometry(self):
        if not self._rubber_dragging or self._rubber_last_global is None:
            return
        viewport = self._page_scroll.viewport()
        local = viewport.mapFromGlobal(self._rubber_last_global)
        # Clamp the moving endpoint to the visible viewport, not to the
        # initiating card. The origin remains attached to the original row.
        local.setX(max(0, min(viewport.width() - 1, local.x())))
        local.setY(max(0, min(viewport.height() - 1, local.y())))
        point = self._grid_widget.mapFromGlobal(viewport.mapToGlobal(local))
        rect = QRect(self._rubber_origin, point).normalized()
        self._rubber_band.setGeometry(rect)
        self._rubber_band.show()
        self._rubber_band.raise_()

    def _rubber_autoscroll(self):
        if not self._rubber_dragging or self._rubber_last_global is None:
            return
        viewport = self._page_scroll.viewport()
        local = viewport.mapFromGlobal(self._rubber_last_global)
        # Proportional edge scrolling, capped to avoid jumping entire rows.
        y = local.y()
        margin = 28
        delta = (-min(48, max(4, (margin - y) // 2)) if y < margin else
                 min(48, max(4, (y - (viewport.height() - margin)) // 2))
                 if y >= viewport.height() - margin else 0)
        if delta:
            bar = self._page_scroll.verticalScrollBar()
            bar.setValue(bar.value() + delta)
            self._update_rubber_geometry()

    def _apply_rubber_selection(self):
        rect = self._rubber_band.geometry()
        framed = {page for page, card in self._page_frames.items()
                  if not card.isHidden() and rect.intersects(card.geometry())}
        previous = set(self.selected_pages)
        self.selected_pages = self._rubber_base | framed if self._rubber_additive() else framed
        self._refresh_selection_styles(previous ^ self.selected_pages)

    def _cancel_rubber_selection(self):
        self._rubber_scroll_timer.stop()
        self._rubber_band.hide()
        self._rubber_origin = None
        self._rubber_press_global = None
        self._rubber_last_global = None
        self._rubber_page = None
        self._rubber_dragging = False
        self._rubber_base = set()

    def hideEvent(self, event):
        self._cancel_rubber_selection()
        super().hideEvent(event)

    def _on_thumb_context(self, page_no, pos):
        if page_no not in self.selected_pages:
            self.selected_pages = {page_no}
            self._refresh_selection_styles()
        menu = QMenu(self)
        menu.addAction(f"第 {page_no} 页 — 设置类型").setEnabled(False)
        menu.addAction("🔍 放大预览", lambda: self._open_page_preview(page_no))
        menu.addAction("人工标记图文混合页…", lambda: self._split_mixed_page(page_no))
        menu.addSeparator()
        for ttype, label, color in PAGE_TYPES:
            action = menu.addAction(f"  {label}")
            action.triggered.connect(partial(self._batch_tag, ttype))
        menu.addSeparator()
        menu.addAction("取消选择", self._clear_sel)
        menu.addAction("🗑 删除选中页面", self._delete_selected)
        menu.exec(QCursor.pos())

    def _delete_selected(self):
        if self._scan_processing_blocked():
            notify(
                self,
                "请先停止或完成当前 OCR，再删除页面。\n"
                "正在运行的 Apple OCR/多模型任务已经冻结了页面队列，运行中修改页面会造成结果错位。",
                "warning",
            )
            return
        if self._load_signal_refs or self._scan_signal_refs:
            notify(
                self,
                "页面导入或扫描件优化仍在进行，请完成后再删除页面。",
                "warning",
            )
            return
        if not self.selected_pages:
            notify(self, "请先点选要删除的页面（可多选，或拖框多选）", "info")
            return
        reply = QMessageBox.question(
            self, "删除页面",
            ui_message("page.delete.confirm", count=len(self.selected_pages)),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # 页码要重新连续编号，overrides 的 key 也要跟着重新映射，不然删掉中间
        # 某页之后，后面所有页的标注全部错位。
        keep_indices = [i for i in range(len(self.page_images)) if (i + 1) not in self.selected_pages]
        new_overrides = {}
        new_auto_suggested = set()
        for new_no, old_i in enumerate(keep_indices, start=1):
            old_no = old_i + 1
            if old_no in self.page_overrides:
                new_overrides[new_no] = self.page_overrides[old_no]
            if old_no in self._auto_suggested:
                new_auto_suggested.add(new_no)

        removed_paths = {
            str(self.page_images[i])
            for i in range(len(self.page_images))
            if (i + 1) in self.selected_pages
        }
        previous_pdf_map = dict(self._pdf_physical_page_map)
        self.page_images = [self.page_images[i] for i in keep_indices]
        self.page_overrides = new_overrides
        self._auto_suggested = new_auto_suggested
        self._pdf_physical_page_map = {
            new_no: previous_pdf_map[old_i + 1]
            for new_no, old_i in enumerate(keep_indices, start=1)
            if (old_i + 1) in previous_pdf_map
        }
        # 删除后的显式页面列表就是本会话新的唯一页面源。不能继续保留原文件夹/
        # PDF 作为 raw input，否则 OCR 页会再次展开原来源，把刚删掉的页面重新
        # 放回 Apple OCR 队列。刷新按钮也只刷新当前保留页，不会偷偷恢复已删除页。
        self._last_loaded_raw_inputs = [str(path) for path in self.page_images]
        # “恢复优化前”的历史包含删除前页面，继续保留会让用户一键把已删页
        # 重新带回 OCR。页面集合一旦人工删除，旧扫描优化历史即失效。
        self._scan_history.clear()
        self._scan_restore_btn.setEnabled(False)
        if hasattr(self, "_scan_restore_action"):
            self._scan_restore_action.setEnabled(False)
        for path in removed_paths:
            self.thumb_cache.pop(path, None)
            self._thumb_pending.discard(path)
            self._thumb_labels.pop(path, None)
        self.selected_pages.clear()
        self._count_lbl.setText(f"{len(self.page_images)} 页")
        self._render()
        self._persist_project_page_state()
        # 页面删除属于输入集合变化，而不是单纯分类变化。使用 pages_loaded 让
        # MainWindow 同步清空旧 OCR 文档、替换 OCRTab 输入与预览，并使下一次
        # OCR 只读取当前剩余页面。
        self.pages_loaded.emit([str(path) for path in self.page_images])

    def _refresh_page_type_styles(self, page_numbers) -> None:
        """Rebuild only when a type change affects the active filter."""
        if self._current_filter != "all" and page_numbers:
            displayed = {page_no for _, page_no in self._grid_build_specs}
            if any(
                (page_no in displayed) != self._matches_page_filter(
                    page_no, self.page_images[page_no - 1]
                )
                for page_no in page_numbers
            ):
                self._render()
                return
        for raw_page_no in page_numbers or ():
            try:
                page_no = int(raw_page_no)
            except (TypeError, ValueError, OverflowError):
                continue
            tag = self._page_type_labels.get(page_no)
            if tag is None:
                continue
            ptype = self._ptype(page_no)
            if hasattr(tag, "set_page_type"):
                tag.set_page_type(ptype)
            else:
                tag.setText(TYPE_LABEL.get(ptype, "?"))
                color = TYPE_COLOR.get(ptype, "#AAA")
                tag_bg = blend(color, 0.14, "#FFFFFF")
                tag.setStyleSheet(
                    f"background:{tag_bg};color:{color};border-radius:11px;"
                    "font-size:10px;font-weight:700;"
                )
        self._update_counts()
        self._update_stat_bar()

    def _auto_tag_page_types(self) -> None:
        """Explicit, conservative auto-tag; never changes page image sources."""
        if not self.page_images:
            notify(self, "请先导入页面，再使用自动标记。", "info")
            return
        updated, suggestions, changed = _propose_filename_page_types(
            self.page_images, self.page_overrides, self._auto_suggested
        )
        self.page_overrides = updated
        self._auto_suggested = suggestions
        self._refresh_page_type_styles(changed)
        # Trusted status can change even if the visual badge does not; persist
        # and notify downstream consumers of the refreshed OCR admission policy.
        self._persist_project_page_state(classification_only=True)
        self.types_changed.emit()
        notify(self, f"自动标记完成：{len(changed)} 页调整了类型，其余保持原标记。", "info")

    def _batch_tag(self, ttype):
        if not self.selected_pages:
            notify(self, "请先点选页面（可多选）", "info")
            return
        changed_pages = tuple(sorted(int(p) for p in self.selected_pages))
        for p in changed_pages:
            self.page_overrides[p] = ttype
            # 用户亲自选中并打了标——从"自动建议"升级成"确认过"。
            self._auto_suggested.discard(p)
        # High-frequency classification must be O(changed pages), not O(book).
        # Keep thumbnail widgets/pixmaps alive and only repaint their badges.
        self._refresh_page_type_styles(changed_pages)
        self.selected_pages.clear()
        self._refresh_selection_styles()
        self._persist_project_page_state(classification_only=True)
        self.types_changed.emit()

    def _select_all(self):
        self.selected_pages = set(range(1, len(self.page_images) + 1))
        self._refresh_selection_styles()

    def _clear_sel(self):
        self.selected_pages.clear()
        self._refresh_selection_styles()

    def _set_filter(self, ttype):
        self._current_filter = ttype
        for t, btn in self._filter_btns.items():
            btn.setChecked(t == ttype)
            if t == ttype:
                btn.setStyleSheet(
                    f"background:#FFFFFF;color:{ACC};padding:6px 14px;font-size:12px;"
                    "font-weight:700;border:1px solid #B9D3F6;border-radius:10px;"
                )
            else:
                btn.setStyleSheet(
                    f"background:transparent;color:{MUTED};padding:6px 10px;font-size:12px;"
                    "border:1px solid transparent;border-radius:10px;"
                )
        self._render()

    def _update_counts(self):
        counts = Counter(self._ptype(i + 1) for i in range(len(self.page_images)))
        total = len(self.page_images)
        for t, lbl in self._filter_counts.items():
            lbl.setText(str(total if t == "all" else counts.get(t, 0)))
        for t, btn in self._filter_btns.items():
            count = total if t == "all" else counts.get(t, 0)
            btn.setText(f"{_PAGE_FILTER_LABELS[t]} {count}")
            btn.setChecked(t == self._current_filter)
        # Apply the same selected-state styling on the first render/load.
        for t, btn in self._filter_btns.items():
            if t == self._current_filter:
                btn.setStyleSheet(
                    f"background:#FFFFFF;color:{ACC};padding:6px 14px;font-size:12px;"
                    "font-weight:700;border:1px solid #B9D3F6;border-radius:10px;"
                )
            else:
                btn.setStyleSheet(
                    f"background:transparent;color:{MUTED};padding:6px 10px;font-size:12px;"
                    "border:1px solid transparent;border-radius:10px;"
                )

    def _update_stat_bar(self):
        counts = Counter(self._ptype(i + 1) for i in range(len(self.page_images)))
        parts = []
        for t, l, c in PAGE_TYPES:
            n = counts.get(t, 0)
            if n > 0:
                # Use the exact same PAGE_TYPES palette as the tagging controls
                # and thumbnail badges. Only the dot is colored; text keeps the
                # neutral status-bar tone for readability.
                parts.append(
                    f'<span style="color:{c};font-weight:700">●</span> '
                    f'<span style="color:{MUTED}">{l} {n}页</span>'
                )
        self._stat_label.setTextFormat(Qt.RichText)
        self._stat_label.setText("&nbsp;&nbsp;&nbsp;".join(parts) if parts else "")

    def shutdown_cleanup(self) -> None:
        self._cancel_rubber_selection()
        self._load_generation += 1
        self._scan_process_generation += 1
        self._grid_build_generation += 1
        # Let an already queued page-state snapshot finish before process exit.
        # The writer is a non-daemon thread and exits after the queue drains.
        self._page_state_save_closed = True
        self._thumb_closed = True
        for timer_name in ("_visible_thumb_timer", "_grid_reflow_timer"):
            timer = getattr(self, timer_name, None)
            if timer is not None:
                timer.stop()
        self._load_signal_refs.clear()
        self._scan_signal_refs.clear()
        self._thumb_pending.clear()
        try:
            while True:
                self._thumb_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._thumb_queue.put_nowait(None)
        except queue.Full:
            pass
