"""Mark chapter evidence in source pixels; deliberately no editor for guessed text."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import hashlib
import math
import uuid

from PIL import Image
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from engine.manual_chapter_headings import (
    checked_marks, locate, read_project_marks, read_project_options, save_project_marks, suggest_detached,
)
from engine.page_ocr_policy import should_skip_page_ocr
from ui.localized_dialogs import LocalizedMessageBox as QMessageBox, current_ui_language
from ui.ocr.page_column_navigator import PageColumnIndex, PageColumnNavigator, PhysicalRegion


def tr3(zh, ja, en):
    return {"ja_JP": ja, "en_US": en}.get(current_ui_language(), zh)


def title():
    return tr3("框选章标题", "章見出しを囲む", "Mark headings")


def _box(bounds, size):
    x, y, w, h = bounds
    W, H = size
    return [max(0, round(x*W)), max(0, round(y*H)), min(W, round((x+w)*W)), min(H, round((y+h)*H))]


class HeadingCanvas(PageColumnNavigator):
    drawn = Signal(list)
    picked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pressed = None
        self.rubber = QRectF()
        self.boxes, self.suggestions = {}, []
        self.selected = ""
        self.setToolTip(tr3("左键框选或点选 · 中键拖动平移 · Ctrl+滚轮缩放",
                           "左ドラッグで選択 · 中ボタンで移動 · Ctrl+ホイールで拡大",
                           "Drag to draw, click to select · middle-drag to pan · Ctrl+wheel to zoom"))

    def _screen_box(self, box):
        x, y, r, b = box
        src = self._source_size
        # Match the rounded target actually drawn by PageColumnNavigator.
        target = QRectF(self._display_rect().toRect())
        sx, sy = target.width()/src.width(), target.height()/src.height()
        return QRectF(target.left()+x*sx, target.top()+y*sy, (r-x)*sx, (b-y)*sy)

    def _pixel_box(self, rect):
        target = QRectF(self._display_rect().toRect())
        rect = rect.intersected(target).intersected(self._available_rect())
        if rect.isEmpty():
            return None
        W, H = self._source_size.width(), self._source_size.height()
        sx, sy = W/target.width(), H/target.height()
        box = [max(0, math.floor((rect.left()-target.left())*sx)),
               max(0, math.floor((rect.top()-target.top())*sy)),
               min(W, math.ceil((rect.right()-target.left())*sx)),
               min(H, math.ceil((rect.bottom()-target.top())*sy))]
        return box if box[2]-box[0] >= 3 and box[3]-box[1] >= 3 else None

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._pixmap.isNull():
            return
        painter = QPainter(self)
        painter.setClipRect(self._available_rect())
        for box in self.suggestions:
            painter.setPen(QPen(QColor("#da7905"), 2, Qt.DashLine))
            painter.drawRect(self._screen_box(box).adjusted(-2,-2,2,2))
        for mid, box in self.boxes.items():
            color = QColor("#c42369" if mid == self.selected else "#008870")
            painter.setPen(QPen(color, 2.5 if mid == self.selected else 1.7))
            painter.drawRect(self._screen_box(box))
        if not self.rubber.isEmpty():
            painter.setPen(QPen(QColor("#c42369"), 2, Qt.DashLine))
            painter.fillRect(self.rubber, QColor(196, 35, 105, 25))
            painter.drawRect(self.rubber)
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if (not self._pixmap.isNull() and self._available_rect().contains(event.position())
                    and self._display_rect().contains(event.position())):
                self.pressed = QPointF(event.position())
                event.accept()
            return
        if self.pressed is None:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pressed is None:
            return super().mouseMoveEvent(event)
        self.rubber = QRectF(self.pressed, event.position()).normalized()
        self.update()
        event.accept()

    def wheelEvent(self, event):
        if self.pressed is None:
            super().wheelEvent(event)
        else:
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or self.pressed is None:
            return super().mouseReleaseEvent(event)
        rect = QRectF(self.pressed, event.position()).normalized()
        self.pressed, self.rubber = None, QRectF()
        self.update()
        event.accept()
        if rect.width()+rect.height() <= 4:
            for mid, box in self.boxes.items():
                if self._screen_box(box).adjusted(-3,-3,3,3).contains(event.position()):
                    self.picked.emit(mid)
                    return
            for box in self.suggestions:
                if self._screen_box(box).adjusted(-4,-4,4,4).contains(event.position()):
                    self.drawn.emit(list(box))
                    return
        else:
            box = self._pixel_box(rect)
            if box:
                self.drawn.emit(box)


def _index(documents):
    paths, regions, excluded = {}, {}, set()
    for doc in documents:
        index = PageColumnIndex(doc, ())
        for n, path in index.paths.items():
            paths.setdefault(n, path)
        for n, page_regions in index.regions_by_page.items():
            regions.setdefault(n, page_regions)
        for info in doc.pages:
            if should_skip_page_ocr(info.page_type):
                excluded.add(info.page_no)
        fallback = defaultdict(list)
        for block in doc.blocks:
            b = block.bbox
            if block.page not in regions and b and b.w > 0 and b.h > 0:
                fallback[block.page].append(PhysicalRegion(block.page, block.id, (b.x,b.y,b.w,b.h)))
        regions.update(fallback)
    return dict(sorted(paths.items())), regions, excluded


class HeadingDialog(QDialog):
    def __init__(self, documents, marks, current=0, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title())
        self.resize(880, 790)
        self.paths, self.regions, self.excluded = _index(documents)
        if not self.paths:
            raise ValueError(tr3("没有可读取的原始页", "元画像がありません", "No original page images available."))
        self.marks = checked_marks(marks)
        self.identities = {}
        self.invalid = set()
        self._resolve()
        self.redrawing = ""
        layout = QVBoxLayout(self)
        nav = QHBoxLayout()
        layout.addLayout(nav)
        def button(row, text, slot):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _checked=False: slot())
            row.addWidget(b)
            return b
        self.prev = button(nav, "‹", lambda: self.pages.setCurrentIndex(self.pages.currentIndex()-1))
        self.pages = QComboBox()
        for n in self.paths:
            self.pages.addItem(f"P{n:03d}", n)
        nav.addWidget(self.pages)
        self.next = button(nav, "›", lambda: self.pages.setCurrentIndex(self.pages.currentIndex()+1))
        self.hint_button = button(nav, tr3("查找本页漏框", "未検出候補", "Suggest missed"),
                                  self.suggest)
        nav.addStretch(1)
        self.canvas = HeadingCanvas()
        button(nav, "−", lambda: self.canvas.zoom_by(.8))
        button(nav, tr3("适窗", "全体", "Fit"), self.canvas.fit_to_window)
        button(nav, "+", lambda: self.canvas.zoom_by(1.25))
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        layout.addWidget(self.canvas, 1)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.mark_list = QComboBox()
        controls.addWidget(self.mark_list, 1)
        self.redraw_button = button(controls, tr3("重画选框", "描き直す", "Redraw"), self.redraw)
        self.delete_button = button(controls, tr3("删除选框", "枠を削除", "Delete"), self.remove)
        self.footer = QLabel(tr3("随新裁决包导出原图裁片，不改 OCR。已锁定的旧包请重新导出。",
                               "新しい判定パックに切り抜きを追加。OCR は不変。既存パックは再出力してください。",
                               "Crops travel with new review packs. OCR stays untouched. Re-export older locked packs."))
        self.footer.setWordWrap(True)
        layout.addWidget(self.footer)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText(tr3("保存标记", "保存", "Save marks"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr3("取消", "キャンセル", "Cancel"))
        buttons.accepted.connect(self.commit)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.canvas.drawn.connect(self.add)
        self.canvas.picked.connect(self.select)
        self.mark_list.activated.connect(lambda i: self.select(self.mark_list.itemData(i)))
        self.pages.setCurrentIndex(max(0, self.pages.findData(current)))
        self.pages.currentIndexChanged.connect(self.change_page)
        self.change_page()

    def identity(self, n):
        if n not in self.identities:
            path = self.paths[n]
            with open(path, "rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
                f.seek(0)
                with Image.open(f) as img:
                    size = list(img.size)
            self.identities[n] = dict(page_number=n, source_sha256=digest, size=size)
        return self.identities[n]

    def _resolve(self):
        # Usually touches only marked pages. Only a mismatched page number
        # triggers a search over the remaining page hashes after reordering.
        hashes = defaultdict(list)
        for m in self.marks:
            n = m["page_number"]
            if n in self.paths:
                self.identity(n)
            if not locate(m,self.identities,hashes) and not hashes:
                for k in self.paths:
                    p = self.identity(k)
                    hashes[p["source_sha256"]].append(p)
            p = locate(m, self.identities, hashes)
            if p is None or p["page_number"] in self.excluded:
                self.invalid.add(m["id"])
            else:
                m["page_number"] = p["page_number"]

    def change_page(self, *_):
        self.number = self.pages.currentData()
        n = self.number
        self.redrawing = ""
        self.canvas.pressed, self.canvas.rubber = None, QRectF()
        self.canvas.suggestions = []
        self.prev.setEnabled(self.pages.currentIndex() > 0)
        self.next.setEnabled(self.pages.currentIndex()+1 < self.pages.count())
        try:
            self.identity(n)
        except (OSError, ValueError) as exc:
            self.canvas.set_page("")
            self.canvas.setEnabled(False)
            self.hint_button.setEnabled(False)
            self.info.setText(str(exc))
            self.refresh()
            return
        self.canvas.set_page(self.paths[n], self.regions.get(n, ()))
        self.canvas.fit_to_window()
        allowed = n not in self.excluded and not self.canvas._pixmap.isNull()
        self.canvas.setEnabled(allowed)
        self.hint_button.setEnabled(allowed)
        self.info.setText(tr3("左键拖出标题框，点击已有框可编辑；Ctrl+滚轮缩放，中键平移。",
                             "左ドラッグで見出しを囲む。既存の枠はクリックで選択。Ctrl+ホイールで拡大、中ボタンで移動。",
                             "Drag to mark, click to select · Ctrl+wheel to zoom · middle-drag to pan")
                          if allowed else tr3("非正文或无可用原图，不能建框。", "対象外または画像なし。", "Excluded page or no readable image."))
        self.refresh()

    def refresh(self, selected=""):
        self.mark_list.clear()
        self.mark_list.addItem(tr3("全部标记", "全マーク", "All marks")+f" ({len(self.marks)})", "")
        self.canvas.boxes = {}
        for m in sorted(self.marks,key=lambda item:(item["page_number"],-item["box_xyxy"][0])):
            n, mid, box = m["page_number"], m["id"], m["box_xyxy"]
            if n == self.number and mid not in self.invalid:
                self.canvas.boxes[mid] = box
            x,y,r,b = box
            prefix = "⚠ " if mid in self.invalid else ""
            self.mark_list.addItem(f"{prefix}P{n:03d} · {x},{y} → {r},{b}", mid)
        self.mark_list.setCurrentIndex(max(0,self.mark_list.findData(selected)))
        self.canvas.selected = selected
        self.redraw_button.setEnabled(bool(selected) and selected not in self.invalid)
        self.delete_button.setEnabled(bool(selected))
        self.canvas.update()

    def select(self, mid):
        self.redrawing = ""
        mark = next((m for m in self.marks if m["id"]==mid), None)
        if mark and mid not in self.invalid:
            self.pages.setCurrentIndex(self.pages.findData(mark["page_number"]))
        self.refresh(mid)

    def add(self, box):
        if not self.canvas.isEnabled():
            return
        if any(box == b and i != self.redrawing for i,b in self.canvas.boxes.items()):
            return
        try:
            page = self.identity(self.number)
        except (OSError, ValueError) as exc:
            self.info.setText(str(exc))
            return
        if page["size"] != [self.canvas._source_size.width(),self.canvas._source_size.height()]:
            self.info.setText(tr3("原图已变更，请重开。","元画像が変わりました。","Source changed. Reopen."))
            return
        mid = self.redrawing or uuid.uuid4().hex
        self.marks = [m for m in self.marks if m["id"]!=mid]
        self.marks.append({**page,"id":mid,"box_xyxy":list(box)})
        self.redrawing = ""
        self.canvas.suggestions = [b for b in self.canvas.suggestions if b!=box]
        self.info.setText(tr3("已框选，保存后随新裁决包送审。","保存後、新規判定パックに追加します。","Marked. Save to include in new review packs."))
        self.refresh(mid)

    def redraw(self):
        self.redrawing = self.canvas.selected
        self.info.setText(tr3("拖动新框替换所选标记。","新しい枠を描いて置換。","Drag a new box to replace the selected mark."))

    def remove(self):
        mid = self.canvas.selected
        self.marks = [m for m in self.marks if m["id"]!=mid]
        self.invalid.discard(mid)
        self.redrawing = ""
        self.refresh()

    def suggest(self):
        self.redrawing = ""
        try:
            size = self.identity(self.number)["size"]
            boxes = [_box(r.bbox,size) for r in self.regions.get(self.number, ())]
            with Image.open(self.paths[self.number]) as im:
                self.canvas.suggestions = suggest_detached(im,boxes+list(self.canvas.boxes.values()))
        except (ImportError, OSError, ValueError) as exc:
            self.info.setText(str(exc))
            return
        self.canvas.update()
        self.info.setText(tr3("点击橙色虚框确认为章标题；不点不会导出。",
                             "オレンジの点線をクリックして確定。未選択は出力しません。",
                             "Click an orange suggestion to mark it. Ignored hints are not exported.")
                          if self.canvas.suggestions else tr3("未找到新候选，仍可手动画框。","候補なし。手動で追加できます。","No hints. You can still draw a box."))

    def commit(self):
        if self.invalid:
            self.info.setText(tr3("请先删除带 ⚠ 的失效框，再重新标记。","⚠ の無効な枠を削除してください。","Remove stale ⚠ marks before saving."))
            return
        try:
            checked_marks(self.marks)
            for n in {m["page_number"] for m in self.marks}:
                with open(self.paths[n], "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != self.identity(n)["source_sha256"]:
                        raise ValueError(tr3("原图已变更，请重开。","元画像が変わりました。","Source changed. Reopen."))
        except (ValueError, OSError) as exc:
            self.info.setText(str(exc))
            return
        self.accept()


def toggle_text():
    return tr3("启用章框", "章枠を有効化", "Heading boxes")


def sync_controls(tab, enabled):
    """Only the editor is opt-in. A stored mark remains a mandatory review item."""
    tab._manual_heading_enabled = enabled is True
    count = len(getattr(tab, "_manual_headings", []))
    hint = tr3(
        f"仅此项目。关闭后隐藏画框和提示；已有 {count} 个框仍随裁决包导出。要取消送审，请先启用并删除对应框。",
        f"このプロジェクトのみ。オフにしても保存済みの {count} 件は出力されます。不要な枠は編集画面で削除してください。",
        f"This project only. Switching off hides editing and suggestions. All {count} saved boxes are still exported; delete unwanted boxes in the editor.",
    )
    for name in ("_heading_toggle", "_column_heading_toggle", "_heading_toggle_action"):
        toggle = getattr(tab, name, None)
        if toggle is not None:
            old = toggle.blockSignals(True)
            try:
                toggle.setChecked(tab._manual_heading_enabled)
                toggle.setToolTip(hint)
            finally:
                toggle.blockSignals(old)
    for name in ("_mark_chapter_btn", "_column_heading_btn", "_heading_editor_action"):
        button = getattr(tab, name, None)
        if button is not None:
            button.setEnabled(tab._manual_heading_enabled)
            button.setVisible(tab._manual_heading_enabled)


def load_controls(tab, enabled=False):
    from ui.ocr.full_review_exchange import _local_project
    try:
        tab._manual_headings, enabled = read_project_options(
            _local_project(tab), getattr(tab, "_manual_headings", []), enabled
        )
    except (ValueError, OSError):
        # Corrupt sidecars are never overwritten. Opening/exporting will
        # display the specific problem; do not block unrelated OCR inspection.
        enabled = False
    sync_controls(tab, enabled)


def toggle_headings(tab, enabled):
    from ui.ocr.full_review_exchange import _local_project
    try:
        project = _local_project(tab)
        marks = read_project_marks(project, getattr(tab, "_manual_headings", []))
        tab._manual_headings = save_project_marks(project, marks, enabled=enabled)
    except (ValueError, OSError) as exc:
        sync_controls(tab, getattr(tab, "_manual_heading_enabled", False))
        QMessageBox.warning(tab, title(), str(exc))
        return
    sync_controls(tab, enabled)
    tab.adjudication_checkpoint_requested.emit()


def open_headings(tab):
    from ui.ocr.full_review_exchange import _local_project
    if not getattr(tab, "_manual_heading_enabled", False):
        return
    if getattr(tab, "_full_review_worker_busy", False):
        QMessageBox.warning(tab,title(),tr3("请等待本次导出结束。","出力完了までお待ちください。","Wait for the current export."))
        return
    try:
        docs = (getattr(tab, "_initial_payload", None) or {}).get("documents") or getattr(tab,"_documents",[])
        project = _local_project(tab)
        marks = read_project_marks(project, getattr(tab,"_manual_headings",[]))
        dialog = HeadingDialog(docs, marks, getattr(tab,"_page_nav_current_page",0), tab)
        try:
            if dialog.exec() != QDialog.Accepted:
                return
            if read_project_marks(project, getattr(tab,"_manual_headings",[]))!=marks:
                raise ValueError(tr3("标记已从其他窗口修改，请重开。","別の画面で変更されました。","Marks changed in another window. Reopen."))
            tab._manual_headings = save_project_marks(project,dialog.marks,enabled=True)
            sync_controls(tab, True)
            tab.adjudication_checkpoint_requested.emit()
        finally:
            dialog.deleteLater()
    except (ValueError,OSError) as exc:
        QMessageBox.warning(tab,title(),str(exc))
