"""Existing menu's source-completeness task; no dashboard or automatic edits."""
from pathlib import Path
import json
from PySide6.QtCore import QThread,Signal,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QLabel,QLineEdit,QPushButton,QHBoxLayout,QFileDialog,QProgressBar,QMessageBox,QCheckBox)
from engine.native_book_inventory import inventory,export_queries
from engine.native_inventory_review import make_review_packet,apply_geometry_decisions

class InventoryThread(QThread):
    progress=Signal(int,int,str);done=Signal(object);failed=Signal(str)
    def __init__(self,source,out,manifest,export,parent=None):super().__init__(parent);self.args=(source,out,manifest);self.export=export
    def on_progress(self,i,n,name):
        self.progress.emit(i,n,name)
        if self.isInterruptionRequested():raise InterruptedError('已停止；已完成页可继续使用')
    def run(self):
        try:
            r=inventory(*self.args,progress=self.on_progress)
            if self.export:export_queries(self.args[0],self.args[1])
            self.done.emit(r)
        except Exception as e:self.failed.emit(str(e))

class NativeBookInventoryDialog(QDialog):
    def __init__(self,parent=None,project=None):
        super().__init__(parent);self.setWindowTitle('整卷原图字格与墨迹审计');self.resize(720,330);self.worker=None
        self.source=QLineEdit(str(project or ''));self.out=QLineEdit(str(Path(project)/'artifacts'/'native_book_inventory') if project else '');self.manifest=QLineEdit('');self.export=QCheckBox('导出无标签原生字形查询库（不写正式字库）');self.export.setChecked(True)
        layout=QVBoxLayout(self);label=QLabel('独立原图覆盖检查：不读取 OCR 文字或电子版。未覆盖、特殊版面和冲突均保留待核；不修改现有 OCR 或 EPUB。');label.setWordWrap(True);layout.addWidget(label)
        form=QFormLayout();layout.addLayout(form)
        def row(name,field,action):
            r=QHBoxLayout();r.addWidget(field,1);b=QPushButton('选择…');b.clicked.connect(action);r.addWidget(b);form.addRow(name,r)
        row('单本项目 / 原图目录',self.source,lambda:self.choose_dir(self.source));row('审计输出目录',self.out,lambda:self.choose_dir(self.out));row('版面配置 JSON（可选）',self.manifest,self.choose_manifest);layout.addWidget(self.export)
        buttons=QHBoxLayout();layout.addLayout(buttons);self.start_button=QPushButton('扫描 / 继续');self.stop_button=QPushButton('停止');self.stop_button.setEnabled(False);self.review_button=QPushButton('导出原图复核包');self.import_button=QPushButton('导入版面核准');self.open_button=QPushButton('打开输出目录')
        for b in (self.start_button,self.stop_button,self.review_button,self.import_button,self.open_button):buttons.addWidget(b)
        self.start_button.clicked.connect(self.start);self.stop_button.clicked.connect(lambda:self.worker.requestInterruption() if self.worker else None);self.review_button.clicked.connect(self.review);self.import_button.clicked.connect(self.import_review);self.open_button.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(self.out.text())))
        self.progress=QProgressBar();layout.addWidget(self.progress);self.status=QLabel('优先先按本书版面框选，框外墨迹仍会纳入待核。');self.status.setWordWrap(True);layout.addWidget(self.status)
    def choose_dir(self,field):
        p=QFileDialog.getExistingDirectory(self,'选择目录',field.text());
        if p:field.setText(p)
    def choose_manifest(self):
        p,_=QFileDialog.getOpenFileName(self,'选择版面配置','','JSON (*.json)');
        if p:self.manifest.setText(p)
    def spec(self):return json.loads(Path(self.manifest.text()).read_text(encoding='utf-8')) if self.manifest.text().strip() else {}
    def start(self):
        try:
            if self.worker and self.worker.isRunning():return
            if not self.source.text().strip() or not self.out.text().strip():raise ValueError('请选择原图及独立输出目录')
            self.worker=InventoryThread(self.source.text(),self.out.text(),self.spec(),self.export.isChecked(),self);self.worker.progress.connect(self.update_progress);self.worker.done.connect(self.finished_report);self.worker.failed.connect(self.error);self.worker.finished.connect(self.enable_buttons);self.start_button.setEnabled(False);self.stop_button.setEnabled(True);self.review_button.setEnabled(False);self.import_button.setEnabled(False);self.worker.start()
        except Exception as e:self.error(str(e))
    def update_progress(self,i,n,name):self.progress.setMaximum(n);self.progress.setValue(i);self.status.setText(f'{i}/{n} · {name}')
    def finished_report(self,r):self.status.setText(f"原图 {r['audited_pages']}/{r['source_pages']} · 候选字格 {r['candidate_cells']} · 补充区域 {r['column_proposals']}（归并 {r.get('proposal_groups',r['column_proposals'])} 组） · 边界恢复 {r.get('recovered_slots',0)} · 振假名轨道 {r.get('ruby_track_reviews',0)} · 接触字形 {r.get('contact_split_reviews',0)} · 待核页 {r['pages_needing_review']}。仅完成几何审计，不代表正文已识别或通过终审。")
    def enable_buttons(self):self.start_button.setEnabled(True);self.stop_button.setEnabled(False);self.review_button.setEnabled(True);self.import_button.setEnabled(True)
    def error(self,e):self.status.setText(str(e));QMessageBox.warning(self,'原图审计',str(e))
    def review(self):
        try:
            p,_=QFileDialog.getSaveFileName(self,'保存原图复核包',str(Path(self.out.text())/'geometry_review.zip'),'ZIP (*.zip)')
            if p:self.status.setText(str(make_review_packet(self.source.text(),self.out.text(),p)))
        except Exception as e:self.error(str(e))
    def import_review(self):
        try:
            p,_=QFileDialog.getOpenFileName(self,'选择已核准的版面决策','','JSON (*.json)')
            if not p:return
            m=apply_geometry_decisions(self.source.text(),self.out.text(),self.spec(),json.loads(Path(p).read_text(encoding='utf-8')));dest=Path(self.out.text())/'reviewed_geometry.json';dest.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8');self.manifest.setText(str(dest));self.status.setText('版面核准已读取；再次扫描重新对账。')
        except Exception as e:self.error(str(e))
    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():event.ignore();self.worker.requestInterruption()
        else:super().closeEvent(event)
