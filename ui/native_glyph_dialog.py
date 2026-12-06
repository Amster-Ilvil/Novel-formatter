"""Native Glyph workbench. Local-only; no API, no mutation of OCR project."""
from pathlib import Path
import base64,json
from PySide6.QtCore import Qt,QThread,Signal,QUrl
from PySide6.QtGui import QImage,QPixmap,QDesktopServices
from PySide6.QtWidgets import (QApplication,QDialog,QFileDialog,QMessageBox,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QLineEdit,QPushButton,QSpinBox,QListWidget,QSplitter,QPlainTextEdit,QInputDialog,QProgressBar)
from core.native_glyph_workspace import load_bank,export_packet,read,dump
from core.native_glyph_series import GlyphSeries

class ScanThread(QThread):
    progress=Signal(int,int,str);result=Signal(object);failed=Signal(str)
    def __init__(self,args,parent):super().__init__(parent);self.args=args
    def run(self):
        try:self.result.emit(self.args[0].scan(self.args[1],first=self.args[2],last=self.args[3],progress=self.progress.emit,expected_binding=self.args[4],page_names=self.args[5]))
        except Exception as e:self.failed.emit(str(e))

class ValidationThread(QThread):
    result=Signal(object);failed=Signal(str)
    def __init__(self,task,decisions,bank,fonts,output,parent):super().__init__(parent);self.task=task;self.decisions=decisions;self.bank=bank;self.fonts=fonts;self.output=output
    def run(self):
        try:
            from core.native_glyph_validation import review_labels
            r=review_labels(self.task,self.decisions,load_bank(self.bank),self.fonts);dump(Path(self.output)/'label_validation.json',r);self.result.emit(r)
        except Exception as e:self.failed.emit(str(e))

class PublicationThread(QThread):
    result=Signal(object);failed=Signal(str)
    def __init__(self,fn,parent):super().__init__(parent);self.fn=fn
    def run(self):
        try:self.result.emit(self.fn())
        except Exception as e:self.failed.emit(str(e))

class NativeGlyphDialog(QDialog):
    def __init__(self,parent=None,*,manager):
        super().__init__(parent);self.setWindowTitle('Native Glyph · 原生活字识别');self.resize(1050,760);self.worker=None;self.task=None;self.pending={};self.review_bank=None;self.review_output=None;self.validation_worker=None;self.validation_rows={};self.publication_worker=None;self.publication_result=None;self.service=GlyphSeries(manager.workspace_root);self.project,self.bank_path,self.output_path,self.binding=self.service.context(manager.active_project)
        layout=QVBoxLayout(self);layout.addWidget(QLabel('本地识别 · Ruby 只隔离 · 每个系列独立字库 · 未知印章需核准'))
        layout.addWidget(QLabel('旧版原生竖排版面及 OCR 物理列自适应收集。新版面须先完成 OCR；保持原像素，未知切分须核查。'))
        form=QFormLayout();layout.addLayout(form)
        self.source=QLineEdit(str(self.project));self.bank=QLineEdit(str(self.bank_path));self.out=QLineEdit(str(self.output_path))
        self.buttons=[]
        for label,field in [('当前单本项目',self.source),('系列共享字库（自动）',self.bank),('本卷输出目录（自动）',self.out)]:
            field.setReadOnly(True);form.addRow(label,field)
        range_row=QHBoxLayout();self.first=QSpinBox();self.last=QSpinBox()
        for x in (self.first,self.last):x.setRange(0,999999);x.setSpecialValueText('不限');range_row.addWidget(x)
        form.addRow('原图编号：起始 / 结束（均不限时优先使用 OCR 正文分类）',range_row)
        bar=QHBoxLayout();layout.addLayout(bar)
        for name,cb in [('本地扫描',self.start),('恢复输出任务',self.restore),('导出待核准 ZIP',self.export),('导入 GPT 核准 JSON',self.import_labels),('本地字体校验',self.validate),('保存核准并重扫',self.commit),('查看竖排正文',self.preview)]:
            b=QPushButton(name);b.clicked.connect(cb);bar.addWidget(b);self.buttons.append(b)
        pub=QHBoxLayout();layout.addLayout(pub)
        for name,cb in [('导出全文校勘 ZIP（核字完成后）',self.export_publication),('导回校勘 JSON 并生成 EPUB',self.apply_publication)]:
            b=QPushButton(name);b.clicked.connect(cb);pub.addWidget(b);self.buttons.append(b)
        self.progress=QProgressBar();layout.addWidget(self.progress);self.status=QLabel('已关联工作区系列。首次扫描自动建立字库。');self.status.setWordWrap(True);layout.addWidget(self.status)
        split=QSplitter();layout.addWidget(split,1);self.items=QListWidget();split.addWidget(self.items);self.items.currentRowChanged.connect(self.select)
        detail=QWidget();dv=QVBoxLayout(detail);split.addWidget(detail);self.image=QLabel();self.image.setAlignment(Qt.AlignmentFlag.AlignCenter);imgs=QHBoxLayout();dv.addLayout(imgs);imgs.addWidget(self.image,1);self.context_image=QLabel();self.context_image.setAlignment(Qt.AlignmentFlag.AlignCenter);imgs.addWidget(self.context_image,1);self.context=QPlainTextEdit();self.context.setReadOnly(True);dv.addWidget(self.context,1)
        lr=QHBoxLayout();dv.addLayout(lr);self.label=QLineEdit();self.label.setPlaceholderText('确认字符（可输入组合符号）');lr.addWidget(self.label)
        for name,cb in [('确认此印章',self.approve),('撤销此核准',self.undo),('复制字符',self.copy)]:
            b=QPushButton(name);b.clicked.connect(cb);lr.addWidget(b);self.buttons.append(b)
        split.setSizes([360,650]);self.label.returnPressed.connect(self.approve)
        if (self.output_path/'glyph_task.json').exists():
            try:self.service.task_context(self.project)
            except ValueError:self.status.setText('旧任务归属已变化，请重新扫描。')
            else:self.restore()
    def error(self,e):QMessageBox.warning(self,'Native Glyph',str(e))
    def start(self):
        try:
            if self.worker and self.worker.isRunning():return
            if self.service.context(self.project)[3]!=self.binding:raise ValueError('系列归属或开关已变化，请关闭并重新打开工作台')
            names=None
            if not self.first.value() and not self.last.value():
                from core.native_glyph_publication import _manager,_source_doc,body_pages
                m=_manager(self.service,self.project)
                if m.load_current_stage_document():names=[n for _,n in body_pages(_source_doc(m)[1])]
            args=(self.service,self.project,self.first.value() or None,self.last.value() or None,self.binding,names)
            if args[2] and args[3] and args[2]>args[3]:raise ValueError('页码范围不正确')
            if self.pending and QMessageBox.question(self,'重新扫描','未保存核准将丢失，继续？')!=QMessageBox.StandardButton.Yes:return
            self.pending={};self.task=None;self.items.clear();self.validation_rows={}
            self.worker=ScanThread(args,self);self.worker.progress.connect(self.on_progress);self.worker.result.connect(self.scan_done);self.worker.failed.connect(self.error);self.worker.finished.connect(self.task_finished)
            for b in self.buttons:b.setEnabled(False)
            for w in (self.source,self.bank,self.out,self.first,self.last):w.setEnabled(False)
            self.worker.start()
        except Exception as e:self.error(e)
    def on_progress(self,i,n,name):self.progress.setMaximum(n);self.progress.setValue(i);self.status.setText('正在扫描 '+name)
    def task_finished(self):
        for b in self.buttons:b.setEnabled(True)
        for w in (self.source,self.bank,self.out,self.first,self.last):w.setEnabled(True)
    def scan_done(self,stats):self.restore();self.status.setText(f"扫描 {stats['pages']} 页 / {stats['regions']} 区间；匹配 {stats['matched']}；原始未知指纹 {stats['unknown_shapes']} 种 / 待核准组 {stats.get('review_items',stats['unknown_shapes'])} 种；历史独立OCR差异列 {stats['independent_difference_columns']}；跳过 {len(stats['skipped'])} 页。正文为草稿，仍需审计。")
    def restore(self):
        try:
            bank,out,self.task,b=self.service.task_context(self.project);self.review_bank=str(bank);self.review_output=str(out);self.pending={};self.validation_rows={};self.items.clear()
            sess=Path(self.out.text())/'local_session.json'
            if sess.exists():
                state=read(sess);self.first.setValue(state.get('first') or 0);self.last.setValue(state.get('last') or 0)
            f=Path(self.out.text())/'pending_review.json'
            if f.exists():
                d=read(f)
                if d.get('task_id')==self.task['task_id']:self.pending={r['id']:r['reference'] for r in d.get('decisions',[]) if r.get('approved') is True}
            for i,r in enumerate(self.task['items']):self.items.addItem(f"待确认 · {self.pending[r['id']]}" if r['id'] in self.pending else f"{i+1:04d} · {r['width']}×{r['height']} · {r.get('group_count',r['count'])}处 · {r.get('group_hint','')}")
            if self.items.count():self.items.setCurrentRow(0)
        except Exception as e:self.error(e)
    def select(self,i):
        if self.task is None or i<0:return
        r=self.task['items'][i];data=base64.b64decode(r['gray_base64']);im=QImage(data,r['width'],r['height'],r['width'],QImage.Format.Format_Grayscale8).copy();self.image.setPixmap(QPixmap.fromImage(im).scaled(200,200,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.FastTransformation));self.context.setPlainText(json.dumps({'examples':r['examples'],'group_count':r.get('group_count',r['count']),'variant_count':r.get('variant_count',1),'group_hint':r.get('group_hint',''),'group_policy':r.get('group_policy','exact'),'local_validation':self.validation_rows.get(r['id'],{})},ensure_ascii=False,indent=2));self.label.setText(self.pending.get(r['id'],''));self.context_image.clear()
        if r.get('context_png_base64'):
            p=QPixmap();p.loadFromData(base64.b64decode(r['context_png_base64']));self.context_image.setPixmap(p.scaled(200,260,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.FastTransformation))
    def approve(self):
        i=self.items.currentRow()
        if self.task is None or i<0:return
        r=self.task['items'][i];v=self.label.text().strip()
        if not v:return
        self.pending[r['id']]=v;self.save_pending();self.items.item(i).setText(f"✓ {v} · {r['count']}处");self.items.setCurrentRow(min(i+1,self.items.count()-1))
    def undo(self):
        i=self.items.currentRow()
        if self.task is None or i<0:return
        r=self.task['items'][i];self.pending.pop(r['id'],None);self.save_pending();self.items.item(i).setText(f"{i+1:04d} · {r['width']}×{r['height']} · {r.get('group_count',r['count'])}处 · {r.get('group_hint','')}");self.label.clear()
    def copy(self):QApplication.clipboard().setText(self.label.text())
    def export(self):
        try:
            self.service.task_context(self.project)
            start=0;count=None
            if self.task and len(self.task['items'])>500:
                total=len(self.task['items']);first,ok=QInputDialog.getInt(self,'核字批次','起始序号（从1开始）',1,1,total)
                if not ok:return
                count,ok=QInputDialog.getInt(self,'核字批次','本批数量',min(400,total-first+1),1,total-first+1)
                if not ok:return
                start=first-1
            p,_=QFileDialog.getSaveFileName(self,'导出仅未知印章','','ZIP (*.zip)')
            if p:self.status.setText(f'已导出 {export_packet(self.out.text(),p,start=start,count=count)} 组待核准印章；多个批次可导入后统一保存。')
        except Exception as e:self.error(e)
    def import_labels(self):
        try:
            self.service.task_context(self.project)
            if not self.task:raise ValueError('请先恢复本卷任务')
            p,_=QFileDialog.getOpenFileName(self,'导入核准 JSON','','JSON (*.json)')
            if not p:return
            d=read(p);valid={r['id']:i for i,r in enumerate(self.task['items'])}
            if d.get('task_id')!=self.task['task_id']:raise ValueError('任务不一致')
            incoming={}
            for r in d['decisions']:
                if r.get('approved') is True:
                    if r['id'] not in valid or r['id'] in incoming and incoming[r['id']]!=r['reference']:raise ValueError('无效或冲突印章')
                    incoming[r['id']]=r['reference']
            self.pending.update(incoming);self.save_pending()
            for k,v in incoming.items():self.items.item(valid[k]).setText(f'待确认 · {v}')
            self.status.setText(f'已读取 {len(incoming)} 种候选；请核对后保存，不会自动写入字库')
            self.select(self.items.currentRow())
        except Exception as e:self.error(e)
    def decisions(self):return {'task_id':self.task['task_id'],'decisions':[{'id':k,'reference':v,'approved':True} for k,v in self.pending.items()]}
    def save_pending(self):
        if self.task and self.review_output:dump(Path(self.review_output)/'pending_review.json',self.decisions())
    def validate(self):
        try:
            self.service.task_context(self.project)
            if not self.task or not self.pending:raise ValueError('先核字或导入候选标签')
            fonts,_=QFileDialog.getOpenFileNames(self,'选择本地日文字体（取消则仅比较原生字库）','','字体 (*.ttc *.ttf *.otf)')
            self.validation_worker=ValidationThread(self.task,self.decisions(),self.bank.text(),fonts,self.out.text(),self);self.validation_worker.result.connect(self.validation_done);self.validation_worker.failed.connect(self.error);self.validation_worker.finished.connect(self.task_finished)
            for b in self.buttons:b.setEnabled(False)
            for w in (self.source,self.bank,self.out,self.first,self.last):w.setEnabled(False)
            self.status.setText('本地字体与笔画拓扑校验中；不自动核准标签。');self.validation_worker.start()
        except Exception as e:self.error(e)
    def validation_done(self,r):
        self.validation_rows={v['id']:v for v in r['rows']};self.status.setText(f"已检查 {r['reviewed']} 种候选；{r.get('flagged',0)} 种存在复核警告。校验仅为辅助，不能替代核字。")
        for i,v in enumerate(self.task['items']):
            if self.validation_rows.get(v['id'],{}).get('warnings'):self.items.item(i).setText('复核警告 · '+self.pending.get(v['id'],''))
        self.select(self.items.currentRow())
    def commit(self):
        try:
            if not self.task or not self.pending:raise ValueError('没有已选核准')
            if self.review_bank!=self.bank.text() or self.review_output!=self.out.text():raise ValueError('字库或输出目录已变更，请先恢复任务')
            if QMessageBox.question(self,'永久字库',f'确认 {len(self.pending)} 种印章均完整且标签正确？写入后将跨卷复用。')!=QMessageBox.StandardButton.Yes:return
            d=self.decisions()
            r=self.service.apply(self.project,d,confirm=True);self.pending={};self.save_pending();self.status.setText(f"新增 {r['added']} 种，字库共 {r['bank_size']} 种。")
            self.start()
        except Exception as e:self.error(e)
    def preview(self):
        try:
            from core.native_glyph_workspace import export_reader
            p=export_reader(self.out.text());QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.resolve())))
        except Exception as e:self.error(e)
    def _publication_job(self,fn,done):
        if self.busy():return
        self.publication_worker=PublicationThread(fn,self);self.publication_worker.result.connect(done);self.publication_worker.failed.connect(self.error);self.publication_worker.finished.connect(self.task_finished)
        for b in self.buttons:b.setEnabled(False)
        for w in (self.first,self.last):w.setEnabled(False)
        self.status.setText('正在处理全文校勘任务…');self.publication_worker.start()
    def export_publication(self):
        from core.native_glyph_publication import export_publication
        p,_=QFileDialog.getSaveFileName(self,'导出全文校勘包','','ZIP (*.zip)')
        if p:self._publication_job(lambda:export_publication(self.service,self.project,p),lambda r:self.status.setText(f"已导出 {r['patches']} 个段落候选、{r['audits']} 个审计位置；请逐条核准。"))
    def apply_publication(self):
        from core.native_glyph_publication import apply_publication
        p,_=QFileDialog.getOpenFileName(self,'导回完整校勘 JSON','','JSON (*.json)')
        if not p:return
        target,_=QFileDialog.getSaveFileName(self,'生成新的校勘 EPUB','','EPUB (*.epub)')
        if not target:return
        if QMessageBox.question(self,'确认全文校勘','确认全部裁决及审计均已核图？将保存为新的正文阶段并生成 EPUB，原始 OCR 不改动。')!=QMessageBox.StandardButton.Yes:return
        self._publication_job(lambda:apply_publication(self.service,self.project,p,target,confirm=True),self.publication_done)
    def publication_done(self,r):
        self.publication_result=r;self.status.setText(f"已生成 EPUB：{r['chapters']} 章，{r['applied']} 个段落修订。重新打开当前项目即可加载新正文阶段。")
    def busy(self):return bool((self.worker and self.worker.isRunning()) or (self.validation_worker and self.validation_worker.isRunning()) or (self.publication_worker and self.publication_worker.isRunning()))
    def reject(self):
        if self.busy():self.status.setText('任务进行中，请在完成后关闭。');return
        super().reject()
    def closeEvent(self,event):
        if self.busy():event.ignore();self.status.setText('任务进行中，请在完成后关闭。');return
        super().closeEvent(event)
