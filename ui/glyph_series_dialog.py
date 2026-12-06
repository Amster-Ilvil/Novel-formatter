"""Workspace series management; no arbitrary bank-path selection."""
from pathlib import Path
import time,uuid
from PySide6.QtCore import QThread,Signal
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,
    QPushButton,QCheckBox,QInputDialog,QFileDialog,QMessageBox,QListWidget)
from core.native_glyph_series import GlyphSeries
from core.native_glyph_workspace import read

class CollectThread(QThread):
    result=Signal(object);failed=Signal(str)
    def __init__(self,workspace,project,parent,*,candidate=False,second=None):super().__init__(parent);self.workspace=workspace;self.project=project;self.candidate=candidate;self.second=second
    def run(self):
        try:
            if self.second is not None:
                from tools.native_glyph_second_pass import run_from_epub
                _,r=run_from_epub(self.project,*self.second);r["output"]=str(self.second[2]);self.result.emit(r)
            elif self.candidate:
                from core.native_glyph_candidate_store import collect_project
                self.result.emit(collect_project(self.workspace,self.project,require_enabled=False))
            else:
                from core.native_glyph_publication import auto_collect
                self.result.emit(auto_collect(self.workspace,self.project))
        except Exception as e:self.failed.emit(str(e))

class GlyphSeriesDialog(QDialog):
    def __init__(self,manager,parent=None):
        super().__init__(parent);self.service=GlyphSeries(manager.workspace_root);self.manager=manager;self.setWindowTitle('工作区 · 系列与字形库');self.resize(760,520)
        layout=QVBoxLayout(self);layout.addWidget(QLabel('系列字库默认关闭。只有加入已启用系列的单本，才能在原生活字处理时收集和核准新字形。'))
        path=QLabel(str(self.service.root));path.setWordWrap(True);layout.addWidget(path)
        form=QFormLayout();layout.addLayout(form);self.series=QComboBox();self.book=QComboBox();self.enabled=QCheckBox('启用本系列字形库收集与复用');self.members=QListWidget();self.status=QLabel();self.status.setWordWrap(True)
        row=QHBoxLayout();row.addWidget(self.series,1);b=QPushButton('新建系列');b.clicked.connect(self.create);row.addWidget(b);form.addRow('系列',row);form.addRow('开关',self.enabled);form.addRow('单本项目',self.book)
        row=QHBoxLayout();self.join_btn=QPushButton('加入所选系列 / 更换系列');self.leave_btn=QPushButton('退出当前系列');row.addWidget(self.join_btn);row.addWidget(self.leave_btn);form.addRow(row)
        self.single_btn=QPushButton('仅本书启用独立字库');self.single_btn.clicked.connect(self.single);self.collect_btn=QPushButton('补收集（已完成OCR，无需重跑）');self.collect_btn.clicked.connect(lambda:self.collect());row=QHBoxLayout();row.addWidget(self.single_btn);row.addWidget(self.collect_btn);form.addRow(row);self.collect_worker=None
        self.audit_btn=QPushButton("建立候选字库＋全卷碰撞（无需重跑OCR）");self.audit_btn.clicked.connect(lambda:self.collect(candidate=True));form.addRow(self.audit_btn)
        self.second_btn=QPushButton("裁决后 · 第二轮全卷字形检索");self.second_btn.clicked.connect(self.second_pass);form.addRow(self.second_btn)
        layout.addWidget(QLabel('所选系列成员'));layout.addWidget(self.members,1);layout.addWidget(self.status)
        row=QHBoxLayout();self.import_btn=QPushButton('导入已核准字库');self.export_btn=QPushButton('导出系列字库');row.addWidget(self.import_btn);row.addWidget(self.export_btn);row.addStretch();b=QPushButton('完成');b.clicked.connect(self.accept);row.addWidget(b);layout.addLayout(row)
        self.series.currentIndexChanged.connect(self.refresh_detail);self.book.currentIndexChanged.connect(self.refresh_detail);self.enabled.toggled.connect(self.toggle);self.join_btn.clicked.connect(self.join);self.leave_btn.clicked.connect(self.leave);self.import_btn.clicked.connect(self.import_bank);self.export_btn.clicked.connect(self.export_bank)
        self.refresh()
    def error(self,e):QMessageBox.warning(self,'系列与字形库',str(e))
    def refresh(self,sid=None):
        v=self.service.snapshot();old=sid or self.series.currentData();book=self.book.currentData() or str(self.manager.active_project or '')
        self.series.blockSignals(True);self.book.blockSignals(True);self.series.clear();self.book.clear()
        for k,s in sorted(v['series'].items(),key=lambda x:x[1]['name']):self.series.addItem(s['name'],k)
        for i in self.manager.list_projects():self.book.addItem(i.name,str(i.path))
        ix=self.book.findData(book)
        if ix>=0:self.book.setCurrentIndex(ix)
        if not old and self.book.currentData():
            try:old=v['members'].get(self.service.project(self.book.currentData())[1],{}).get('series_id')
            except ValueError:pass
        ix=self.series.findData(old)
        if ix>=0:self.series.setCurrentIndex(ix)
        self.series.blockSignals(False);self.book.blockSignals(False);self.refresh_detail()
    def refresh_detail(self,*_):
        v=self.service.snapshot();sid=self.series.currentData();s=v['series'].get(sid);self.enabled.blockSignals(True);self.enabled.setChecked(bool(s and s['enabled']));self.enabled.blockSignals(False);self.enabled.setEnabled(bool(s));self.members.clear();book=self.book.currentData();current=None
        for i in self.manager.list_projects():
            m=v['members'].get(i.project_id)
            if m and m['series_id']==sid:self.members.addItem(i.name)
            if str(i.path)==str(book):current=m
        self.join_btn.setEnabled(bool(s and book));self.single_btn.setEnabled(bool(book and not current));self.collect_btn.setEnabled(bool(current and v['series'].get(current['series_id'],{}).get('enabled') and not (self.collect_worker and self.collect_worker.isRunning())));self.leave_btn.setEnabled(bool(current));self.import_btn.setEnabled(bool(s and s['enabled']));exists=bool(s and self.service.bank_path(sid).exists());self.export_btn.setEnabled(exists)
        text='尚未加入系列（仅开启系列开关不会自动加入本书）' if not current else '当前归属：'+v['series'][current['series_id']]['name']
        state='字库尚未建立（首次收集或导入时创建）'
        if exists:
            try:state=f"已核准 {len(read(self.service.bank_path(sid))['entries'])} 种印章"
            except Exception:state='字库读取失败，请检查文件'
        if current and book and current['series_id']==sid:
            try:
                r=read(Path(book)/'artifacts/native_glyph/report.json');state+=f" ｜ 上次收集 {r['pages']} 页、待核准 {r.get('review_items',r['unknown_shapes'])} 组"
            except (OSError,ValueError,KeyError):pass
        if book:
            try:
                last=read(Path(book)/'artifacts/native_glyph/auto_collect.json')
                if last.get('status')=='skipped':state+=' ｜ 上次未收集：'+str(last.get('reason',''))
                elif last.get('status')=='error':state+=' ｜ 上次收集失败：'+str(last.get('reason',''))
            except (OSError,ValueError,KeyError):pass
        self.audit_btn.setEnabled(bool(book and not (self.collect_worker and self.collect_worker.isRunning())))
        self.second_btn.setEnabled(bool(book and not (self.collect_worker and self.collect_worker.isRunning())))
        if book:
            try:
                root=Path(book)/'artifacts/native_glyph_candidates';r=read(root/'latest.json');c=r['candidate_store'];state+=f" ｜ 候选库（未核准）{c['templates']} 个 / {c['labels']} 字类"
            except (OSError,ValueError,KeyError):pass
            try:
                last=read(root/'status.json')
                if last.get('status')=='error':state+=' ｜ 候选审计失败：'+str(last.get('reason',''))
                elif last.get('status')=='running':state+=' ｜ 候选审计运行中'
            except (OSError,ValueError,KeyError,UnboundLocalError):pass
        self.status.setText(text+' ｜ '+state)
    def create(self):
        name,ok=QInputDialog.getText(self,'新建系列','系列名称（默认关闭收集）')
        if ok:
            try:
                self.refresh(self.service.create(name))
                if self.book.currentData() and QMessageBox.question(self,'加入新系列','是否将当前所选单本加入新系列？收集开关仍默认关闭。')==QMessageBox.StandardButton.Yes:
                    self.service.join(self.book.currentData(),self.series.currentData());self.refresh_detail()
            except Exception as e:self.error(e)
    def toggle(self,on):
        try:self.service.enable(self.series.currentData(),on)
        except Exception as e:self.error(e)
        self.refresh_detail()
    def join(self):
        try:
            if QMessageBox.question(self,'加入系列','确认该书与所选系列使用兼容字体和排版？已有其它系列字库不会迁移。')!=QMessageBox.StandardButton.Yes:return
            self.service.join(self.book.currentData(),self.series.currentData());self.refresh_detail()
        except Exception as e:self.error(e)
    def single(self):
        try:
            if QMessageBox.question(self,'单本字库','仅为当前书建立独立字库，不与其他项目共享？')!=QMessageBox.StandardButton.Yes:return
            self.refresh(self.service.create_single(self.book.currentData()))
        except Exception as e:self.error(e)
    def collect(self,*,candidate=False):
        try:
            if self.collect_worker and self.collect_worker.isRunning():return
            self.collect_worker=CollectThread(self.manager.workspace_root,self.book.currentData(),self,candidate=candidate)
            self.collect_worker.result.connect(self.collected);self.collect_worker.failed.connect(self.error);self.collect_worker.finished.connect(self.collect_finished)
            self.collect_btn.setEnabled(False);self.audit_btn.setEnabled(False);self.second_btn.setEnabled(False)
            for w in (self.series,self.book,self.enabled,self.join_btn,self.leave_btn,self.single_btn,self.import_btn,self.export_btn):w.setEnabled(False)
            self.status.setText('正在建立候选字库并审计全卷碰撞，不重新运行 OCR…' if candidate else '正在补收集原生印章，不重新运行OCR…');self.collect_worker.start()
        except Exception as e:self.error(e)
    def second_pass(self):
        try:
            if self.collect_worker and self.collect_worker.isRunning():return
            book=Path(self.book.currentData());root=book/'artifacts'/'native_glyph_candidates';latest=read(root/'latest.json');candidate=root/latest['run']
            if not candidate.resolve().is_relative_to(root.resolve()):raise ValueError('候选库路径异常')
            epub,_=QFileDialog.getOpenFileName(self,'选择本项目已裁决导出的 EPUB','','EPUB (*.epub)')
            if not epub:return
            approved,_=QFileDialog.getOpenFileName(self,'选择已核准字形反馈 JSON（取消则无新增模板）','','JSON (*.json)')
            out=book/'artifacts'/'native_glyph_second_pass'/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
            self.collect_worker=CollectThread(self.manager.workspace_root,str(book),self,second=(candidate,epub,out,approved or None))
            self.collect_worker.result.connect(self.collected);self.collect_worker.failed.connect(self.error);self.collect_worker.finished.connect(self.collect_finished)
            for w in (self.collect_btn,self.audit_btn,self.second_btn,self.series,self.book,self.enabled,self.join_btn,self.leave_btn,self.single_btn,self.import_btn,self.export_btn):w.setEnabled(False)
            self.status.setText('正在进行旧版检索与固定字格补充检索；旧候选保留，结果仅供核准。');self.collect_worker.start()
        except Exception as e:self.error(e)
    def collect_finished(self):
        self.series.setEnabled(True);self.book.setEnabled(True);self.refresh_detail()
    def collected(self,result):
        if result.get('schema')=='native-glyph-second-pass-v1':
            fixed=result.get("fixed_native",{});note="\n固定字格检索异常，旧结果已保留："+str(fixed.get("error","")) if fixed.get("status")=="failed_legacy_preserved" else f"\n旧候选保留 {result.get('legacy_candidates_retained',0)} 项；新增 {result['review_candidates']-result.get('legacy_review_candidates',result['review_candidates'])} 项。"
            QMessageBox.information(self,'第二轮字形检索完成',f"已检索 {result['mapped_queries']} 字格；待核准 {result['review_candidates']} 项。{note}\n输出：{result['output']}");return
        if result.get('status')=='skipped':self.error(result.get('reason','未收集'));return
        if result.get('candidate_store'):
            c=result['candidate_store'];QMessageBox.information(self,'候选字形审计完成',f"已保存 {c['templates']} 个候选字形（{c['labels']} 字类），未经核准不进入正式字库。\n输出：{result['output']}");return
        QMessageBox.information(self,'字形收集完成',f"已扫描 {result['pages']} 页；已核准字库 {result['bank_size']} 种；待核准 {result.get('review_items',result['unknown_shapes'])} 组。请打开原生活字工作台进行核字。")
    def done(self,value):
        if self.collect_worker and self.collect_worker.isRunning():self.error('补收集正在运行，请完成后关闭');return
        super().done(value)
    def leave(self):
        try:
            if QMessageBox.question(self,'退出系列','退出后停止收集和复用；已核准的共享字库保留，旧核字任务失效。')!=QMessageBox.StandardButton.Yes:return
            self.service.leave(self.book.currentData());self.refresh_detail()
        except Exception as e:self.error(e)
    def import_bank(self):
        try:
            p,_=QFileDialog.getOpenFileName(self,'导入已核准的同系列字库','','JSON (*.json)')
            if p:
                if QMessageBox.question(self,'导入字库','确认这是同系列兼容字形库？冲突标签会拒绝整次导入。')!=QMessageBox.StandardButton.Yes:return
                n=self.service.import_seed(self.series.currentData(),p);self.refresh_detail();self.status.setText(f'已导入 {n} 种新增印章')
        except Exception as e:self.error(e)
    def export_bank(self):
        try:
            p,_=QFileDialog.getSaveFileName(self,'导出系列字库',str(Path.home()/'glyph_bank.json'),'JSON (*.json)')
            if p:self.status.setText(f'已导出 {self.service.export_bank(self.series.currentData(),p)} 种印章')
        except Exception as e:self.error(e)
