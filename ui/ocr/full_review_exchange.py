"""Separate whole-page evidence exchange; never applies text to the live document."""
from __future__ import annotations
import threading,json,zipfile,copy
from engine.manual_chapter_headings import read_project_marks
from pathlib import Path
from PySide6.QtCore import QTimer, QStandardPaths
from ui.localized_dialogs import LocalizedFileDialog as QFileDialog, LocalizedMessageBox as QMessageBox
from ui.dialogs import show_error_dialog
from ui.common.toast import notify


def _run(tab,fn,success):
    if getattr(tab,'_full_review_worker_busy',False):
        notify(tab,'全卷证据工作区正在处理，请勿重复启动。','warning');return
    tab._full_review_worker_busy=True
    result=[]
    def worker():
        try:result.append((True,fn()))
        except Exception as exc:result.append((False,str(exc)))
    timer=QTimer(tab);timer.setInterval(150)
    def poll():
        if not result:return
        timer.stop();timer.deleteLater();tab._full_review_worker_busy=False
        ok,value=result[0]
        if ok:notify(tab,success(value),'success')
        else:show_error_dialog(tab,'全卷证据工作区操作失败',value)
    timer.timeout.connect(poll);timer.start()
    threading.Thread(target=worker,name='full-review-exchange',daemon=True).start()
    notify(tab,'正在处理独立证据工作区；不会修改当前 OCR 正文。','info')


def _save(tab,title,name):
    path,_=QFileDialog.getSaveFileName(tab,title,tab._project_package_default(name),'ZIP 工作区 (*.zip)')
    return str(Path(path).with_suffix('.zip')) if path else ''


def _local_project(tab):
    # MainWindow sets <project>/exports/packages. Never guess from a save path.
    value=getattr(tab,'_project_package_dir','')
    if not value:return None
    p=Path(value)
    if p.name=='packages' and p.parent.name=='exports' and (p.parent.parent/'project.json').is_file():return p.parent.parent
    return None


def _standalone_cache(tab):
    project=_local_project(tab)
    if project is not None:
        return project/'artifacts'/'publication_review_locks'
    base=QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    if not base:raise ValueError('无法确定本地应用数据目录，请先打开项目。')
    return Path(base)/'publication_review_locks'


def _has_sparse_reviewer(tab):
    """Only explicit, not-run 48px columns; never infer this from text conflict."""
    docs = (getattr(tab, "_initial_payload", None) or {}).get("documents") or []
    if len(docs) < 3:
        return False
    for doc in docs:
        meta = getattr(doc, "metadata", None)
        engine = str(getattr(meta, "source_engine", "")).lower()
        coverage = getattr(meta, "sparse_review", None)
        if "48px" not in engine:
            continue
        count = coverage.get("not_selected") if isinstance(coverage, dict) else None
        if type(count) is int and count > 0:
            return True
        # The on-device planner keeps its explicit seed markers instead
        # of a cloud coverage summary; sentence reflow stores one per column.
        for block in getattr(doc, "blocks", ()):
            fields = getattr(block, "metadata", None)
            if not isinstance(fields, dict):
                continue
            if fields.get("column_consensus_seeded") is True:
                return True
            flags = fields.get("source_column_consensus_seed_flags")
            if isinstance(flags, (list, tuple)) and any(flag is True for flag in flags):
                return True
        records = getattr(meta, "column_ocr_input_records", None)
        if isinstance(records, dict) and any(
            isinstance(item, dict) and item.get("seeded_reuse") is True
            for item in records.values()
        ):
            return True
    return False


def route_marked_package(tab, *, importing=False):
    """The older source-correction protocol cannot carry a missing row."""
    try:
        marks=read_project_marks(_local_project(tab),getattr(tab,'_manual_headings',[]))
    except (ValueError,OSError) as exc:
        show_error_dialog(tab,'无法读取手工章标题标记',str(exc))
        return True
    if not marks and not _has_sparse_reviewer(tab):
        return False
    if any(getattr(tab,name,False) for name in ('_source_correction_busy','_ai_import_busy','_full_review_worker_busy')):
        notify(tab,'当前已有导入或导出任务正在执行。','warning')
        return True
    if importing:
        resume_compact_batch(tab)
    else:
        export_standalone_package(tab)
    return True


def _check_marked_source(source, project, fallback):
    """Never silently drop marks by reusing an older immutable ZIP."""
    marks=read_project_marks(project,fallback)
    if not marks:return
    with zipfile.ZipFile(source) as z:
        if z.getinfo('pages.jsonl').file_size>512*1024**2:
            raise ValueError('旧工作区过大，请单独导出新的出版级 AI 裁决包')
        with z.open('pages.jsonl') as f:
            found={(u['manual_heading']['id'],p['source_sha256'],tuple(u['crop_box_xyxy']))
                   for line in f if line.strip() for p in [json.loads(line)]
                   for u in p.get('unassigned',[]) if 'manual_heading' in u}
    if found!={(m['id'],m['source_sha256'],tuple(m['box_xyxy'])) for m in marks}:
        raise ValueError('已锁定的工作区与当前章标题框不一致，请重新单独导出出版级 AI 裁决包。')


def export_standalone_package(tab):
    """One requested ZIP; immutable writeback source is retained locally."""
    if getattr(tab,'_full_review_worker_busy',False):return
    target=getattr(tab,'_reference_doc',None)
    initial=list((getattr(tab,'_initial_payload',None) or {}).get('documents') or [])
    if getattr(tab,'_mode',None)!='multi' or len(initial)<2 or str(getattr(getattr(target,'metadata',None),'source_engine',''))!='multi_ocr_fusion':
        QMessageBox.warning(tab,'缺少融合快照','请先加载多模型融合结果。');return
    try:cache=_standalone_cache(tab)
    except ValueError as exc:
        show_error_dialog(tab,'无法保存本地快照',str(exc));return
    try:
        nmarks=len(read_project_marks(_local_project(tab),getattr(tab,'_manual_headings',[])))
    except (ValueError,OSError) as exc:
        show_error_dialog(tab,'无法读取手工章标题标记',str(exc));return
    message=(f'检测到 {nmarks} 个章标题框，已切换至出版级裁决包，保留原图及所有必审框。回传时点“导入 AI 裁决包”，选择本次 ZIP 和答卷 JSONL。\n' if nmarks else '')
    if _has_sparse_reviewer(tab):
        message += '48px 按需复核：使用出版级裁决包，未运行或复用的列不算独立识别。\n'
        if not nmarks:
            message += '回传时点“导入 AI 裁决包”，选择本次 ZIP 和答卷 JSONL。\n'
    if QMessageBox.question(tab,'单独导出出版级AI裁决包',message+f'仅在指定位置生成一个 AI 裁决 ZIP。完整锁定快照会自动保存到本地目录：\n{cache}\n请勿删除该目录；后续导回按原生哈希匹配。未应用的候选编辑不包含在锁定快照中。是否继续？',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return
    path=_save(tab,'单独导出出版级AI裁决包','出版级AI裁决包.zip')
    if not path:return
    if Path(path).exists():
        QMessageBox.warning(tab,'文件已存在','请选择新的文件名，不覆盖原裁决包。');return
    docs=[d.snapshot_clone() for d in initial];fused=target.snapshot_clone();project=_local_project(tab)
    manual=copy.deepcopy(getattr(tab, "_manual_headings", []))
    def job():
        from engine.full_review_tools.standalone_export import export_standalone_zip
        return export_standalone_zip(docs,path,cache_dir=cache,fusion_target=fused,local_project=project,manual_headings=read_project_marks(project,manual))
    _run(tab,job,lambda r:f"已单独导出 {r['pages']} 页、{r['rows']} 列、{r['observations']} 条模型观察。\nAI 裁决包：{path}\n本地锁定快照（无需上传）：{r['locked_workspace']}\n将 ZIP 和 ai_review/COPY_TO_AI.txt 的任务交给 AI。"+_evidence_status(r))


def _evidence_status(report):
    evidence=report.get('ai_publication_view',{}).get('local_collection',{})
    return f"\n本地审计证据：{evidence.get('records',0)} 条；未取得证据的项目：{len(evidence.get('unavailable',[]))} 项。详情见 ai_review/manifest.json。"


def export_workspace(tab):
    if getattr(tab,"_full_review_worker_busy",False):return
    if getattr(tab,'_mode',None)!='multi' or len(getattr(tab,'_documents',[]))<2:
        QMessageBox.warning(tab,'没有多模型结果','请先完成多模型 OCR 并载入 OCR 对比。');return
    path=_save(tab,'导出全卷原图证据工作区','全卷原图证据工作区.zip')
    if not path:return
    # Initial payload, when available, retains the pre-manual-correction documents.
    initial=list((getattr(tab,'_initial_payload',None) or {}).get('documents') or [])
    current=list(tab._documents)
    docs=initial if len(initial)==len(current) else current
    snapshots=[d.snapshot_clone() for d in docs];project=_local_project(tab)
    manual=copy.deepcopy(getattr(tab, "_manual_headings", []))
    def job():
        from engine.full_review_workspace import export_zip
        return export_zip(snapshots,path,local_project=project,prepare_local=True,manual_headings=read_project_marks(project,manual))
    _run(tab,job,lambda r:f"已导出 {r['pages']} 页、{r['observations_total']} 条模型观察。全部待审；未改写正文。\n{path}"+_evidence_status(r))


def resume_workspace(tab):
    if getattr(tab,"_full_review_worker_busy",False):return
    source,_=QFileDialog.getOpenFileName(tab,'选择全卷证据工作区或续审检查点','','ZIP 工作区 (*.zip)')
    if not source:return
    decisions,_=QFileDialog.getOpenFileName(tab,'选择 GPT／人工裁决 JSONL','','JSONL 裁决 (*.jsonl)')
    if not decisions:return
    revisions=None
    if QMessageBox.question(tab,'是否修订已审页面？','仅在本批需要修改已有裁决时选择是，并提供明确的旧快照哈希授权 JSON。普通新增裁决选择否。',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:
        auth,_=QFileDialog.getOpenFileName(tab,'选择修订授权 JSON','','JSON (*.json)')
        if not auth:return
        try:
            revisions=json.loads(Path(auth).read_text(encoding='utf-8'))
            if not isinstance(revisions,dict) or not all(isinstance(k,str) and isinstance(v,str) for k,v in revisions.items()):raise ValueError('授权必须是页ID到旧快照哈希的映射')
        except Exception as exc:
            show_error_dialog(tab,'修订授权无效',str(exc));return
    path=_save(tab,'另存续审检查点（不覆盖原件）','全卷证据续审检查点.zip')
    if not path:return
    def job():
        from engine.full_review_workspace import resume_zip
        return resume_zip(source,decisions,path,revisions=revisions)
    _run(tab,job,lambda r:f"已导回 {r['accepted_pages']} 页；重复跳过 {r['identical_skipped']} 页。累计完成 {r['review_complete_pages']}/{r['pages']} 页。\n独立审校草稿位于 ZIP 的 resume/ 内，不覆盖当前融合稿。\n{path}")


def export_next_batch(tab,*,priority=False):
    if getattr(tab,"_full_review_worker_busy",False):return
    source,_=QFileDialog.getOpenFileName(tab,'选择全卷证据工作区或续审检查点','','ZIP 工作区 (*.zip)')
    if not source:return
    path=_save(tab,'导出下一批10页待审证据','下一批GPT裁决包.zip')
    if not path:return
    project=_local_project(tab);manual=copy.deepcopy(getattr(tab, "_manual_headings", []))
    def job():
        _check_marked_source(source,project,manual)
        from engine.full_review_workspace import next_batch_zip
        return next_batch_zip(source,path,priority=priority)
    _run(tab,job,lambda pages:f'已导出 {len(pages)} 页待审原图及模型观察。\n{path}')


def export_bound_workspace(tab,*,rescue=False,paired=False):
    """Bind the original fusion snapshot, not uncommitted candidate editor text."""
    if getattr(tab,'_full_review_worker_busy',False):return
    target=getattr(tab,'_reference_doc',None)
    initial=list((getattr(tab,'_initial_payload',None) or {}).get('documents') or [])
    if getattr(tab,'_mode',None)!='multi' or len(initial)<2 or str(getattr(getattr(target,'metadata',None),'source_engine',''))!='multi_ocr_fusion':
        QMessageBox.warning(tab,'缺少融合快照','请先加载多模型融合结果。');return
    if QMessageBox.question(tab,'锁定融合快照','本功能锁定当前已载入的融合参考快照，不包含候选编辑框中尚未应用的改动。请保留原始导出 ZIP；后续写回必须选择它与续审 ZIP。是否继续？',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return
    if rescue and QMessageBox.question(tab,'额外补救识别','仅对有缺字/几何风险且安全归属的列，使用已安装的48px/NDL进行额外识别（全书最多60次、每页最多4次）；可能耗时，结果仅为AI证据，不自动改字。是否继续？',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return
    path=_save(tab,'锁定融合快照并导出证据','出版级AI裁决_本地工作区.zip' if paired else '融合快照_全卷证据.zip')
    if not path:return
    compact_path=str(Path(path).with_name(Path(path).stem+'_AI裁决包.zip')) if paired else None
    if Path(path).exists() or (compact_path and Path(compact_path).exists()):
        QMessageBox.warning(tab,'文件已存在','请选择新的文件名，不覆盖原工作区或裁决包。');return
    docs=[d.snapshot_clone() for d in initial];fused=target.snapshot_clone();project=_local_project(tab)
    manual=copy.deepcopy(getattr(tab, "_manual_headings", []))
    def job():
        from engine.full_review_workspace import export_zip
        report=export_zip(docs,path,fusion_target=fused,rescue=rescue,local_project=project,prepare_local=True,manual_headings=read_project_marks(project,manual))
        if compact_path:
            from engine.full_review_workspace import compact_batch_zip
            report['compact']=compact_batch_zip(path,compact_path)
        return report
    _run(tab,job,lambda r:f"已锁定 {r['fusion_bound_rows']}/{r['rows']} 个正文列；无法唯一绑定的列保留待审。请保留此原始 ZIP。\n{path}" + (f"\nAI 裁决包：{compact_path}\n上传 AI 裁决包并复制 ai_review/COPY_TO_AI.txt；本地保留锁定工作区。" if compact_path else "") + _evidence_status(r))


def writeback_workspace(tab):
    if getattr(tab,'_full_review_worker_busy',False):return
    target=getattr(tab,'_reference_doc',None)
    if str(getattr(getattr(target,'metadata',None),'source_engine',''))!='multi_ocr_fusion':
        QMessageBox.warning(tab,'缺少融合快照','请先载入导出时的同一份融合参考快照。');return
    original,_=QFileDialog.getOpenFileName(tab,'选择本地保留的原始锁定导出','','ZIP 工作区 (*.zip)')
    if not original:return
    returned,_=QFileDialog.getOpenFileName(tab,'选择续审裁决检查点','','ZIP 工作区 (*.zip)')
    if not returned:return
    path=_save(tab,'另存融合审校副本与未终审 EPUB','融合审校副本_未终审.zip')
    if not path:return
    fused=target.snapshot_clone()
    def job():
        from engine.full_review_writeback import writeback_zip
        return writeback_zip(original,returned,fused,path)
    _run(tab,job,lambda r:f"已写入独立融合副本：{r['applied_decisions']} 条裁决，{r['changed_blocks']} 个改字块，{len(r['inserted_blocks'])} 个结构补录。未绑定/未审及 Ruby 疑点见审计。EPUB 仅未终审预览；当前工作稿未被覆盖。\n{path}")


def export_compact_batch(tab,*,glyph_groups=False):
    if getattr(tab,'_full_review_worker_busy',False):return
    source,_=QFileDialog.getOpenFileName(tab,'选择本地全卷工作区或续审检查点','','ZIP 工作区 (*.zip)')
    if not source:return
    path=_save(tab,'导出精简 AI 待审包（全部待审页）','AI精简裁决包.zip')
    if not path:return
    project=_local_project(tab);manual=copy.deepcopy(getattr(tab, "_manual_headings", []))
    def job():
        _check_marked_source(source,project,manual)
        from engine.full_review_workspace import compact_batch_zip
        return compact_batch_zip(source,path,glyph_groups=glyph_groups)
    _run(tab,job,lambda r:f"已导出 {r['pages']} 页、{r['rows']} 列、{r['observations']} 条模型观察。将 ZIP 交给 AI，先复制 ai_review/COPY_TO_AI.txt 的任务指令，按 START_HERE.txt 返回 JSONL。保留本地工作区及发出的批次 ZIP。\n{path}")


def resume_compact_batch(tab):
    if getattr(tab,'_full_review_worker_busy',False):return
    batch,_=QFileDialog.getOpenFileName(tab,'选择之前发给 AI 的精简裁决包','','ZIP 批次 (*.zip)')
    if not batch:return
    source=None
    try:
        from engine.full_review_tools.standalone_export import find_locked_workspace
        locked=find_locked_workspace(batch,_standalone_cache(tab))
    except zipfile.BadZipFile:
        show_error_dialog(tab,'无法打开裁决包','所选文件不是可读取的 ZIP。请选择原先发出的完整裁决包。')
        return
    except (ValueError,OSError,KeyError):
        locked=None
    if locked and QMessageBox.question(tab,'找到匹配的本地原始快照',f'初次导回可直接使用：\n{locked}\n如果此前已导回任何批次，请选择否并使用最新续审检查点，避免丢失累计裁决。是否使用原始快照？',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:
        source=str(locked)
    if not source:
        source,_=QFileDialog.getOpenFileName(tab,'选择本地全卷工作区或最新续审检查点','','ZIP 工作区 (*.zip)')
    if not source:return
    answer,_=QFileDialog.getOpenFileName(tab,'选择 AI 返回的 JSONL','','JSONL 裁决 (*.jsonl)')
    if not answer:return
    path=_save(tab,'另存续审工作区（不覆盖原件）','AI续审工作区.zip')
    if not path:return
    def job():
        from engine.full_review_workspace import resume_compact_zip
        return resume_compact_zip(source,batch,answer,path)
    _run(tab,job,lambda r:f"AI 返回 {r['returned_pages']}/{r['batch_pages']} 页，本批完整复核 {r['returned_complete_pages']} 页，未返回 {len(r['omitted_pages'])} 页。累计完成 {r['review_complete_pages']}/{r['pages']} 页。未审内容保持待审。\n{('AI 人读证据已与本地工作区核对。' if r.get('publication_view_verification')=='verified_v2' else '旧包无独立 AI 人读附件；已核对原始页面和裁决票据。')}\n{path}")
