"""Project-local provisional evidence. Never imports into the confirmed series bank."""
from pathlib import Path
import hashlib, os, time, uuid
import numpy as np
from core.native_glyph_workspace import dump, read, bank_lock

FIELDS=('geometry_profile','file','column_id','pos','box','wall','source_sha256','tile_sha256','clean','label','labels','models','ocr_labels','slot_count','review_only')
def _hash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def persist_candidates(out,templates,records,queries,query_records):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a=np.asarray(templates,dtype=np.uint8)
    size=a.shape[1] if a.ndim==3 else 48
    q=np.asarray(queries,dtype=np.uint8).reshape(-1,size,size)
    if a.ndim!=3 or size not in (48,72,96,120,144,192) or a.shape[1:]!=(size,size) or len(a)!=len(records) or len(q)!=len(query_records):raise ValueError('字形与坐标记录数量不一致')
    if not len(a):raise ValueError('没有候选字形')
    def compact(rs):return [{k:r[k] for k in FIELDS if k in r} for r in rs]
    # Atomic publication: manifest is written last. NPY/NPZ use no pickle.
    tmp=out/'candidate_pixels.tmp.npz';final=out/'candidate_pixels.npz'
    np.savez_compressed(tmp,templates=a,queries=q);os.replace(tmp,final)
    dump(out/'candidate_records.json',{'templates':compact(records),'queries':compact(query_records)})
    manifest={'schema':'native-glyph-provisional-v1','status':'provisional','canvas_size':size,'templates':len(a),'clean_templates':sum(bool(r.get('clean')) for r in records),'labels':len({r['label'] for r in records}),'queries':len(q),'files':{n:_hash(out/n) for n in ('candidate_pixels.npz','candidate_records.json')},'permanent_bank_written':False}
    dump(out/'candidate_manifest.json',manifest);return manifest

def load_candidates(out):
    out=Path(out);m=read(out/'candidate_manifest.json')
    if m.get('schema')!='native-glyph-provisional-v1' or m.get('status')!='provisional':raise ValueError('候选库格式不兼容')
    for n in ('candidate_pixels.npz','candidate_records.json'):
        if _hash(out/n)!=m['files'][n]:raise ValueError('候选库文件哈希不符')
    size=m.get('canvas_size',48)
    if size not in (48,72,96,120,144,192):raise ValueError('候选库画布不支持')
    r=read(out/'candidate_records.json')
    with np.load(out/'candidate_pixels.npz',allow_pickle=False) as z:a=z['templates'];q=z['queries']
    if a.dtype!=np.uint8 or q.dtype!=np.uint8 or a.shape!=(m['templates'],size,size) or q.shape!=(m['queries'],size,size) or len(r['templates'])!=len(a) or len(r['queries'])!=len(q):raise ValueError('候选库尺寸不符')
    return m,r,a,q

def collect_project(workspace,project,document=None,*,expected_lineage=None,require_enabled=True,allow_unjoined=False):
    """Versioned audit under project artifacts. Only latest successful run is published."""
    from core.native_glyph_series import GlyphSeries
    from core.native_glyph_publication import _manager,_source_doc,body_pages
    g=GlyphSeries(workspace);p,_=g.project(project)
    if require_enabled:
        try:g.context(p)
        except ValueError as e:
            # Standalone provisional evidence is private; never bypass a disabled series.
            _,pid=g.project(p)
            if not allow_unjoined or pid in g.snapshot()['members']:return {'status':'skipped','reason':str(e)}
    m=_manager(g,p);lineage=m.current_page_lineage_hash()
    if expected_lineage is not None and lineage!=expected_lineage:return {'status':'skipped','reason':'页面已变更'}
    doc=document if document is not None else _source_doc(m)[1]
    if doc.get('metadata',{}).get('ocr_mode','ja_vertical')!='ja_vertical':return {'status':'skipped','reason':'非日文竖排'}
    root=p/'artifacts'/'native_glyph_candidates'
    if root.resolve()!=root:raise ValueError('候选库目录不能重定向')
    with bank_lock(root/'collection'):
        name=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8];out=root/name
        dump(root/'status.json',{'status':'running','run':name})
        try:
            try:
                from tools.native_glyph_all_agreement_review import run
            except ModuleNotFoundError as exc:
                if exc.name not in {"numba", "llvmlite"}:raise
                import sys
                raise RuntimeError(f'候选字库依赖缺失：{exc.name}。请用当前 GUI 的 Python 安装："{sys.executable}" -m pip install "numba>=0.61,<0.66"，重启后点击建立候选字库（无需重跑 OCR）。') from exc
            result=run(p,out,page_names=[n for _,n in body_pages(doc)])
            if not result.get('candidate_store'):raise ValueError(result.get('warning','未生成候选字形'))
            if m.current_page_lineage_hash()!=lineage:raise ValueError('页面在审计期间变更；结果不设为最新')
            result=dict(result,status='collected',run=name,page_lineage_hash=lineage,output=str(out))
            dump(root/'latest.json',result);dump(root/'status.json',result);return result
        except Exception as exc:
            dump(root/'status.json',{'status':'error','reason':str(exc),'run':name});raise
