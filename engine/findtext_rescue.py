"""Opt-in, budgeted auxiliary OCR. Never mutate the original observations or vote.
Run only on a newly exported workspace, before its immutable review snapshot is signed.
"""
from __future__ import annotations
import hashlib, json, math, os, re, subprocess, sys, tempfile, time, unicodedata
from collections import Counter
from pathlib import Path
from engine.findtext_crop_advice import build
from engine.findtext_model_input import render_candidate

ENGINES=('manga_48px','ndlocr_lite')

def _norm(s):
    # Only fold one-to-one fullwidth ASCII, not compatibility expansions
    # (e.g. ⁉ -> !?, … -> ...). Never change the actual OCR observation.
    text=unicodedata.normalize('NFC',str(s or ''))
    return ''.join(chr(ord(c)-0xfee0) if 0xff01<=ord(c)<=0xff5e else c for c in text if not c.isspace())

def _subsequence(short,long):
    it=iter(long)
    return all(any(c==v for v in it) for c in short)

def select(page):
    advice=build(page);geom=page.get('findtext_geometry') or {};tasks=[];deferred=[]
    for l in advice.get('lines',[]):
        alias=l.get('row') or l.get('candidate_row')
        if not alias:
            if l.get('unassigned'):deferred.append({'native_index':l['native_index'],'reason':'unassigned_native_line_visual_review'})
            continue
        row=page['rows'][int(alias[1:])-1];native=_norm(geom['native_lines'][l['native_index']]['noruby']);n=len(l['body_glyphs'])
        obs={o['engine']:o for o in row['observations'] if not o.get('seeded_reuse')}
        for engine in ENGINES:
            o=obs.get(engine)
            if o is None:continue
            old=_norm(o['raw_text']);support=[e for e,v in obs.items() if e not in (engine,'findtext_centernet') and _norm(v['raw_text'])==native]
            flags=[]
            if native and support and len(native)>len(old) and _subsequence(old,native):flags.append('corroborated_possible_omission')
            geom_risk=any(c['engine']==engine and (c['body_centers_outside'] or c['ruby_centers_inside']) for c in l['source_box_checks'])
            if geom_risk and old!=native:flags.append('source_geometry_disagreement')
            if not flags:continue
            p=l['model_input_candidates'].get(engine)
            item={'page':page['page'],'row':alias,'row_id':row['row_id'],'native_index':l['native_index'],'engine':engine,'baseline':o['raw_text'],'native':geom['native_lines'][l['native_index']]['noruby'],'glyph_count':n,'reasons':flags,'support_engines':support,'plan':p,'auto_apply':False,'independent_vote':False}
            if not p or (engine=='ndlocr_lite' and p.get('long_line_risk')):
                deferred.append({**item,'reason':'unsafe_or_unsupported_crop_visual_review'});continue
            tasks.append(item)
    # Same line/engine must never produce competing native associations.
    c=Counter((t['row'],t['engine']) for t in tasks)
    unique=[]
    for t in tasks:
        if c[t['row'],t['engine']]!=1:deferred.append({**t,'reason':'ambiguous_native_association'})
        else:unique.append(t)
    unique.sort(key=lambda t:('corroborated_possible_omission' not in t['reasons'], t['native_index'], t['engine']))
    return unique,deferred

def result_status(task,text,error=None):
    if error:return 'failed'
    s=_norm(text);old=_norm(task['baseline']);n=task['glyph_count']
    if not s:return 'suspect_empty_output'
    # Even high confidence cannot justify an obviously shortened or expanded result.
    if (len(old)>=5 and len(s)<math.ceil(.75*len(old))) or (n>=5 and len(s)<math.ceil(.65*n)) or len(s)>max(len(old)+8,2*n+8):return 'suspect_length_output'
    if s==old:return 'unchanged_observation'
    if 'corroborated_possible_omission' in task.get('reasons',[]) and (not _subsequence(old,s) or len(s)<=len(old) or s!=_norm(task['native'])):
        return 'unconfirmed_alternative'
    return 'candidate_only'

def run_worker(engine,tasks,temp):
    """Use installed local runtime, one isolated process per engine. No installer."""
    from adapters import ndlocr_lite_adapter as ndl
    from adapters import manga_48px_adapter as manga
    if engine=='manga_48px':
        runtime=manga.MODEL_CACHE
        py=Path(os.environ.get('NOVEL_FORMATTER_MANGA_48PX_PYTHON') or manga.VENV_DIR/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))
    else:
        runtime=ndl._explicit_local_source() or ndl.SOURCE_DIR
        if not ndl._runtime_assets_ready(runtime):raise RuntimeError('NDL local source/weights unavailable')
        py=Path(os.environ.get('NOVEL_FORMATTER_NDLOCR_PYTHON') or ndl.VENV_DIR/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))
    if not py.is_file():py=Path(sys.executable)
    req=temp/(engine+'_requests.json');out=temp/(engine+'_results.jsonl');req.write_text(json.dumps(tasks,ensure_ascii=False),encoding='utf-8')
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NOVEL_FORMATTER_OCR_OFFLINE='1',PIP_NO_INDEX='1')
    if engine=='ndlocr_lite':env['NOVEL_FORMATTER_CLOUD_NDL_MODEL_DIR']=str(ndl._model_directory(runtime,runtime=True))
    script=Path(__file__).resolve().parents[1]/'adapters'/'findtext_rescue_worker.py'
    error=None
    try:
        p=subprocess.run([str(py),str(script),engine,str(runtime),str(req),str(out)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',errors='replace',timeout=min(900,30+len(tasks)*8))
        if p.returncode:error='local worker failed: '+p.stderr[-600:]
    except subprocess.TimeoutExpired:error='local worker time budget exceeded'
    results={}
    if out.exists():
        for raw in out.read_text(encoding='utf-8').splitlines():
            try:r=json.loads(raw);results[r['id']]=r
            except (ValueError,KeyError):continue
    return {t['id']:results.get(t['id'],{'error':error or 'worker output missing'}) for t in tasks}

def collect(pages,root,*,max_total=60,max_per_page=4,runner=None):
    if type(max_total) is not int or not 1<=max_total<=500 or type(max_per_page) is not int or not 1<=max_per_page<=20:raise ValueError('invalid rescue budget')
    root=Path(root);runner=runner or run_worker;queue=[];by_page={};metrics=Counter();t0=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='nf-rescue-') as td:
        temp=Path(td)
        for p in pages:
            tasks,deferred=select(p);rec={'schema':'nf_findtext_rescue_v1','auto_apply':False,'independent_vote':False,'candidates':[],'deferred':deferred};by_page[p['page']]=rec
            path=(root/p['image']).resolve()
            if not path.is_relative_to(root.resolve()):raise ValueError('invalid source image path')
            for j,task in enumerate(tasks):
                if j>=max_per_page or len(queue)>=max_total:rec['deferred'].append({**task,'reason':'budget_deferred'});continue
                raw=path.read_bytes();im,plan=render_candidate(p,task['native_index'],task['engine'],raw)
                ident=f'q{len(queue)+1:05d}';crop=temp/(ident+'.png');im.save(crop);im.close()
                task.update(id=ident,plan=plan,input_sha256=hashlib.sha256(crop.read_bytes()).hexdigest());rec['candidates'].append(task);queue.append((task,crop))
        for engine in ENGINES:
            batch=[dict(id=t['id'],path=str(c),expected_chars=t['glyph_count'],bucket=t['plan'].get('parseq_bucket')) for t,c in queue if t['engine']==engine]
            if not batch:continue
            start=time.monotonic()
            try:results=runner(engine,batch,temp)
            except Exception as exc:results={q['id']:{'error':str(exc)} for q in batch}
            metrics[engine+'_seconds']=round(time.monotonic()-start,3)
            for task,_ in queue:
                if task['engine']!=engine:continue
                r=results.get(task['id'],{'error':'worker output missing'});task['result']={'text':str(r.get('text') or ''),'confidence':r.get('confidence'),'error':r.get('error'),'seconds':r.get('seconds')};task['status']=result_status(task,task['result']['text'],task['result']['error']);metrics[task['status']]+=1
        for p in pages:
            rec=by_page[p['page']];p['findtext_rescue']=rec;metrics['deferred']+=len(rec['deferred'])
    metrics['scheduled']=len(queue);metrics['seconds']=round(time.monotonic()-t0,3);return dict(metrics)
