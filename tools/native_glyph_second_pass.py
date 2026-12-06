"""CLI for post-adjudication whole-book glyph review; no electronic reference input."""
import argparse, collections, gzip, json, re, zipfile
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
from core.native_glyph_workspace import Source, norm as glyph_norm,dump
from core.native_glyph_candidate_store import load_candidates
from core.native_glyph_second_pass import key,run
from tools.source_verified_epub_patch import sections,norm,sha


def fusion(project):
    with Source(project) as src:
        if src.z:
            n=next(n for n in src.z.namelist() if n.endswith('artifacts/stages/ocr_auto_fusion.json'));v=json.loads(src.z.read(n));raw=src.z.read(n.split('artifacts/')[0]+v['document_ref']['path'].removeprefix('project://'))
        else:
            v=json.loads((Path(project)/'artifacts/stages/ocr_auto_fusion.json').read_text());p=(Path(project)/v['document_ref']['path'].removeprefix('project://')).resolve()
            if not p.is_relative_to(Path(project).resolve()):raise ValueError('invalid document path')
            raw=p.read_bytes()
        return json.loads(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)


def align_map(a,b):
    """Map equal and equal-length changed spans only; no ambiguous insert/delete mapping."""
    out={}
    for op,i,j,k,l in L.opcodes(a,b):
        if op=='equal' or op=='replace' and j-i==l-k:
            out.update(zip(range(i,j),range(k,l)))
    return out


def bind(project,epub,records):
    doc=fusion(project);blocks=doc['blocks'];base='';offset=[];idx=collections.defaultdict(list)
    for i,b in enumerate(blocks):
        offset.append(len(base));base+=norm(b.get('text','')) if b['type'] not in ('image_ref','header_footer') and not b.get('metadata',{}).get('consumed') else ''
        for c in set(b.get('metadata',{}).get('multi_ocr_column_ids',b.get('metadata',{}).get('source_column_ids',[]))):idx[c].append(i)
    with zipfile.ZipFile(epub) as z:_,els=sections(z);current=norm(''.join(t for _,_,_,t in els))
    if L.normalized_similarity(base,current)<.97:raise ValueError('当前 EPUB 与项目 OCR 快照差异过大，拒绝绑定')
    global_map=align_map(base,current)
    with Source(project) as src:models,status=src.history()
    if status!='loaded':raise ValueError(status)
    history=collections.defaultdict(list)
    for m in models:
        for rr in m['rows']:
            if rr['independent']:history[rr['id']].append(rr['text'])
    maps={};positions={};labels={}
    for r in records:
        c=r['column_id']
        if c not in maps:
            text='';coords=[]
            for i in idx[c]:
                x=norm(blocks[i]['text']);text+=x;coords.extend(range(offset[i],offset[i]+len(x)))
            opts=[]
            for raw in set(history[c]):
                v=glyph_norm(raw);w=norm(raw)
                if len(v)!=len(w):continue
                hits=[m.start() for m in re.finditer(re.escape(w),text)]
                if len(hits)==1:opts.append((v,coords[hits[0]:hits[0]+len(w)]))
            maps[c]=opts
        match=set()
        for v,coords in maps[c]:
            i=r['pos']
            if (not r.get('slot_count') or len(v)==r['slot_count']) and i<len(v) and v[i] in set(r.get('ocr_labels',{}).values())|{r.get('label','')}:
                j=global_map.get(coords[i]);
                if j is not None:match.add(j)
        if len(match)==1:
            j=match.pop();positions[key(r)]=j;labels[key(r)]=current[j]
    # Different glyphs may not silently bind to the same output character.
    cnt=collections.Counter(positions.values());positions={k:v for k,v in positions.items() if cnt[v]==1};labels={k:labels[k] for k in positions}
    return current,positions,labels


def export_evidence(project,flags,out):
    """One native PNG per target/reference; context retained in the review JSON."""
    import io
    from PIL import Image
    out=Path(out)/'evidence';out.mkdir(parents=True,exist_ok=True)
    with Source(project) as src:
        names={Path(n).name:n for n in src.names};cache={}
        for f in flags:
            for role,r in [('target',f['record']),('template',f['reference']),('support',f.get('second_reference')),('native_template',f.get('native_evidence',{}).get('reference')),('native_support',f.get('native_evidence',{}).get('second_reference')),('deferred_template',f.get('native_deferred_evidence',{}).get('reference')),('deferred_support',f.get('native_deferred_evidence',{}).get('second_reference'))]:
                if not r:continue
                fn=r['file']
                if fn not in cache:cache={fn:Image.open(io.BytesIO(src.bytes(names[fn]))).convert('L')}
                im=cache[fn];x,y,X,Y=r['box'];im.crop((x,max(0,y-30),X,min(im.height,Y+30))).save(out/f"{f['index']}_{role}.png")


def run_from_epub(project,candidates,current_epub,output,approvals=None,*,extended=True,geometry=True,fixed_native=True):
    current_epub=Path(current_epub);output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('输出目录必须为空')
    if geometry:
        from core.native_glyph_geometry_retry import held_queries
        target=output/'geometry_candidates';geo=held_queries(candidates,project,target);candidates=target
    else:geo={}
    _,r,_,_=load_candidates(candidates);records=r['templates']+r['queries'];current,positions,labels=bind(project,current_epub,records)
    prior=json.loads(Path(approvals).read_text()) if approvals else []
    # Geometry-only cells remain review-only, even if later reviewed. They must not
    # become templates until certified on a new independent geometry extraction.
    opts=dict(cap=8,shortlist=32,margin=.01,threshold=.20) if extended else {}
    flags,report=run(candidates,project,labels,prior,output,fixed_native=fixed_native,**opts)
    from core.native_glyph_marks import script_context_hint
    def attach_context(f):
        j=positions[key(f['record'])];f['start']=j;f['context']=current[max(0,j-12):j+13]
        if {f['before'],f['after']}=={'へ','ヘ'}:
            f['script_context_hint']=script_context_hint(current,j)
    for f in flags:attach_context(f)
    # Deferred local conflicts are retained with full source coordinates and text
    # binding, so they can still be explicitly reviewed and applied.
    deferred=[]
    for name in ('native_raw_queue.json','native_deferred_queue.json'):
        items=json.loads((output/name).read_text()) if (output/name).exists() else []
        for f in items:attach_context(f)
        dump(output/name,items)
        if name=='native_deferred_queue.json':deferred=items
    primary_ids={f['index'] for f in flags};export_evidence(project,flags+[f for f in deferred if f['index'] not in primary_ids],output);dump(output/'second_pass_queue.json',flags);report['current_epub_sha256']=sha(current_epub);report['geometry_retry']=geo;dump(output/'second_pass_summary.json',report)
    return flags,report


def reviewed_feedback(queue_dir,epub,reviewed,prior=()):
    """Return source-verified patch ledger and cumulative explicit template approvals.
    The original EPUB must still match the queue hash; unresolved rows stay pending.
    """
    queue_dir=Path(queue_dir);report=json.loads((queue_dir/'second_pass_summary.json').read_text());epub=Path(epub)
    if sha(epub)!=report['current_epub_sha256']:raise ValueError('裁决队列对应的 EPUB 已变更')
    queue=json.loads((queue_dir/'second_pass_queue.json').read_text());idx={f['index']:f for f in queue}
    if len(idx)!=len(queue):raise ValueError('duplicate queue index')
    deferred=queue_dir/'native_deferred_queue.json'
    if deferred.exists():
        for f in json.loads(deferred.read_text()):idx.setdefault(f['index'],f)
    with zipfile.ZipFile(epub) as z:_,els=sections(z);current=norm(''.join(t for _,_,_,t in els))
    approvals={key(x):x for x in prior if x.get('approved') is True};ledger=[];seen=set()
    for d in reviewed:
        if d.get('approved') is not True:continue
        i=d['index'];f=idx.get(i);label=d.get('label','');reason=d.get('reason','')
        if f is None or i in seen or len(label)!=1 or norm(label)!=label or not reason:raise ValueError('需要唯一、明确的原图核准结论')
        seen.add(i);r=f['record'];j=f['start']
        if current[j:j+1]!=f['before']:raise ValueError('stale text')
        a=dict(r,label=label,approved=True,reason=reason)
        if key(r) in approvals and approvals[key(r)]['label']!=label:raise ValueError('已有核准模板冲突，请先重新审核旧模板')
        approvals[key(r)]=a
        if label!=f['before']:
            ledger.append({'start':j,'end':j+1,'before':f['before'],'after':label,'evidence':[{'file':r['file'],'sha256':r['source_sha256'],'box':r['box']}],'reason':reason})
    return sorted(ledger,key=lambda x:x['start']),list(approvals.values())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project');p.add_argument('candidates');p.add_argument('current_epub',type=Path);p.add_argument('output',type=Path);p.add_argument('--approvals',type=Path);p.add_argument('--strict',action='store_true');p.add_argument('--no-geometry',action='store_true');p.add_argument('--legacy-only',action='store_true');a=p.parse_args()
    _,report=run_from_epub(a.project,a.candidates,a.current_epub,a.output,a.approvals,extended=not a.strict,geometry=not a.no_geometry,fixed_native=not a.legacy_only);print(report)
if __name__=='__main__':main()
