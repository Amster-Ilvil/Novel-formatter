"""Reference-free, source-bound recovery queue. No automatic manuscript edits.
Exact block/region anchors, explicit review decisions, and export readiness.
"""
import copy, hashlib, json
from collections import defaultdict

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def blocks(doc):
    return [(i,b) for i,b in enumerate(doc.get('blocks',[])) if not b.get('metadata',{}).get('consumed') and b.get('type')!='image_ref']

def regions(b):
    return b.get('metadata',{}).get('ocr_review_regions',[])

def queue(doc, report):
    by_page=defaultdict(list)
    for i,b in blocks(doc):
        for r in regions(b):
            g=r.get('column_geometry',{}); box=tuple(g.get(k,0) for k in ('left','top','right','bottom'))
            if r.get('page') is not None:by_page[r['page']].append((i,b,r,box))
    tasks=[]
    for f in report.get('findings',[]):
        p=f['page']; rows=by_page[p]; valid=[q for q in rows if q[3][0]<q[3][2] and q[3][1]<q[3][3]]
        refs=[]; mode='manual_scope'; box=f.get('box'); target=None
        if box and f['kind']=='sparse_vertical_review':
            x,y,r,b=box
            right=sorted([q for q in valid if q[3][0]>=r],key=lambda q:q[3][0]);left=sorted([q for q in valid if q[3][2]<=x],key=lambda q:-q[3][2]);overlap=[q for q in valid if q[3][0]<r and q[3][2]>x]
            if overlap: refs=overlap;mode='overlapping_scope'
            elif right and left:
                refs=[right[0],left[0]];mode='inside_block' if refs[0][0]==refs[1][0] else 'between_blocks'
                if mode=='between_blocks' and refs[0][0]+1!=refs[1][0]:mode='manual_scope'
            elif right or left:
                refs=[(right or left)[0]];mode='page_edge_anchor'
        if not refs: refs=rows
        # Only an isolated placeholder block entirely attributable to this one page
        # can be replaced as a whole. Multi-page placeholder runs are never guessed.
        isolated={q[0]:q[1] for q in rows if q[1].get('text','').strip()=='□' and q[1].get('page')==p and {z.get('page') for z in regions(q[1])}=={p}}
        if len(isolated)==1 and not valid:
            i,b=next(iter(isolated.items()));target={'block_index':i,'block_id':b.get('id'),'before':'□','text_sha256':digest(b.get('text',''))};mode='isolated_placeholder_group'
        anchors=[]
        for i,b,r,bb in refs:
            a={'block_index':i,'block_id':b.get('id'),'block_page':b.get('page'),'source_page':r.get('page'),'column_id':r.get('column_id'),'box':list(bb),'text_sha256':digest(b.get('text','')),'text':b.get('text','')}
            if a not in anchors:anchors.append(a)
        item=copy.deepcopy(f);item.update(id=digest([p,f['kind'],box])[:24],mode=mode,anchors=anchors,target=target,status='pending')
        tasks.append(item)
    return {'schema':'recovery-review-queue-v1','document_sha256':digest(doc),'source_report_sha256':digest(report),'page_lineage_hash':report.get('page_lineage_hash'),'tasks':tasks,'pending_scan':report.get('pending',0),'errors':report.get('errors',[]),'review_only':True,'auto_propagate':False}

def readiness(doc, q):
    """Conservative: old evidence cannot certify changed text. Draft remains possible."""
    placeholders=sum(b.get('text','').count('□') for _,b in blocks(doc))
    if not q or q.get('schema')!='recovery-review-queue-v1':return {'ready':False,'reason':'missing_queue','placeholders':placeholders}
    if digest(doc)!=q.get('document_sha256'):return {'ready':False,'reason':'stale_document','placeholders':placeholders}
    pending=len(q.get('tasks',[])); ready=not (pending or placeholders or q.get('pending_scan') or q.get('errors'))
    return {'ready':ready,'reason':'ready' if ready else 'pending_review','pending':pending,'placeholders':placeholders,'pending_scan':q.get('pending_scan',0)}

def preview_isolated(doc,q,page,confirmed_text_by_id):
    """Explicitly reviewed replacement preview on a copy, never commits a project.
    All geometric findings for this isolated block require supplied nonempty text.
    Re-run audit after applying through an authorized editing workflow.
    """
    if digest(doc)!=q.get('document_sha256'):raise ValueError('stale document')
    group=[t for t in q['tasks'] if t['page']==page and t.get('box')]
    if not group or any(t['mode']!='isolated_placeholder_group' for t in group):raise ValueError('not an isolated placeholder group')
    if set(confirmed_text_by_id)!={t['id'] for t in group}:raise ValueError('all group candidates must be explicitly reviewed')
    targets=[t['target'] for t in group]
    if any(x!=targets[0] for x in targets):raise ValueError('conflicting target')
    group.sort(key=lambda t:(-t['box'][0],t['box'][1]))
    if any(t['kind']!='sparse_vertical_review' for t in group):raise ValueError('mixed orientation requires manual review')
    values=[confirmed_text_by_id[t['id']] for t in group]
    if any(not isinstance(v,str) or not v.strip() or '□' in v for v in values):raise ValueError('unresolved candidate')
    target=targets[0];new=copy.deepcopy(doc);b=new['blocks'][target['block_index']]
    if b.get('id')!=target['block_id'] or b.get('text')!=target['before']:raise ValueError('stale block')
    b['text']='\n'.join(values);b.setdefault('metadata',{})['native_recovery_preview']={'page':page,'evidence':[{'id':t['id'],'box':t['box'],'text':v} for t,v in zip(group,values)],'source_document_sha256':q['document_sha256'],'review_only':True}
    return new

def preview_insertion(doc,q,task_id,block_id,offset,left,right,text):
    """Human-specified insertion, with exact neighboring text and original evidence.
    Does not infer offsets from approximate geometry or commit any files.
    """
    if digest(doc)!=q.get('document_sha256'):raise ValueError('stale document')
    ts=[t for t in q['tasks'] if t['id']==task_id]
    if len(ts)!=1 or ts[0]['mode'] not in ('inside_block','page_edge_anchor'):raise ValueError('manual scope required')
    t=ts[0];anchors=[a for a in t['anchors'] if a['block_id']==block_id]
    if not anchors:raise ValueError('unanchored block')
    i=anchors[0]['block_index'];b=doc['blocks'][i];s=b.get('text','')
    if b.get('id')!=block_id or digest(s)!=anchors[0]['text_sha256']:raise ValueError('stale block')
    if not isinstance(offset,int) or not left or not right or not (len(left)<=offset<=len(s)-len(right)) or s[offset-len(left):offset]!=left or s[offset:offset+len(right)]!=right or s.count(left+right)!=1:raise ValueError('ambiguous insertion context')
    if not isinstance(text,str) or not text.strip() or '□' in text:raise ValueError('unresolved candidate')
    new=copy.deepcopy(doc);b=new['blocks'][i];b['text']=s[:offset]+text+s[offset:];b.setdefault('metadata',{})['native_recovery_preview']={'page':t['page'],'evidence':[{'id':t['id'],'box':t['box'],'text':text}],'source_document_sha256':q['document_sha256'],'review_only':True}
    return new

def project_readiness(manager,doc):
    """Read only, fail closed if any project evidence is missing or changed."""
    from pathlib import Path
    path=Path(manager.active_project).resolve()/'artifacts'/'native_coverage'
    try:
        qpath=path/'recovery_queue.json';rpath=path/'sparse_review.json'
        if qpath.resolve()!=qpath or rpath.resolve()!=rpath:raise ValueError('redirected report')
        q=json.loads(qpath.read_text(encoding='utf8'));r=json.loads(rpath.read_text(encoding='utf8'))
        if q.get('source_report_sha256')!=digest(r) or q.get('page_lineage_hash')!=manager.current_page_lineage_hash():raise ValueError('stale report lineage')
        return readiness(doc,q)
    except Exception:return {'ready':False,'reason':'missing_or_stale_evidence','placeholders':sum(b.get('text','').count('□') for _,b in blocks(doc))}
