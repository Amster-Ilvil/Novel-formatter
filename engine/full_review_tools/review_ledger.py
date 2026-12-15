"""Resumable R5 review ledger. Append complete page snapshots; revisions require
an explicit previous digest. No reference text input, no implicit approval.
The hash chain is an integrity check, not a signature or proof of visual truth.
"""
from __future__ import annotations
import argparse, collections, json, os, tempfile, hashlib
from pathlib import Path
if __package__:
    from .review_roundtrip import sha,stable_sha,iter_jsonl,load_jsonl,dump_jsonl,check_page,apply_page
else:
    from review_roundtrip import sha,stable_sha,iter_jsonl,load_jsonl,dump_jsonl,check_page,apply_page


def load_workspace(root):
    root = Path(root)
    manifest = (root / 'manifest.json').read_bytes()
    meta = json.loads(manifest.decode('utf-8'))
    hasher = hashlib.sha256()
    idx = {}
    for page in iter_jsonl(root / 'pages.jsonl', hasher=hasher):
        ident = page['page']
        if ident in idx:
            raise ValueError('page inventory mismatch')
        idx[ident] = page
    if hasher.hexdigest() != meta['pages_jsonl_sha256']:
        raise ValueError('workspace hash mismatch')
    if len(idx) != meta['pages']:
        raise ValueError('page inventory mismatch')
    return root, idx, sha(manifest)


def validate_snapshot(p,d):
    for i in d.get('insertions',[]):
        if i.get('role','body') not in {'body','chapter_heading'}:raise ValueError('unknown insertion role')
    for a in d.get('decisions',[]):
        if a.get('role','body') not in {'body','chapter_heading'}:raise ValueError('unknown row role')
        if a.get('role')=='chapter_heading' and (a.get('action')=='uncertain' or not str(a.get('reason','')).strip() or not str(a.get('after','')).strip()):raise ValueError('heading requires explicit visual confirmation and reason')
    return apply_page(p,d)


def validate_revision(old,new):
    # A revision is explicit but must not silently drop previously adjudicated rows/observations/insertions.
    for field,k in [('decisions','row_id'),('unassigned_decisions','review_id'),('insertions','insertion_id'),('fusion_group_decisions','group_id'),('ruby_reviews','reading_row_id')]:
        if not {x[k] for x in old.get(field,[])}<={x[k] for x in new.get(field,[])}:
            raise ValueError('revision would drop previous evidence: '+field)


def load_ledger(path,root,idx,workspace_sha):
    path=Path(path)
    if not path.exists():return {'schema':'nf_review_ledger_v1','workspace_manifest_sha256':workspace_sha,'events':[]},{}
    data=json.loads(path.read_text(encoding='utf-8'));latest={};prev='GENESIS'
    if data.get('schema')!='nf_review_ledger_v1' or data.get('workspace_manifest_sha256')!=workspace_sha:raise ValueError('wrong workspace or ledger schema')
    for e in data['events']:
        payload={k:v for k,v in e.items() if k!='event_sha256'}
        if e['previous_event_sha256']!=prev or stable_sha(payload)!=e['event_sha256']:raise ValueError('ledger chain mismatch')
        if not e['decisions'] or len({d['page'] for d in e['decisions']})!=len(e['decisions']):raise ValueError('duplicate or empty event')
        if e['decisions_sha256']!=stable_sha(e['decisions']):raise ValueError('decision payload mismatch')
        revisions=e['revisions'];used=set()
        for d in e['decisions']:
            page=d['page'];p=idx.get(page)
            if p is None:raise ValueError('unknown page')
            validate_snapshot(p,d)
            if page in latest:
                if revisions.get(page)!=stable_sha(latest[page]):raise ValueError('unexpected revision')
                validate_revision(latest[page],d);used.add(page)
            latest[page]=d
        if set(revisions)!=used:raise ValueError('unused revision authorization')
        prev=e['event_sha256']
    return data,latest


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.ledger-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def _append_unlocked(root,ledger_path,decisions_path,revisions=None,*,_workspace=None):
    root,idx,digest=_workspace if _workspace is not None else load_workspace(root);data,latest=load_ledger(ledger_path,root,idx,digest);incoming=load_jsonl(decisions_path);revisions=revisions or {}
    if not incoming or len({d['page'] for d in incoming})!=len(incoming):raise ValueError('duplicate/empty incoming pages')
    pending=[];used={};identical=0
    for d in incoming:
        page=d['page'];p=idx.get(page)
        if p is None:raise ValueError('unknown page: '+page)
        check_page(root,p);validate_snapshot(p,d)
        if page in latest:
            old=latest[page]
            if stable_sha(old)==stable_sha(d):identical+=1;continue
            if revisions.get(page)!=stable_sha(old):raise ValueError('conflicting page; explicit revision required: '+page)
            validate_revision(old,d);used[page]=revisions[page]
        pending.append(d)
    if set(revisions)!=set(used):raise ValueError('unused revision authorization')
    if pending:
        e={'previous_event_sha256':data['events'][-1]['event_sha256'] if data['events'] else 'GENESIS','decisions':pending,'decisions_sha256':stable_sha(pending),'revisions':used}
        e['event_sha256']=stable_sha(e);data['events'].append(e);atomic_json(ledger_path,data)
    return {'accepted_pages':len(pending),'identical_skipped':identical,'events':len(data['events'])}


def append(root,ledger_path,decisions_path,revisions=None,*,_workspace=None):
    # Atomic single-writer lock. A crashed process can leave a lock; recovery is explicit.
    path=Path(ledger_path);path.parent.mkdir(parents=True,exist_ok=True)
    lock=path.with_name(path.name+'.lock')
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError as e:raise ValueError('ledger locked: verify no writer is running before removing a stale lock') from e
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd)
        return _append_unlocked(root,ledger_path,decisions_path,revisions,_workspace=_workspace)
    finally:
        lock.unlink()

def export(root,ledger_path,output,*,_workspace=None):
    root,idx,digest=_workspace if _workspace is not None else load_workspace(root);data,latest=load_ledger(ledger_path,root,idx,digest);output=Path(output)
    if output.exists():raise ValueError('output already exists')
    out=[];structure=[];body_view=[];status=[]
    for page,p in idx.items():
        check_page(root,p);d=latest.get(page,{k:p[k] for k in ('page','source_sha256','rows_sha256')});res=validate_snapshot(p,d);out.append(res)
        # Separate only visually classified headings, retaining them in the source-faithful draft.
        decisions={a['row_id']:a for a in d.get('decisions',[])}
        by_anchor=collections.defaultdict(list)
        for i in d.get('insertions',[]):
            if i.get('role','body')=='body':by_anchor[i['after_row_id']].append(i['text'])
            else:structure.append({'page':page,'source_sha256':p['source_sha256'],'origin':'recovered_insertion',**i})
        consumed={a['reading_row_id'] for a in d.get('ruby_reviews',[]) if a['action']=='bind'}
        view=list(by_anchor[None])
        for r in p['rows']:
            a=decisions.get(r['row_id'],{});text=a.get('after',r['before'])
            if a.get('role')=='chapter_heading':
                structure.append({'page':page,'source_sha256':p['source_sha256'],'origin':'existing_row','row_id':r['row_id'],'text':text,'box_xyxy':r.get('box_xyxy'),'reason':a['reason'],'role':'chapter_heading'})
            elif r['row_id'] not in consumed:view.append(text)
            view.extend(by_anchor[r['row_id']])
        body_view.append(view)
        status.append({'page':page,'review_complete':res['review_complete'],'counts':res['counts'],'decision_sha256':stable_sha(d) if page in latest else None})
    output.mkdir(parents=True);dump_jsonl(output/'applied_pages.jsonl',out);dump_jsonl(output/'review_status.jsonl',status);dump_jsonl(output/'structure_insertions.jsonl',structure)
    (output/'draft_with_structure.txt').write_text('\n\n'.join('\n'.join(p['raw_rows']) for p in out),encoding='utf-8')
    (output/'diagnostic_body_without_reviewed_headings.txt').write_text('\n\n'.join('\n'.join(r) for r in body_view),encoding='utf-8')
    meta={'pages':len(out),'review_complete_pages':sum(p['review_complete'] for p in out),'pending_pages':sum(not p['review_complete'] for p in out),'counts':dict(sum((collections.Counter(p['counts']) for p in out),collections.Counter())),'structural_insertions':sum(s['origin']=='recovered_insertion' for s in structure),'structural_existing_rows':sum(s['origin']=='existing_row' for s in structure),'events':len(data['events']),'status':'REVIEW_DRAFT_NOT_PUBLICATION','note':'Visible-text completion is not proof of exact Unicode or Ruby/EPUB accuracy.'}
    atomic_json(output/'summary.json',meta);return meta

if __name__=='__main__':
    a=argparse.ArgumentParser();sub=a.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('append');p.add_argument('workspace');p.add_argument('ledger');p.add_argument('decisions');p.add_argument('--revisions-json')
    p=sub.add_parser('export');p.add_argument('workspace');p.add_argument('ledger');p.add_argument('output')
    v=a.parse_args();result=append(v.workspace,v.ledger,v.decisions,json.loads(Path(v.revisions_json).read_text(encoding='utf-8')) if v.revisions_json else None) if v.cmd=='append' else export(v.workspace,v.ledger,v.output)
    print(json.dumps(result,ensure_ascii=False,indent=2))
