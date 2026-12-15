"""Full-page evidence review protocol. No truth/reference input, no write to source.
A decision is a page-level transaction based on exact image and OCR hashes.
Unreviewed rows are never implicitly approved. Missing columns require explicit
insertions with source coordinates and a review rationale. Output is a new draft.
"""
from __future__ import annotations
import argparse, hashlib, json, re, unicodedata
from pathlib import Path
from collections import Counter


def sha(data): return hashlib.sha256(data).hexdigest()
def stable_sha(obj): return sha(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())
def iter_jsonl(path, *, hasher=None):
    """Read physical UTF-8 JSON lines; U+0085/U+2028/U+2029 are valid string data."""
    with Path(path).open('rb') as stream:
        for raw in stream:
            if hasher is not None:
                hasher.update(raw)  # includes the original LF/CRLF bytes
            if raw.strip():
                yield json.loads(raw.decode('utf-8'))


def load_jsonl(path):
    return list(iter_jsonl(path))
def dump_jsonl(path,rows): Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

def check_page(root,p):
    path=(root/p['image']).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():raise ValueError('invalid image path')
    if sha(path.read_bytes())!=p['source_sha256']:raise ValueError('source hash changed: '+p['page'])
    if stable_sha(p['rows'])!=p['rows_sha256']:raise ValueError('OCR rows changed: '+p['page'])
    ids=[r['row_id'] for r in p['rows']]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate row IDs')
    if any(r['before_sha256']!=sha(r['before'].encode()) for r in p['rows']):raise ValueError('invalid before hash')


def apply_page(p,d):
    """Return raw physical rows and status. Keep every undecided row untouched."""
    if d.get('page')!=p['page'] or d.get('source_sha256')!=p['source_sha256'] or d.get('rows_sha256')!=p['rows_sha256']:raise ValueError('stale page decision')
    rows={r['row_id']:r for r in p['rows']}; seen={}; counts=Counter()
    for a in d.get('decisions',[]):
        rid=a['row_id'];r=rows.get(rid)
        if r is None or rid in seen or a.get('before_sha256')!=r['before_sha256']:raise ValueError('unknown, duplicate or stale row')
        action=a.get('action');text=a.get('after')
        if action not in {'keep','replace','uncertain'}:raise ValueError('invalid action')
        if action in {'keep','uncertain'} and text!=r['before']:raise ValueError('silent text change')
        if action=='replace' and (not isinstance(text,str) or text==r['before'] or not str(a.get('reason','')).strip()):raise ValueError('replacement requires changed text and reason')
        seen[rid]=a;counts[action]+=1
    # Standalone workspace tools can load the copied local Ruby helper.
    try:from engine.publication_ruby_review import validate_reviews
    except ImportError:from publication_ruby_review import validate_reviews
    ruby_bound,ruby_pending=validate_reviews(p,d)
    consumed={a['reading_row_id'] for a in ruby_bound}
    insertions={};seen_insert=set();w,h=p['size']
    for a in d.get('insertions',[]):
        after=a['after_row_id'];box=a.get('box_xyxy');txt=a.get('text');iid=a.get('insertion_id')
        if (after is not None and after not in rows) or not isinstance(iid,str) or not iid or iid in seen_insert:raise ValueError('invalid insertion anchor/ID')
        if not isinstance(box,list) or len(box)!=4 or not all(isinstance(v,int) for v in box) or not(0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):raise ValueError('invalid insertion box')
        if not isinstance(txt,str) or not txt.strip() or not str(a.get('reason','')).strip():raise ValueError('insertion needs text and visual reason')
        seen_insert.add(iid);insertions.setdefault(after,[]).append(a);counts['insert']+=1
    # Page order fixed except for explicit insertions; no silent reordering.
    out=[a['text'] for a in insertions.get(None,[])]
    for r in p['rows']:
        a=seen.get(r['row_id']);out.append('' if r['row_id'] in consumed else a['after'] if a else r['before']);out.extend(x['text'] for x in insertions.get(r['row_id'],[]))
    counts['unreviewed']=len(rows)-len(seen)-len(consumed)
    if p.get('publication_anchor_ruby_evidence'):
        counts['ruby_pending']=ruby_pending
        counts['ruby_bound']=len(consumed)
    structural=d.get('page_structure_review','pending')
    if structural not in {'pending','confirmed','uncertain'}:raise ValueError('invalid structural status')
    # Unassigned observations also require an explicit decision before page approval.
    unassigned={u['review_id']:u for u in p.get('unassigned',[])}; u_seen={}
    claimed=set()
    manual={u['review_id']:u for u in p.get('unassigned',[]) if 'manual_heading' in u}
    if manual:
        confirmed={rid for rid,item in seen.items() if item.get('role')=='chapter_heading'
                   and item.get('action') in {'keep','replace'} and str(item.get('reason','')).strip()
                   and str(item.get('after','')).strip()}
        inserted={item['insertion_id']:item for item in d.get('insertions',[])}
    for a in d.get('unassigned_decisions',[]):
        uid=a.get('review_id');status=a.get('status')
        if uid not in unassigned or uid in u_seen or status not in {'duplicate_existing','not_body','recovered','uncertain'} or not str(a.get('reason','')).strip():raise ValueError('invalid unassigned decision')
        if status=='recovered' and a.get('insertion_id') not in seen_insert:raise ValueError('recovered observation lacks insertion')
        if uid in manual:
            mark=manual[uid]['manual_heading']
            if status=='recovered':
                item=inserted[a['insertion_id']]
                if (item.get('role')!='chapter_heading' or item.get('box_xyxy')!=manual[uid]['crop_box_xyxy']
                        or any(type(v) is not int for v in item['box_xyxy'])
                        or item['insertion_id'] in claimed or mark['matching_row_ids']):
                    raise ValueError('手工章标题补录须关联唯一、未重复且同框的明确章标题')
                if mark['anchor_status']=='suggested' and item['after_row_id']!=mark['after_row_id']:
                    raise ValueError('手工章标题补录位置与原图阅读顺序不符，请复核')
                claimed.add(item['insertion_id'])
            elif status=='duplicate_existing':
                if not confirmed.intersection(mark['matching_row_ids']):
                    raise ValueError('手工章标题须明确确认对应原行的标题角色和视觉理由')
            elif status!='uncertain':
                raise ValueError('手工章标题未核验，不能作为非正文忽略')
        u_seen[uid]=status
    if manual:
        for key,item in inserted.items():
            if key not in claimed and any(item['box_xyxy']==u['crop_box_xyxy'] for u in manual.values()):
                raise ValueError('补录尚未关联手工章标题框')
        counts['manual_headings_pending']=sum(u_seen.get(k) in (None,'uncertain') for k in manual)
        if not rows and claimed:
            counts['manual_heading_unanchored']=len(claimed)
    counts['unassigned_pending']=len(unassigned)-len(u_seen)+sum(s=='uncertain' for s in u_seen.values())
    # No machine-verifiable claim of visual truth; this is a completion ledger only.
    # R10 whole-block boundary decisions are separate from physical-row decisions.
    # All member rows must be independently confirmed and the group may change
    # only the separators between their selected texts, not silently invent prose.
    groups={g['group_id']:g for g in (p.get('fusion_binding') or {}).get('groups',[])};group_seen={}
    for a in d.get('fusion_group_decisions',[]):
        gid=a.get('group_id');g=groups.get(gid);action=a.get('action');text=a.get('after')
        if g is None or gid in group_seen or a.get('before_sha256')!=g['before_sha256'] or action not in {'keep','replace','uncertain'} or not isinstance(text,str) or not str(a.get('reason','')).strip():raise ValueError('invalid fusion group decision')
        if action in {'keep','uncertain'} and text!=g['before']:raise ValueError('silent group change')
        if action=='replace' and text==g['before']:raise ValueError('group replacement requires change')
        if action!='uncertain':
            if any(r not in seen or seen[r]['action']=='uncertain' or seen[r].get('role','body')!='body' for r in g['row_ids']):raise ValueError('group requires confirmed body rows')
            parts=[seen[r]['after'] for r in g['row_ids']]
            # Bounded direct matching: avoid regex backtracking with long runs.
            positions={0}
            for i,part in enumerate(parts):
                nxt=set()
                for pos in positions:
                    if i:
                        ends=[pos]
                        while ends[-1]<len(text) and text[ends[-1]] in ' \t　':ends.append(ends[-1]+1)
                    else:ends=[pos]
                    nxt.update(start+len(part) for start in ends if text.startswith(part,start))
                positions=nxt
                if not positions:break
            if len(text) not in positions:raise ValueError('group text contradicts selected row texts')
        group_seen[gid]=action
    group_pending=len(groups)-len(group_seen)+sum(x=='uncertain' for x in group_seen.values())
    if groups:counts['fusion_group_pending']=group_pending
    complete=(counts['unreviewed']==0 and counts['uncertain']==0 and counts['unassigned_pending']==0 and not group_pending and not ruby_pending and not counts.get('manual_heading_unanchored') and structural=='confirmed')
    return {'page':p['page'],'raw_rows':out,'counts':dict(counts),'page_structure_review':structural,'review_complete':complete,'source_sha256':p['source_sha256'],'rows_sha256':p['rows_sha256']}


def apply_workspace(root, decisions_path, output):
    root=Path(root); output=Path(output)
    if output.exists():raise ValueError('output already exists; choose a new path')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'));
    if sha((root/'pages.jsonl').read_bytes())!=manifest['pages_jsonl_sha256']:raise ValueError('workspace manifest hash mismatch')
    pages=load_jsonl(root/'pages.jsonl');ds=load_jsonl(decisions_path);by={d['page']:d for d in ds}
    if len(pages)!=manifest['pages'] or len({p['page'] for p in pages})!=len(pages):raise ValueError('page inventory changed')
    if len(by)!=len(ds) or not set(by)<=set(p['page'] for p in pages):raise ValueError('duplicate/unknown page decision')
    out=[]
    for p in pages:
        check_page(root,p)
        d=by.get(p['page'],{'page':p['page'],'source_sha256':p['source_sha256'],'rows_sha256':p['rows_sha256'],'decisions':[]})
        out.append(apply_page(p,d))
    output.mkdir(parents=True);dump_jsonl(output/'applied_pages.jsonl',out)
    (output/'draft_raw.txt').write_text('\n\n'.join('\n'.join(p['raw_rows']) for p in out),encoding='utf-8')
    meta={'pages':len(out),'review_complete_pages':sum(p['review_complete'] for p in out),'pending_pages':sum(not p['review_complete'] for p in out),'counts':dict(sum((Counter(p['counts']) for p in out),Counter())),'status':'REVIEW_DRAFT_NOT_PUBLICATION'}
    (output/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');return meta

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('workspace');a.add_argument('decisions');a.add_argument('output');v=a.parse_args();print(json.dumps(apply_workspace(v.workspace,v.decisions,v.output),ensure_ascii=False,indent=2))
