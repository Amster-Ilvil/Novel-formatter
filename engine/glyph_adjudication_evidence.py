"""Optional book-local glyph evidence for AI adjudication, never a text vote.

Coordinate convention is original-page pixel XYXY. A proposed sequence index
is diagnostic only. Page hashes bind evidence to the current source images.
"""
from __future__ import annotations
import hashlib, json, math
from collections import defaultdict, Counter
from pathlib import Path
from difflib import SequenceMatcher

SCHEMA = 'novel_formatter.glyph_adjudication_evidence.v1'
GUIDE = '''\n## 字形证据（仅供 AI 裁决）\n`evidence/glyphs/index.json` 包含全书候选字形、原图坐标、来源、多个候选标签、未归属字符及遗漏记录。每个裁决项可使用 `glyph_evidence.local_ids`、`reference_ids` 查询相应字形 PNG；`page_unassigned_ids` 仅是同页未归属证据。标签和 proposed_index 都是候选，可能错位，不是已确认文字或独立投票。优先结合原始单列、上下文和多模型完整文本；相似字形只能辅助，不能据此强制替换或增加文字。未解锁的行仍不可修改；发现问题留作后续全文校订。电子版真值不得参与自主建库。\n'''

def _sha(data): return hashlib.sha256(data).hexdigest()
def _json(path, value): path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
def _lex(c): return len(c)==1 and ('\u3041'<=c<='\u3096' or '\u30a1'<=c<='\u30fa' or '\u3400'<=c<='\u4dbf' or '\u4e00'<=c<='\u9fff' or c in '々〆ーゝゞヽヾ')

def _contrasts(record):
    texts=[str(c.get('raw_text',c.get('text','')) or '') for c in record.get('candidates',[]) if isinstance(c,dict)]
    texts=list(dict.fromkeys(t for t in texts if t))
    out=set()
    if texts:
        for t in texts[1:]:
            for tag,a,b,c,d in SequenceMatcher(None,texts[0],t,autojunk=False).get_opcodes():
                if tag!='equal': out.update(x for x in texts[0][a:b]+t[c:d] if _lex(x))
    return sorted(out)

def export_glyph_evidence(folder, package, records, page_paths):
    bank=package.get('glyph_review_evidence')
    if bank is None: return None
    if not isinstance(bank,dict) or bank.get('schema')!=SCHEMA: raise ValueError('invalid glyph evidence schema')
    if not isinstance(bank.get('entries'),list) or not isinstance(bank.get('page_sha256'),dict): raise ValueError('invalid glyph evidence inventory')
    from PIL import Image
    root=Path(folder)/'evidence'/'glyphs';root.mkdir(parents=True,exist_ok=True)
    entries=[]; omissions=[]; bypage=defaultdict(list); local=defaultdict(list); unassigned=defaultdict(list); labels=defaultdict(list); seen=set(); sources=Counter()
    for i,e in enumerate(bank['entries']):
        if not isinstance(e,dict): omissions.append({'index':i,'reason':'invalid_entry'});continue
        try: p=int(e['page']); b=e['bbox']; assert len(b)==4 and all(math.isfinite(float(v)) for v in b)
        except (KeyError,TypeError,ValueError,AssertionError,OverflowError): omissions.append({'index':i,'reason':'invalid_geometry'});continue
        bypage[p].append((i,e))
    for p,items in sorted(bypage.items()):
        path=Path(page_paths.get(p,'')); expected=bank['page_sha256'].get(str(p),'')
        try:
            raw=path.read_bytes()
            if not expected or _sha(raw)!=expected: raise ValueError('page_hash_mismatch')
            from io import BytesIO
            im=Image.open(BytesIO(raw));im.load()
        except (OSError,ValueError) as exc:
            omissions.extend({'index':i,'page':p,'reason':'page_hash_mismatch' if str(exc)=='page_hash_mismatch' else 'page_unavailable'} for i,_ in items);continue
        with im:
            for i,e in items:
                l,t,r,b=map(float,e['bbox']); box=(max(0,math.floor(l)),max(0,math.floor(t)),min(im.width,math.ceil(r)),min(im.height,math.ceil(b)))
                if box[2]<=box[0] or box[3]<=box[1]: omissions.append({'index':i,'page':p,'reason':'empty_crop'});continue
                cid=str(e.get('cid') or ''); src=str(e.get('source') or 'unknown')
                candidates=[]
                for c in e.get('labels',[]) or []:
                    if isinstance(c,dict) and isinstance(c.get('text'),str) and c['text']:
                        candidates.append({'text':c['text'],'source':str(c.get('source') or 'unknown')})
                # Same crop can have distinct provenance; retain each claim, dedup image bytes.
                gid='g'+_sha(json.dumps([p,box,cid,src,e.get('index'),candidates],ensure_ascii=False).encode())[:24]
                if gid in seen: omissions.append({'index':i,'reason':'duplicate_claim','glyph_id':gid});continue
                seen.add(gid); image_id='p'+str(p)+'_'+_sha(str(box).encode())[:20]; rel='evidence/glyphs/'+image_id+'.png'; dest=Path(folder)/rel
                if not dest.exists(): im.crop(box).save(dest,format='PNG')
                rec={'id':gid,'page':p,'column_id':cid or None,'bbox_xyxy':list(box),'source':src,'labels':candidates,'proposed_index':e.get('index'),'alignment':str(e.get('alignment') or 'unverified'),'image':rel,'image_sha256':_sha(dest.read_bytes()),'page_sha256':expected,'authority':'visual_candidate_only','flags':e.get('flags',[])}
                entries.append(rec);sources[src]+=1
                if cid: local[p,cid].append(gid)
                else: unassigned[p].append(gid)
                for label in set(c['text'] for c in candidates):
                    if _lex(label): labels[label].append(rec)
    linked=0
    for record in records:
        p=int(record.get('page',0)); scan_pages={p}|{int(x) for x in record.get('scan_pages',[]) if x is not None}; ids=list(dict.fromkeys(g for pg in sorted(scan_pages) for cid in record.get('column_ids',[]) for g in local[pg,str(cid)]))
        page_unknown=list(dict.fromkeys(g for pg in sorted(scan_pages) for g in unassigned[pg]))
        refs=[]
        if record.get('model_action_required'):
            for label in _contrasts(record):
                used=set()
                for rec in labels.get(label,[]):
                    if rec['page'] in scan_pages or rec['page'] in used:continue
                    refs.append(rec['id']);used.add(rec['page'])
                    if len(used)==2:break
        if ids or refs or page_unknown:
            record['glyph_evidence']={'local_ids':ids,'reference_ids':list(dict.fromkeys(refs)),'page_unassigned_ids':page_unknown,'authority':'visual_candidate_only'};linked+=1
    result={'schema':SCHEMA,'authority':'visual_candidate_only','entries':entries,'omissions':omissions,'source_counts':dict(sources),'label_type_count':len(labels),'entry_count':len(entries),'linked_item_count':linked,'unique_image_count':len({e['image'] for e in entries})}
    _json(root/'index.json',result)
    return {k:result[k] for k in ('entry_count','linked_item_count','unique_image_count','label_type_count','source_counts')} | {'omission_count':len(omissions),'path':'evidence/glyphs/index.json'}
