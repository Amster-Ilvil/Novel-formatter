"""Native-page conservative geometry comparison; no reference text, no auto approval."""
from __future__ import annotations
from collections import defaultdict, Counter
from difflib import SequenceMatcher
from statistics import median
import hashlib, math, re, unicodedata
from pathlib import Path

def compact(s):
    return ''.join(c for c in unicodedata.normalize('NFC',str(s or '')) if not c.isspace())

def box(b):
    q=b.bbox
    if not q:return None
    r=(q.x,q.y,q.x+q.w,q.y+q.h)
    return r if all(math.isfinite(x) for x in r) and 0<=r[0]<r[2]<=1.00001 and 0<=r[1]<r[3]<=1.00001 else None

def direction(b):
    x=str(b.text_direction or (b.metadata or {}).get('direction','')).lower()
    if 'vertical' in x or 'top_to_bottom' in x:return 'v'
    if 'horizontal' in x or 'left_to_right' in x or 'right_to_left' in x:return 'h'
    return ''

def geometry_score(a,b):
    x,y=box(a),box(b)
    if x is None or y is None or not direction(a) or direction(a)!=direction(b):return None
    if direction(a)=='h':x=(x[1],x[0],x[3],x[2]);y=(y[1],y[0],y[3],y[2])
    w=x[2]-x[0]; z=y[2]-y[0]; h=x[3]-x[1]; k=y[3]-y[1]
    ox=max(0,min(x[2],y[2])-max(x[0],y[0]));oy=max(0,min(x[3],y[3])-max(x[1],y[1]))
    # Cross-axis width and centre must agree, ruling out narrow ruby side lines.
    if not .60<=z/w<=1.85 or ox/min(w,z)<.70:return None
    if abs((x[0]+x[2]-y[0]-y[2])/2)>.38*w:return None
    if oy/min(h,k)<.78 or oy/max(h,k)<.72:return None
    return .55*ox/max(w,z)+.45*oy/max(h,k)

def unique_matches(anchor,other):
    candidates={}
    for j,b in enumerate(other):
        ranked=sorted(((score,i) for i,a in enumerate(anchor) if (score:=geometry_score(a,b)) is not None),reverse=True)
        if ranked and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.15):
            candidates[j]=(ranked[0][1],ranked[0][0])
    owners=defaultdict(list)
    for j,(i,score) in candidates.items():owners[i].append((score,j))
    # Split/merged/ambiguous boxes are evidence-only until explicit review.
    return {i:xs[0][1] for i,xs in owners.items() if len(xs)==1}

def ordered_blocks(blocks):
    # Raw native order may be arbitrary; only reorder a homogeneous direction.
    ds={direction(b) for b in blocks}
    if ds=={'h'}:
        return sorted(blocks,key=lambda b:((box(b)[1]+box(b)[3])/2,box(b)[0]))
    if ds=={'v'}:
        return sorted(blocks,key=lambda b:(-(box(b)[0]+box(b)[2])/2,box(b)[1]))
    return list(blocks)

def choose(texts,labels):
    """Select a provisional original candidate; never create new text/approval."""
    vals=[compact(s) for s in texts]
    base=vals[0]
    if not base:return 0,'anchor_empty_review'
    counts=Counter(v for v in vals if v)
    if counts[base]>=2:return 0,'anchor_supported'
    alternatives=[(i,v) for i,v in enumerate(vals[1:],1) if v and v!=base]
    for i,v in alternatives:
        if counts[v]>=2 and SequenceMatcher(None,base,v,autojunk=False).ratio()>=.78:
            # Do not delete a numeric token or a closing punctuation mark.
            if re.findall(r'[0-9０-９]+',base)!=re.findall(r'[0-9０-９]+',v):continue
            if base[-1:] in '。！？」』' and v[-1:]!=base[-1:]:continue
            return i,'independent_candidate_support'
    for i,v in alternatives:
        if 'screen' not in labels[i].lower():continue
        if len(base)<5 or len(v)!=len(base):continue
        dif=[(x,y) for x,y in zip(base,v) if x!=y]
        if not 1<=len(dif)<=max(1,int(len(base)*.10)):continue
        # Single-source replacement is allowed only for local Japanese glyph
        # substitutions in the same physical slot. Numbers/punctuation stay pending.
        def jp(c):return '\u3041'<=c<='\u30fa' or '\u3400'<=c<='\u9fff'
        if all(jp(x) and jp(y) for x,y in dif):
            return i,'geometry_local_substitution_pending'
    return 0,'anchor_pending'

def compare_native(docs,labels):
    """Only for native, physical-block NDL-first documents with verified page bytes.

    Already reflowed and fixed-column production data keep their existing path.
    Missing coverage is explicit; every secondary block remains in the audit.
    """
    from engine.multi_ocr_compare import MultiOcrComparison,MultiOcrRow,_finalize_comparison
    from models.document import BlockType
    if len(docs)<2 or 'ndl' not in str(docs[0].metadata.source_engine).lower():return None
    if not any('screen' in str(d.metadata.source_engine).lower() for d in docs[1:]):return None
    if any(getattr(d.metadata,'column_sentence_reflow_applied',False) for d in docs):return None
    if any(not d.pages for d in docs):return None
    maps=[{p.page_no:p for p in d.pages} for d in docs]
    if any(len(m)!=len(d.pages) for m,d in zip(maps,docs)):return None
    groups=[]
    for d in docs:
        g=defaultdict(list)
        for idx,b in enumerate(d.blocks):
            if b.type not in {BlockType.PARAGRAPH,BlockType.DIALOGUE,BlockType.CHAPTER,BlockType.SECTION,BlockType.RUBY,BlockType.COLOPHON,BlockType.HEADER_FOOTER,BlockType.FOOTNOTE}:return None
            if not box(b) or not direction(b) or b.page not in maps[len(groups)]:return None
            if (b.metadata or {}).get('source_column_ids') or (b.metadata or {}).get('column_consensus_seeded'):return None
            g[b.page].append((idx,b))
        groups.append(g)
    if set().union(*(set(m) for m in maps))!=set(maps[0]):return None
    if not groups[0]:return None
    audit={}; rows=[]; choices=[]
    hashes={}
    def digest(path):
        key=str(Path(path).resolve())
        if key not in hashes:hashes[key]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return hashes[key]
    for page in sorted(maps[0]):
        avail=[m[page] for m in maps if page in m]
        if any(not p.image_path for p in avail):return None
        try: ds={digest(p.image_path) for p in avail}
        except OSError:return None
        if len(ds)!=1:raise ValueError(f'native geometry: page {page} source image mismatch')
        primary=groups[0].get(page,[])
        base=[b for _,b in primary]
        matches=[unique_matches(base,[b for _,b in g.get(page,[])]) for g in groups[1:]]
        used=[set(m.values()) for m in matches]
        order=ordered_blocks(base)
        idxs={id(b):i for i,b in enumerate(base)}
        page_audit={'sha256':next(iter(ds)),'unassigned':[],'missing_slots':[],'rows':[]}
        for i,b in enumerate(order):
            j=idxs[id(b)]
            texts=[b.text];confs=[float(b.confidence or 0)];ids=[b.id];missing=[];statuses=['recognized']
            for slot,(g,m) in enumerate(zip(groups[1:],matches),1):
                if j not in m:
                    texts.append('');confs.append(0.);ids.append(None);missing.append(slot);statuses.append('not_observed_or_unmatched')
                    continue
                ob=g[page][m[j]][1]; rejected=bool((ob.metadata or {}).get('recognition_error'));texts.append('' if rejected else ob.text);confs.append(0. if rejected else float(ob.confidence or 0));ids.append(ob.id);statuses.append('rejected' if rejected else 'recognized')
            ch,reason=choose(texts,labels)
            if b.type in {BlockType.RUBY,BlockType.HEADER_FOOTER,BlockType.FOOTNOTE}:ch=0;reason='structure_review'
            row=MultiOcrRow(index=len(rows),texts=texts,model_confidences=tuple(confs),
                primary_unit_index=len(rows),primary_block_index=primary[j][0],primary_block_indices=(primary[j][0],),
                primary_block_id=b.id,block_type=b.type.value,page=page,atomic=b.type in {BlockType.CHAPTER,BlockType.SECTION},
                alignment_status='native_geometry_guard')
            rows.append(row); choices.append((ch,reason,missing))
            page_audit['rows'].append({'rejection_evidence':[groups[slot][page][matches[slot-1][j]][1].to_dict() for slot in range(1,len(docs)) if statuses[slot]=='rejected'],'block_ids':ids,'missing_model_slots':missing,'model_statuses':statuses,'provisional_reason':reason})
        for slot,g in enumerate(groups[1:],1):
            for j,(_,b) in enumerate(g.get(page,[])):
                if j not in used[slot-1]:
                    page_audit['unassigned'].append({'slot':slot,'block':b.to_dict(),'reason':'not_uniquely_owned'})
        page_audit['missing_slots']=[i for i,g in enumerate(groups) if page not in g]
        audit[str(page)]=page_audit
    comp=MultiOcrComparison(labels=list(labels),rows=rows,alignment_mode='native_geometry_guard',native_geometry_audit=audit)
    _finalize_comparison(comp)
    from engine.publication_evidence_integrated import row_evidence, boundary_evidence
    from engine.publication_evidence_reconcile import proposals, norm
    by_page=defaultdict(list)
    for row in comp.rows:by_page[str(row.page)].append(row)
    streams_by_page={}
    for page,rr in by_page.items():
        page_audit=audit[page]
        if len(rr)!=len(page_audit["rows"]):raise ValueError("publication row inventory mismatch")
        for row,item in zip(rr,page_audit["rows"]):
            if item["block_ids"][0]!=row.primary_block_id:raise ValueError("publication row identity mismatch")
            observations=[{"engine":str(d.metadata.source_engine).lower(),"raw_text":t,
                           "recognition_status":status} for d,t,status in zip(docs,row.texts,item["model_statuses"])]
            item["publication_evidence"]=row_evidence(row.output_text,observations,page_audit["sha256"])
        # Whole-page streams are independent sources, never synthetic votes.
        # Retain only real observations and original reading order. Reject
        # incomplete columns, but permit independent native page layouts.
        sources={}
        for slot,g in enumerate(groups):
            original=[b for _,b in g.get(int(page),[])]
            if not original or any((b.metadata or {}).get("recognition_error") for b in original):continue
            if slot and not ('screen' in str(docs[slot].metadata.source_engine).lower()) and len(original)!=len(rr):continue
            family=str(docs[slot].metadata.source_engine).lower()
            if sum(str(d.metadata.source_engine).lower()==family for d in docs)!=1:continue
            sources[family]=''.join(norm(b.text) for b in ordered_blocks(original) if b.type not in {BlockType.RUBY,BlockType.HEADER_FOOTER,BlockType.FOOTNOTE})
        baseline=''.join(norm(r.output_text) for r in rr)
        draft,ev=proposals(baseline,sources,page_sha256=page_audit["sha256"],source_sha256=page_audit["sha256"])
        ev["provisional_text"]=draft
        page_audit["publication_page_evidence"]=ev
        streams_by_page[page]=(baseline,sources)
    for a,b in zip(sorted(by_page,key=int),sorted(by_page,key=int)[1:]):
        if int(b)!=int(a)+1:continue
        left,ls=streams_by_page[a];right,rs=streams_by_page[b]
        hints=boundary_evidence(left,right,ls,rs,audit[a]["sha256"],audit[b]["sha256"])
        if hints:audit[b]["publication_boundary_evidence"]={"left_page":a,"hints":hints,"approved":False}
    return comp
