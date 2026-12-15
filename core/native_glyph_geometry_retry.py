"""Second-pass queries for previously held columns, never template seeds.
Use previously independently fitted native cuts and only map when at least one
independent OCR column has the same count. Ambiguous geometry stays a hold.
"""
import collections,hashlib
from pathlib import Path
import numpy as np
from core.native_glyph_workspace import Source,norm,read,dump
from core.native_glyph_candidate_store import load_candidates,persist_candidates


def held_queries(candidate_dir,project,output):
    candidate_dir=Path(candidate_dir);output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('output must be empty')
    m,r,a,q=load_candidates(candidate_dir);size=m.get('canvas_size',48);holds=read(candidate_dir/'column_holds.json');hashes=read(candidate_dir/'source_hashes.json');counts=collections.Counter();extra=[];tiles=[];existing={(v['file'],v['column_id'],v['pos']) for v in r['templates']+r['queries']}
    with Source(project) as src:
        names={Path(n).name:n for n in src.names};cache={}
        for h in holds:
            if h['reason'] not in ('geometry_hold','length_hold') or h.get('cross')!=0 or not h.get('cuts') or len(set(h.get('column_ids',[])))!=1:continue
            counts['columns_considered']+=1;fn=h['file'];cid=h['column_ids'][0];left,_,right,_=h['wall'];cuts=h['cuts']
            if fn not in cache:
                raw=src.bytes(names[fn]);
                if hashlib.sha256(raw).hexdigest()!=hashes[fn]:raise ValueError('stale source')
                cache={fn:src.page(names[fn])}
            pg=cache[fn];slots=[]
            for u,v in zip(cuts,cuts[1:]):
                if not(0<=u<v<=pg.shape[0] and 0<=left<right<=pg.shape[1]):raise ValueError('invalid cut')
                tile=pg[u:v,left:right].copy();tile[:,0]=255;tile[:,-1]=255
                if (tile<220).any():slots.append((u,v,tile))
            if len(slots)!=h['slots']:counts['raw_count_hold']+=1;continue
            texts={k:norm(t) for k,t in h['ocr'].items() if len(norm(t))==len(slots)}
            if not texts:counts['length_hold']+=1;continue
            if not all(0<t.shape[0]<=size-4 and 0<t.shape[1]<=size-4 for _,_,t in slots):counts['size_hold']+=1;continue
            counts['query_columns']+=1
            for i,(u,v,tile) in enumerate(slots):
                if (fn,cid,i) in existing:continue
                hh,ww=tile.shape;out=np.zeros((size,size),np.uint8);y=(size-hh)//2;x=(size-ww)//2;out[y:y+hh,x:x+ww]=255-tile
                labels={k:t[i] for k,t in texts.items()};extra.append({'file':fn,'column_id':cid,'pos':i,'box':[left,u,right,v],'wall':h['wall'],'source_sha256':hashes[fn],'tile_sha256':hashlib.sha256(tile.tobytes()).hexdigest(),'clean':False,'models':list(labels),'ocr_labels':labels,'labels':sorted(set(labels.values())),'slot_count':len(slots),'review_only':True});tiles.append(out)
    output.mkdir(parents=True,exist_ok=True);qq=np.concatenate([q,np.asarray(tiles,np.uint8).reshape(-1,size,size)])
    persist_candidates(output,a,r['templates'],qq,r['queries']+extra);dump(output/'geometry_retry_summary.json',dict(counts,additional_queries=len(extra),automatic_changes=0,reference_used=False));return dict(counts,additional_queries=len(extra))
