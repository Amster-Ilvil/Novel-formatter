"""V74: portable, read-only full-volume native glyph review.
python -m tools.native_glyph_all_agreement_review PROJECT_OR_ZIP OUTPUT
No automatic corrections, no reference EPUB, no permanent bank writes.
"""
import argparse, collections, hashlib, json, os, re, time
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('NUMBA_NUM_THREADS','4')
import numpy as np
from PIL import Image, ImageDraw
from core.native_glyph_workspace import Source, norm, dump
from adapters.native_glyph_adaptive import boxes_from_history
from adapters.native_glyph_coverage import uncovered
from adapters.native_glyph_straight_grid import straight_page
from adapters.native_glyph_independent_grid import segment, pitch_est
from core.native_glyph_selfcheck import scan, collide, altsearch
from adapters.native_glyph_book_profile import analysis_mask, adaptive_pitch, adaptive_segment


def canvas(tile, size=48):
    h,w=tile.shape
    if not (0<h<=size-8 and 0<w<=size-4):return None
    out=np.zeros((size,size),np.uint8);y=(size-h)//2;x=(size-w)//2
    out[y:y+h,x:x+w]=255-tile
    return out


def wall_tile(q,s,u,v):
    """Crop only the certified straight wall, not the empty inter-column slot."""
    left,right=s["bounds"][0],s["bounds"][2]
    x0,x1=left-s["roi"][0],right-s["roi"][0]
    if not 0<=x0<x1<=q.shape[1]:raise ValueError("正文列边界超出 ROI")
    return q[u:v,x0:x1],[left,s["roi"][1]+u,right,s["roi"][1]+v]


def heading(text):
    return bool(re.match(r'^[◆◇■□●○★☆\s]*第[0-9一二三四五六七八九十百〇零]+[話章節幕]',text)) or bool(text and all(c in '◆◇■□●○★☆' for c in text))


def run(project,out,max_pages=None,evidence_limit=120, *, page_names=None, adaptive=True):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('输出目录必须为空；每卷使用不同的目录')
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic();R=[];A=[];Q=[];QA=[];holds=[];counts=collections.Counter();hashes={}
    with Source(project) as src:
        models,status=src.history()
        if status!='loaded':raise ValueError(status)
        unique={}
        for m in models:
            if m['engine']=='unknown' or m['engine'] in unique:continue
            unique[m['engine']]=m
        models=list(unique.values())
        if len(models)<2:raise ValueError('需要至少两个不同 OCR 引擎的独立历史快照')
        index=[];geoindex=collections.defaultdict(list)
        for m in models:
            d=collections.defaultdict(list)
            for r in m['rows']:
                if r['independent']:
                    d[tuple(r['geo'][:3])].append(r);geoindex[r['geo'][0]].append(r)
            index.append(d)
        names={Path(n).name:n for n in src.names};counts['source_pages']=len(names)
        if page_names is not None:
            wanted=set(page_names)
            if not wanted or not wanted.issubset(names):raise ValueError('正文页范围为空或与原图不一致')
            names={k:v for k,v in names.items() if k in wanted}
        counts['selected_pages']=len(names)
        # Choose a volume canvas using native column geometry; never scale pixels.
        # Preserve the existing 48px path for standard-size books.
        widths=[]
        for fn in names:
            widths.extend(r['geo'][2]-r['geo'][1] for r in geoindex[fn] if r['geo'][2]>r['geo'][1])
        median_width=float(np.median(widths)) if widths else 0.
        size=48 if median_width<=40 else next((k for k in (72,96,120,144,192) if k>=median_width*1.55+8),192)
        counts["oversize_profile_hold"]=int(median_width*1.55+8>192)
        counts['canvas_size']=size
        counts['median_source_column_width']=median_width
        for pi,(fn,n) in enumerate(names.items()):
            if max_pages is not None and pi>=max_pages:break
            counts['pages']+=1;raw=src.bytes(n);hashes[fn]=hashlib.sha256(raw).hexdigest();page=src.page(n)
            boxes=boxes_from_history(geoindex[fn],page.shape)
            if not boxes:
                holds.append(dict(file=fn,reason='page_without_independent_column_history'));counts['no_history_pages']+=1;continue
            for b in uncovered(page,boxes):holds.append(dict(file=fn,reason='uncovered_ink_candidate',box=b));counts['uncovered_candidates']+=1
            cols=[SimpleNamespace(left=l,right=r,top=t,bottom=b,width=r-l) for l,r,t,b in boxes]
            g,rr=straight_page(page,cols);counts['columns']+=len(cols)
            if not g:
                holds.append(dict(file=fn,reason='page_grid_hold',boxes=[list(b) for b in boxes]));counts['no_grid_pages']+=1;continue
            data=[(r['clean'],r['roi'][1]) for r in rr if 'clean' in r and r['status']!='review'];p=pitch_est(data,g['width'])
            ap=adaptive_pitch([(analysis_mask(q),t) for q,t in data],g['width']) if adaptive else None
            if p is None and ap is None:
                holds.append(dict(file=fn,reason='page_pitch_hold',boxes=[list(b) for b in boxes]));counts['no_pitch_pages']+=1;continue
            if ap is not None:counts['adaptive_pitch_pages']+=1
            for c,s in zip(cols,rr):
                loc=dict(file=fn,old_box=[c.left,c.top,c.right,c.bottom]);hist=[]
                for m,d in zip(models,index):
                    hits=d.get((fn,c.left,c.right),[])
                    if len(hits)==1 and tuple(hits[0]['geo'][3:])==(c.top,c.bottom):hist.append((m['engine'],hits[0]))
                texts=[norm(r['text']) for _,r in hist];loc.update(ocr={m:r['text'] for m,r in hist},column_ids=[r['id'] for _,r in hist])
                def hold(reason,**kw):
                    counts[reason]+=1;holds.append(dict(loc,reason=reason,**kw))
                if any(heading(t) for t in texts):hold('heading_excluded');continue
                if 'clean' not in s:hold('special_column');continue
                q=s['clean'];t=s['roi'][1];f=segment(q,p) if p is not None else None
                # Keep every legacy-certified column. Retry only rejected columns,
                # never use text count to fit or tune the geometry.
                def certified(z):
                    return bool(z and len(hist)>=2 and len(set(r['id'] for _,r in hist))==1 and all(len(x)==sum(v['ink']>0 for v in z['slots']) for x in texts) and not z['cross'] and s['status']!='review' and z['covered']==z['total'])
                legacy_ok=certified(f)
                if legacy_ok:counts['legacy_preserved_columns']+=1
                elif ap is not None:
                    retry=adaptive_segment(q,ap)
                    if certified(retry):
                        f=retry;counts['adaptive_recovered_columns']+=1
                if not f:hold('empty_column');continue
                gs=[x for x in f['slots'] if x['ink']>0];counts['nonempty']+=len(gs);counts['slots']+=len(f['slots']);counts['segmented_columns']+=1;counts['crossings']+=f['cross']
                loc.update(geometry_profile='legacy' if legacy_ok else 'adaptive' if certified(f) else 'hold',wall=s['bounds'],roi=s['roi'],slots=len(gs),cuts=[int(y+t) for y in f['new']],cross=f['cross'])
                if len(hist)<2 or len(set(r['id'] for _,r in hist))!=1:hold('independent_alignment_hold');continue
                if not all(len(x)==len(gs) for x in texts):hold('length_hold');continue
                if f['cross'] or s['status']=='review' or f['covered']!=f['total']:hold('geometry_hold');continue
                counts['aligned_columns']+=1
                for i,sl in enumerate(gs):
                    u,v=sl['y'];tile,box=wall_tile(q,s,u,v);a=canvas(tile,size);labels=sorted(set(x[i] for x in texts));rec=dict(geometry_profile=loc['geometry_profile'],file=fn,column_id=hist[0][1]['id'],pos=i,box=box,wall=s['bounds'],models=[m for m,_ in hist],ocr_labels={m:x[i] for (m,_),x in zip(hist,texts)},column_texts={m:r['text'] for m,r in hist},source_sha256=hashes[fn],tile_sha256=hashlib.sha256(tile.tobytes()).hexdigest(),clean=bool(not ((tile[0]<220).any() or (tile[-1]<220).any())))
                    if a is None:hold('size_hold',glyph=rec);continue
                    if len(labels)==1:R.append(dict(rec,label=labels[0]));A.append(a);counts['agreement']+=1
                    else:Q.append(dict(rec,labels=labels));QA.append(a);counts['disputed']+=1
            if (pi+1)%25==0:print(f'pages={pi+1}, agreement={len(R)}, disputed={len(Q)}',flush=True)
    dump(out/'column_holds.json',holds);dump(out/'source_hashes.json',hashes)
    extraction_seconds=time.monotonic()-start
    if not R:
        result=dict(counts,reference_used=False,automatic_changes=0,warning='No aligned agreement glyphs; inspect column_holds.json',extraction_seconds=extraction_seconds);dump(out/'summary.json',result);return result
    Y=np.array(A,np.uint8);del A
    from core.native_glyph_candidate_store import persist_candidates
    saved=persist_candidates(out,Y,R,QA,Q)
    labels=sorted({r['label'] for r in R});lm={v:i for i,v in enumerate(labels)};lab=np.array([lm[r['label']] for r in R],np.int32);pm={v:i for i,v in enumerate(sorted({r['file'] for r in R+Q}))};pages=np.array([pm[r['file']] for r in R],np.int32)
    by=collections.defaultdict(dict)
    for i,r in enumerate(R):
        if r['clean']:by[lab[i]].setdefault(pages[i],i)
    rows=Y.sum(2,dtype=np.int32);cols=Y.sum(1,dtype=np.int32);mass=rows.sum(1,dtype=np.int32)
    def table(cap):
        a=np.full((len(labels),cap),-1,np.int32);cnt=np.zeros(len(labels),np.int32)
        for k,d in by.items():
            ids=sorted(d.values(),key=lambda i:pages[i]);v=np.array(ids)[np.linspace(0,len(ids)-1,min(cap,len(ids))).round().astype(int)];a[k,:len(v)]=v;cnt[k]=len(v)
        return a,cnt
    tick=time.monotonic();a,c=table(12);ix=np.arange(len(R),dtype=np.int32);res=scan(Y,rows,cols,mass,pages,lab,a,c,ix,.26,.14);retry=np.flatnonzero(res[:,1]>.14).astype(np.int32);a,c=table(max(1,len(pm)));res[retry]=scan(Y,rows,cols,mass,pages,lab,a,c,retry,.26,.14)
    support=np.array([len(by[k])-(pages[i] in by[k]) for i,k in enumerate(lab)]);flags=[]
    for i,r in enumerate(R):
        v=res[i];n=int(support[i]);reason='no_template' if n==0 else 'one_page_template' if n==1 else 'high_residual' if v[0]>.14 else 'one_support' if v[1]>.14 else 'two_support'
        counts[reason]+=1
        if reason!='two_support':flags.append(dict(r,index=i,reason=reason,support=n,best_residual=float(v[0]) if v[2]>=0 and v[0]<=.26 else None,second_residual=float(v[1]) if v[3]>=0 and v[1]<=.26 else None,best_reference=R[int(v[2])] if v[2]>=0 and v[0]<=.26 else None))
    collision_seconds=time.monotonic()-tick;print('same-label',len(R),'seconds',round(collision_seconds,2),flush=True)
    reps=[]
    for k,d in by.items():
        ids=sorted(d.values(),key=lambda i:pages[i]);reps.extend(np.array(ids)[np.linspace(0,len(ids)-1,min(3,len(ids))).round().astype(int)].tolist())
    high=[r for r in flags if r['reason']=='high_residual'];alts=[];tick=time.monotonic()
    if high and reps:
        ids=np.array([r['index'] for r in high],np.int32);rr=altsearch(Y,rows,cols,mass,pages,lab,ids,np.array(reps,np.int32),.14)
        for r,v in zip(high,rr):
            if v[1]<0:continue
            i=r['index'];j=int(v[1]);yy,xx=np.nonzero(Y[i]);second=[]
            for k in by[lab[j]].values():
                if pages[k] in (pages[i],pages[j]):continue
                val,dy,dx=collide(Y[i],Y[k],rows[i],cols[i],rows[k],cols[k],mass[i],mass[k],yy,xx,.14)
                if val<=.14:second.append((float(val),int(k)))
            second.sort();alts.append(dict(r,alternative=R[j]['label'],alternative_residual=float(v[0]),alternative_reference=R[j],second_support=[dict(residual=val,reference=R[k]) for val,k in second[:2]]))
    # Original OCR disagreement remains review-only; compare each proposed label.
    for r,q in zip(Q,QA):
        qr=q.sum(1,dtype=np.int32);qc=q.sum(0,dtype=np.int32);m=int(qr.sum());yy,xx=np.nonzero(q);scores={}
        for label in r['labels']:
            refs=[];k=lm.get(label)
            if k is None:continue
            for j in by[k].values():
                if pages[j]==pm[r['file']]:continue
                val,dy,dx=collide(q,Y[j],qr,qc,rows[j],cols[j],m,mass[j],yy,xx,.26)
                if val<=.26:refs.append((float(val),j))
            refs.sort();scores[label]=[dict(residual=v,reference=R[j]) for v,j in refs[:2]]
        r['candidate_support']=scores
    other_seconds=time.monotonic()-tick
    dump(out/'agreement_review.json',flags);dump(out/'alternative_candidates.json',alts);dump(out/'disagreement_review.json',Q)
    # Source crops from actual project; all queues have exact coordinates, even if sheet is limited.
    selected=alts+sorted(high,key=lambda x:-(x['best_residual'] if x['best_residual'] is not None else 1.0))+Q
    seen=set();sel=[]
    for r in selected:
        k=(r['file'],tuple(r['box']))
        if k not in seen:seen.add(k);sel.append(r)
        if len(sel)>=evidence_limit:break
    if evidence_limit>0 and sel:
        with Source(project) as src:
            names={Path(n).name:n for n in src.names};cache={}
            for start_i in range(0,len(sel),12):
                batch=sel[start_i:start_i+12];sheet=Image.new('RGB',(860,164*len(batch)), 'white');d=ImageDraw.Draw(sheet)
                for j,r in enumerate(batch):
                    name=r['file'];page=cache.get(name)
                    if page is None:page=src.page(names[name]);cache={name:page}
                    x0,y0,x1,y1=r['box'];tile=page[max(0,y0-18):min(page.shape[0],y1+18),max(0,x0):x1];im=Image.fromarray(tile).resize((tile.shape[1]*2,tile.shape[0]*2),Image.Resampling.NEAREST).convert('RGB');yy=j*164;sheet.paste(im,(10,yy+20));d.text((130,yy+15),f"{name}  pos={r['pos']}  box={r['box']}",fill='black');d.text((130,yy+37),f"{r.get('reason','OCR disagreement')}  residual={r.get('best_residual')}",fill='black');d.line((0,yy+163,860,yy+163),fill='#dddddd')
                sheet.save(out/f'evidence_{start_i//12:03d}.png')
    result=dict(counts,labels=len(labels),engines=[m['engine'] for m in models],alternate_candidates=len(alts),evidence_images_positions=min(len(sel),evidence_limit),extraction_seconds=extraction_seconds,collision_seconds=collision_seconds,other_seconds=other_seconds,elapsed_seconds=time.monotonic()-start,reference_used=False,automatic_changes=0,bank_written=False,candidate_store=saved,threshold=.14,template_labels='provisional independent OCR agreement',residuals_above_26_percent='censored',scope=f'native {size}px canvas; unsupported geometry explicitly queued')
    dump(out/'summary.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project');p.add_argument('output');p.add_argument('--max-pages',type=int);p.add_argument('--evidence-limit',type=int,default=120);a=p.parse_args()
    if a.max_pages is not None and a.max_pages<1 or a.evidence_limit<0:p.error('invalid limit')
    print(json.dumps(run(a.project,a.output,a.max_pages,a.evidence_limit),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
