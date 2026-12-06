"""OCR/reference-free native page geometry and ink conservation ledger.

A *candidate* is not a recognized character. Every foreground component is
assigned to exactly one review/covered state. Never discards pixels because a
column or a crop failed. All coordinates are original image half-open boxes.
"""
from __future__ import annotations
import hashlib
import numpy as np
import cv2

SCHEMA = 'native-page-inventory-v3'

def rect(box, shape):
    if len(box)!=4 or any(int(v)!=v for v in box): raise ValueError('integer native rectangle required')
    l,t,r,b=map(int,box); h,w=shape
    if not (0<=l<r<=w and 0<=t<b<=h): raise ValueError(f'out-of-bounds rectangle: {box}')
    return l,t,r,b

def digest(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def foreground(gray):
    """Two complementary masks: all dark cores plus locally contrasted strokes.
    No erosion/opening or size filtering. Weak/dark paper is intentionally held.
    Light glyphs on dark blocks are not ordinary body cells: keep those blocks
    as special review regions, preserving the original crop.
    """
    if gray.ndim!=2 or gray.dtype!=np.uint8: raise ValueError('native uint8 grayscale required')
    h,w=gray.shape; k=max(9,min(81,int(min(h,w)*.025)|1))
    # Closing estimates local light paper; differences detect faded strokes.
    bg=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(k,k)))
    delta=bg.astype(np.int16)-gray.astype(np.int16)
    return ((gray<=128)|((delta>=28)&(gray<=235))).astype(np.uint8)

def _overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def _contains(a,b):return a[0]<=b[0] and a[1]<=b[1] and a[2]>=b[2] and a[3]>=b[3]

def _runs(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]));return [(int(a),int(b)) for a,b in zip(edges[::2],edges[1::2])]

def learn_grid(mask, box, prior=None):
    l,t,r,b=box; q=mask[t:b,l:r]; w=r-l; h=b-t
    if h<4 or w<3:return None
    # Pitch range is local to the column and optionally supported by same-font
    # neighboring cells. Never infer from OCR character count.
    if prior and prior>3: low,high=.87*prior,1.13*prior
    else: low,high=max(5,w*.72),w*1.65
    if h<low*2.5:return None
    cut=np.r_[0,(q[:-1]&q[1:]).sum(1),0].astype(float)
    mass=q.sum(1); cum=np.r_[0,mass.cumsum()]; active=np.flatnonzero(mass)
    if len(active)<3:return None
    start,end=int(active[0]),int(active[-1])+1
    ps=np.linspace(low,high,min(35,max(5,int((high-low)*1.5)+1)))
    pp,off=np.meshgrid(ps,np.arange(max(1,int(high)+1)),indexing='ij');pp=pp.ravel();off=off.ravel();ok=off<pp;pp=pp[ok];off=off[ok]
    ns=int(np.ceil((end-start+high)/max(1,low)))+3
    e=np.clip(np.rint((start-off)[:,None]+pp[:,None]*np.arange(ns)).astype(int),0,h)
    reached=e>=end;last=reached.argmax(1);k=np.arange(ns);inner=(k[None,:]>0)&(k[None,:]<last[:,None]);inside=k[None,:-1]<last[:,None]
    den=np.maximum(1,last-1);counts=np.diff(cum[e],axis=1);sizes=np.diff(e)
    score=((3*cut[e]+.35*mass[np.minimum(e,h-1)])*inner).sum(1)/den/max(1,w)
    score+=.55*((counts==0)&(sizes>=pp[:,None]*.55)&inside).sum(1)/np.maximum(1,last)
    score+=.10*((pp-(prior or w*1.12))/max(1,w))**2
    score[(~reached.any(1))|(last<2)|(e[:,0]>start)]=np.inf
    j=int(np.argmin(score))
    if not np.isfinite(score[j]):return None
    cost,p,e=float(score[j]),float(pp[j]),np.unique(e[j,:last[j]+1])
    # Only local seam adjustment; cannot skip a stroke to improve score.
    e=e.copy(); radius=max(1,int(p*.13))
    for i in range(1,len(e)-1):
        a=max(e[i-1]+max(2,int(p*.62)),e[i]-radius);z=min(e[i+1]-max(2,int(p*.62)),e[i]+radius,h-1)
        if a<=z:e[i]=min(range(a,z+1),key=lambda v: (4*cut[v]+.35*min(mass[v-1],mass[v])+.35*abs(v-e[i]),abs(v-e[i])))
    return {'pitch':p,'cost':cost,'edges':(e+t).tolist()}

def page_pitch_profiles(mask, columns):
    """Cluster column widths locally; estimate vertical periodicity by projection.
    Separate narrow/special/large columns rather than impose book-wide pitch."""
    groups=[]; widths=[b[2]-b[0] for b in columns]
    for i in sorted(range(len(columns)),key=lambda i:widths[i]):
        w=widths[i]
        if groups and w<=1.30*float(np.median([widths[j] for j in groups[-1]])):
            groups[-1].append(i)
        else:groups.append([i])
    result={}
    for group in groups:
        width=float(np.median([widths[i] for i in group])); projections=[]
        for i in group:
            l,t,r,b=columns[i];m=mask[t:b,l:r].sum(1).astype(float);a=np.flatnonzero(m)
            if len(a)<max(10,width) or a[-1]-a[0]<width*5:continue
            m=m[a[0]:a[-1]+1];m-=m.mean();projections.append(m)
        if not projections:continue
        # Fourier energy on a native scale range. Restrict to well-supported
        # peaks and prefer the fundamental near the observed body width.
        ps=np.linspace(max(4,width*.70),width*1.55,181)
        scores=[]
        for m in projections:
            f=np.exp(-2j*np.pi*np.arange(len(m))[:,None]/ps)
            scores.append(abs(m@f)**2/(len(m)*max(1,np.dot(m,m))))
        v=np.median(scores,axis=0);k=int(np.argmax(v))
        if k in (0,len(ps)-1) or v[k]<.012:continue
        p=float(ps[k]);
        for i in group:result[i]=p
    return result

def _short_cells(mask,box,pitch):
    l,t,r,b=box; q=mask[t:b,l:r]; ys=np.flatnonzero(q.any(1))
    if not len(ys):return []
    if pitch and ys[-1]-ys[0]+1<=pitch*1.12:return [(l,t,r,b)]
    return []

def _uncovered_proposals(mask, cols, roi, stats, missing_ids):
    """Retain single-character columns as candidates, even with 0/1 base cols.
    Uncertain ruby, illustration and margin fragments remain review items.
    """
    if not cols:return [] # no trustworthy scale: components still in ledger
    widths=np.array([b[2]-b[0] for b in cols]);w=float(np.median(widths));l,t,r,b=roi
    if w<4:return []
    centers=np.array([(v[0]+v[2])/2 for v in cols]); diff=np.diff(np.sort(centers)); valid=diff[(diff>w*1.15)&(diff<w*3)];pitch=float(np.median(valid)) if len(valid) else w*1.7
    ids=[i for i in missing_ids if stats[i,4]>=max(2,w*w*.003) and stats[i,2]<=w*1.55 and stats[i,3]<=w*3.5]
    if not ids:return []
    a=stats[ids];c=a[:,0]+a[:,2]/2; order=np.argsort(c); groups=[]
    for j in order:
        i=ids[int(j)]; x=float(c[j])
        if groups and x-groups[-1][0]<=w*.42:
            groups[-1][1].append(i);groups[-1][0]=float(np.median([stats[k,0]+stats[k,2]/2 for k in groups[-1][1]]))
        else:groups.append([x,[i]])
    out=[]
    for cx,ii in groups:
        v=stats[ii]; xl=max(l,int(v[:,0].min()));xr=min(r,int((v[:,0]+v[:,2]).max()));yt=max(t,int(v[:,1].min()));yb=min(b,int((v[:,1]+v[:,3]).max()))
        if xr<=xl or yb<=yt:continue
        near=float(np.min(abs(centers-cx)))
        # Near-existing fragments may be ruby or overhang, not a new column.
        aligned=near>max(w*.50,pitch*.35)
        enough=(xr-xl)>=w*.20 and (yb-yt)>=w*.18 and int(v[:,4].sum())>=max(3,w*w*.012)
        if aligned and enough:out.append({'box':[xl,yt,xr,yb],'component_ids':ii,'status':'column_candidate_review','single_component':len(ii)==1})
    return out

def audit_page(gray, columns=(), *, cells=(), body_rect=None, approved_zones=(), recover=True):
    """Audit full source, including outside body_rect. Approved exclusions are
    explicit (never inferred from crop or page type). Existing boxes immutable.
    Cells may be supplied by a previous native extractor (no labels consumed).
    Output is an evidence ledger; no auto-edit to OCR or trusted bank.
    """
    if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('gray image required')
    h,w=gray.shape;roi=rect(body_rect or (0,0,w,h),gray.shape)
    cols=[rect(b,gray.shape) for b in columns]; seeds=[rect(b,gray.shape) for b in cells]
    if len(set(seeds))!=len(seeds):raise ValueError('duplicate seed cell')
    zones=[]
    for z in approved_zones:
        if z.get('approved') is not True or z.get('kind') not in {'illustration','cover','blank','header','footer','decoration','non_text'}:raise ValueError('explicit approved non-body zone required')
        zones.append((rect(z['box'],gray.shape),z['kind']))
    mask=foreground(gray);n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
    # Partition based on whole connected components; not box counts.
    col_map=np.zeros((h,w),np.int32);cell_map=np.zeros((h,w),np.int32);zone_map=np.zeros((h,w),np.int32)
    def paint(a,box,v):
        l,t,r,b=box;s=a[t:b,l:r];s[:]=np.where(s==0,v,-1)
    for i,box in enumerate(cols,1):paint(col_map,box,i)
    overlap_seed_ids=set()
    for i,box in enumerate(seeds,1):
        l,t,r,b=box;v=cell_map[t:b,l:r][mask[t:b,l:r]!=0];hit=set(int(x) for x in np.unique(v) if x>0)
        if hit:overlap_seed_ids.update(hit);overlap_seed_ids.add(i)
        paint(cell_map,box,i)
    for i,(box,_) in enumerate(zones,1):paint(zone_map,box,i)
    added=[];grids=[]
    page_profiles=page_pitch_profiles(mask,cols) if recover else {}
    # Local pitch from known geometry only. Multiple local sizes allowed.
    for i,box in enumerate(cols,1):
        l,t,r,b=box; local=[s for s in seeds if _contains(box,s)]
        prior=float(np.median([s[3]-s[1] for s in local])) if len(local)>=3 else page_profiles.get(i-1)
        grid=learn_grid(mask,box,prior) if recover else None
        grids.append({'column':i,'profile':grid,'seed_count':len(local)})
        if not recover:continue
        intervals=[(l,u,r,v) for u,v in zip(grid['edges'],grid['edges'][1:])] if grid else _short_cells(mask,box,prior or (r-l)*1.15)
        for a in intervals:
            x,y,z,q=a; tile=mask[y:q,x:z]; raw=gray[y:q,x:z]
            if not tile.any() or tile.mean()>.58:continue
            # No new overlap with existing cell; seeds are immutable.
            if np.any(cell_map[y:q,x:z][tile.astype(bool)]!=0):continue
            # The whole connected component must fit (cross-boundary strokes
            # are held in the final ledger, not made into partial glyphs).
            ids=np.unique(lab[y:q,x:z]); ids=ids[ids>0]; clean=True
            for k in ids:
                X,Y,W,H,_=map(int,stats[k]);bb=(X,Y,X+W,Y+H)
                if not _contains(a,bb):clean=False;break
            if not clean:continue
            # Large solid regions stay special, small punctuation stays.
            rec={'box':list(a),'column':i,'status':'unlabelled_candidate','pixel_sha256':digest(raw),'ink':int(tile.sum())}
            added.append(rec);paint(cell_map,a,len(seeds)+len(added))
    recovered=[]
    if recover and cols:
        from adapters.native_inventory_refine import recover_whole_slots
        recovered=recover_whole_slots(gray,mask,lab,stats,cols,grids,cell_map,zone_map,roi)
        for rec in recovered:
            x,y,z,b=rec['box']; rec.update(status='unlabelled_candidate',pixel_sha256=digest(gray[y:b,x:z]))
            added.append(rec);paint(cell_map,rec['box'],len(seeds)+len(added))
    local_recovered=[]
    if recover and cols:
        from adapters.native_inventory_tracks import recover_local_body
        local_recovered=recover_local_body(gray,mask,lab,stats,cols,grids,cell_map,zone_map,roi)
        for rec in local_recovered:
            x,y,z,b=rec['box'];rec.update(status='unlabelled_candidate',pixel_sha256=digest(gray[y:b,x:z]))
            added.append(rec);paint(cell_map,rec['box'],len(seeds)+len(added))
    # Vectorized component ownership: count ink pixels under each map and
    # detect multi-owner boundaries via min/max ID (including 0 / overlaps).
    foreground_ids=lab[mask!=0]; size=stats[:,4].astype(np.int64)
    def owner(a):
        v=a[mask!=0]; mn=np.full(n,2**31-1,np.int32);mx=np.full(n,-2**31,np.int32)
        np.minimum.at(mn,foreground_ids,v);np.maximum.at(mx,foreground_ids,v)
        return mn,mx
    cmn,cmx=owner(cell_map); lmn,lmx=owner(col_map); zmn,zmx=owner(zone_map)
    # Mark entire cells touched by a split stroke, overlap, or exclusion.
    # Otherwise a partial glyph could be counted as valid via its other strokes.
    blocked=set(overlap_seed_ids)
    for k in range(1,n):
        ci,cz=int(cmn[k]),int(cmx[k]);zi,zz=int(zmn[k]),int(zmx[k])
        if ci!=cz or ci<0 or (cz>0 and (zi!=0 or zz!=0)):
            x,y,ww,hh,_=map(int,stats[k]);q=lab[y:y+hh,x:x+ww]==k
            blocked.update(int(v) for v in np.unique(cell_map[y:y+hh,x:x+ww][q]) if v>0)
    ledger=[];counts={};pixels={};missing=[]
    for k in range(1,n):
        x,y,ww,hh,a=map(int,stats[k]); box=(x,y,x+ww,y+hh)
        ci=int(cmn[k]);co=int(lmn[k]);zi=int(zmn[k]); state=''
        if zi>0 and zi==int(zmx[k]) and ci==0 and int(cmx[k])==0:
            state='approved_non_body'; owner_id=zi
        elif ci>0 and ci==int(cmx[k]) and zi==0 and int(zmx[k])==0 and ci not in blocked and _contains(roi,box):
            state='cell_candidate'; owner_id=ci
        elif ci!=0 or int(cmx[k])!=0:
            state='cell_boundary_review';owner_id=None
        elif zi!=0 or int(zmx[k])!=0:
            state='zone_boundary_review';owner_id=None
        elif not _contains(roi,box):state='outside_body_review';owner_id=None
        elif co>0 and co==int(lmx[k]):state='unsegmented_column_review';owner_id=co
        elif co!=0 or int(lmx[k])!=0:state='column_boundary_review';owner_id=None
        else:state='uncovered_body_review';owner_id=None;missing.append(k)
        counts[state]=counts.get(state,0)+1;pixels[state]=pixels.get(state,0)+a
        ledger.append({'id':k,'box':list(box),'ink':a,'state':state,'owner':owner_id})
    assert sum(pixels.values())==int(mask.sum()) and sum(counts.values())==n-1
    proposals=_uncovered_proposals(mask,cols,roi,stats,missing)
    # Preserve prior independent projection stream, without changing columns.
    if len(cols)>=2:
        from adapters.native_column_coverage_review import detect_uncovered_columns
        for r in detect_uncovered_columns(gray,cols,roi):
            proposals.append(dict(r,status='column_candidate_review',detector='legacy_projection_review',component_ids=[]))
    # An explicitly reviewed non-body region must not reappear as a new
    # column merely because the older projection detector sees its ink.
    # Keep any proposal with unresolved ink; never erase residual ledger rows.
    unresolved=np.zeros(n,dtype=bool)
    for rr in ledger:
        if rr['state'] not in {'cell_candidate','approved_non_body'}:unresolved[rr['id']]=True
    proposals=[q for q in proposals if np.any(unresolved[lab[q['box'][1]:q['box'][3],q['box'][0]:q['box'][2]]])]
    # Supplement cells stay outside the ordinary query bank until reviewed.
    if recover and cols:
        typical_width=float(np.median([b[2]-b[0] for b in cols]));typical_pitch=float(np.median(list(page_profiles.values()))) if page_profiles else typical_width*1.1
        for q in proposals:
            l,t,r,b=q['box'];q['proposed_cells']=[]
            if not .45*typical_width<=r-l<=1.6*typical_width:continue
            p=learn_grid(mask,(l,t,r,b),typical_pitch)
            spans=[(l,u,r,v) for u,v in zip(p['edges'],p['edges'][1:])] if p else _short_cells(mask,(l,t,r,b),typical_pitch)
            for a in spans:
                x,y,z,v=a;tile=mask[y:v,x:z];ids=np.unique(lab[y:v,x:z]);ids=ids[ids>0]
                if not len(ids) or tile.mean()>.58:continue
                if any(int(cmx[k])!=0 or int(lmx[k])!=0 or int(zmx[k])!=0 or not _contains(a,(int(stats[k,0]),int(stats[k,1]),int(stats[k,0]+stats[k,2]),int(stats[k,1]+stats[k,3]))) for k in ids):continue
                q['proposed_cells'].append({'box':list(a),'pixel_sha256':digest(gray[y:v,x:z]),'status':'supplement_review_only'})
    from adapters.native_inventory_refine import group_proposals
    proposal_groups=group_proposals(proposals,lab,unresolved)
    from adapters.native_inventory_tracks import track_and_contact_reviews
    ruby,contacts=track_and_contact_reviews(mask,lab,stats,cols,grids,ledger,roi) if recover else ([],[])
    return {'schema':SCHEMA,'local_recovered_slots':len(local_recovered),'ruby_track_reviews':ruby,'contact_split_reviews':contacts,'recovered_slots':len(recovered)+len(local_recovered),'proposal_groups':proposal_groups,'shape':[h,w],'body_rect':list(roi),'mask_sha256':digest(mask),'ink':int(mask.sum()),'components':n-1,'counts':counts,'pixels':pixels,'columns':[list(b) for b in cols],'seed_cells':[list(b) for b in seeds],'new_cells':added,'blocked_cell_ids':sorted(blocked),'grids':grids,'approved_zones':[{'box':list(b),'kind':k,'approved':True} for b,k in zones],'column_proposals':proposals,'ledger':ledger,'needs_review':any(k not in {'cell_candidate','approved_non_body'} for k in counts),'recognition_complete':False}
