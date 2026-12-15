"""Review-only cross-label native-glyph retrieval, with source-attested feedback.
The coarse descriptor only proposes neighbours. Final residual uses original
native pixels. No label is automatically written back to text or series bank.
"""
from __future__ import annotations
import collections, hashlib, json, time
from pathlib import Path
import numpy as np
from core.native_glyph_candidate_store import load_candidates
from core.native_glyph_workspace import dump, Source
from core.native_glyph_selfcheck import collide
from numba import njit, prange


def key(r):
    return (r['file'], r['column_id'], int(r['pos']))


def feedback(records, approvals):
    """Exact source and cell identity; reject conflicts, stale or unapproved input."""
    idx={key(r):i for i,r in enumerate(records)}
    if len(idx)!=len(records): raise ValueError('duplicate glyph identity')
    trusted={}
    for a in approvals:
        if a.get('approved') is not True: continue
        i=idx.get(key(a))
        if i is None: raise ValueError('approved glyph no longer exists')
        r=records[i]; label=a.get('label','')
        if len(label)!=1 or label.isspace() or not a.get('reason'): raise ValueError('explicit single-glyph approval required')
        for f in ('source_sha256','tile_sha256','box'):
            if a.get(f)!=r.get(f): raise ValueError('stale glyph evidence: '+f)
        if i in trusted and trusted[i]!=label: raise ValueError('conflicting approvals')
        trusted[i]=label
    return trusted


def descriptor(y):
    # Ink centroid centering for shortlist only; no interpolation in final score.
    import cv2
    size=y.shape[1];cell=size//12
    d=np.empty((len(y),144),np.float32)
    for i,a in enumerate(y):
        mm=cv2.moments(a)
        if mm['m00']:
            dx=round((size-1)/2-mm['m10']/mm['m00']);dy=round((size-1)/2-mm['m01']/mm['m00'])
            a=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(size,size),flags=cv2.INTER_NEAREST)
        d[i]=a.reshape(12,cell,12,cell).mean(axis=(1,3)).ravel()/255
    return d


def representatives(d,labels,pages,eligible,trusted,cap=5):
    by=collections.defaultdict(list)
    for i in np.flatnonzero(eligible):by[labels[i]].append(int(i))
    reps=[]
    for label,ids in by.items():
        a=np.array(ids);x=d[a];center=x.mean(axis=0);dist=((x-center)**2).sum(axis=1)
        # Prefer explicit approvals, then central, diverse independent page variants.
        chosen=[];seen=set()
        for i in sorted((j for j in ids if j in trusted),key=lambda j:float(((d[j]-center)**2).sum())):
            if pages[i] not in seen:chosen.append(i);seen.add(pages[i])
            if len(chosen)>=cap:break
        if not chosen:
            i=int(a[dist.argmin()]);chosen=[i];seen={pages[i]}
        # Avoid choosing outlier noise: diversify among central 85% of provisional forms.
        valid=dist<=np.quantile(dist,.85) if len(a)>5 else np.ones(len(a),bool)
        while len(chosen)<cap:
            nearest=np.min(np.stack([((x-d[j])**2).sum(1) for j in chosen]),axis=0)
            mask=valid & ~np.isin(pages[a],list(seen))
            if not mask.any():break
            j=int(a[np.argmax(np.where(mask,nearest,-1))]);chosen.append(j);seen.add(pages[j])
        reps.extend(chosen)
    return np.asarray(reps,np.int32)


@njit(cache=True,parallel=True)
def score(y,rows,cols,mass,queries,candidates,limit):
    scores=np.full(candidates.shape,1.,np.float32)
    for k in prange(len(queries)):
        i=queries[k]; yy,xx=np.nonzero(y[i])
        for j in range(candidates.shape[1]):
            r=candidates[k,j]
            if r<0:continue
            v,_,_=collide(y[i],y[r],rows[i],cols[i],rows[r],cols[r],mass[i],mass[r],yy,xx,limit)
            scores[k,j]=v
    return scores


def run(candidate_dir, project, labels_by_key, approvals, output, *, cap=5, shortlist=20, margin=.035, threshold=.15, geometry_only=False, fixed_native=True):
    t=time.monotonic();m,r,a,q=load_candidates(candidate_dir);records=r['templates']+r['queries'];y=np.concatenate([a,q]);del a,q
    approved=feedback(records,approvals)
    # Revalidate original image identities, not only the cached array manifest.
    with Source(project) as src:
        names={Path(n).name:n for n in src.names};hashes={}
        for rr in records:
            fn=rr['file']
            if fn not in hashes:hashes[fn]=hashlib.sha256(src.bytes(names[fn])).hexdigest()
            if hashes[fn]!=rr['source_sha256']:raise ValueError('stale source '+fn)
    current=[labels_by_key.get(key(rr)) for rr in records]
    labels=[approved.get(i,rr.get('label','')) for i,rr in enumerate(records)]
    # Unreviewed changes never become templates; explicitly corrected instances override OCR.
    eligible=np.array([bool(rr.get('clean')) and len(labels[i])==1 and (current[i]==labels[i] or i in approved and current[i]==labels[i]) for i,rr in enumerate(records)])
    # Explicitly approved but nonclean geometry stays outside the bank.
    pm={v:i for i,v in enumerate(sorted(hashes))};pages=np.array([pm[r['file']] for r in records],np.int32)
    lm={v:i for i,v in enumerate(sorted(set(labels+[x for x in current if x])))};lab=np.array([lm[x] for x in labels],np.int32);cur=np.array([lm[x] if x else -1 for x in current],np.int32)
    d=descriptor(y);reps=representatives(d,lab,pages,eligible,approved,cap);print('templates',int(eligible.sum()),'reps',len(reps),'approved',len(approved),flush=True)
    if not len(reps):raise ValueError('no eligible templates')
    by=collections.defaultdict(list)
    for j in reps:by[lab[j]].append(int(j))
    rows=y.sum(2,dtype=np.int32);cols=y.sum(1,dtype=np.int32);mass=rows.sum(1,dtype=np.int32)
    # Scan EVERY mapped glyph; different-page neighbours only, never self-match.
    queries=np.flatnonzero((cur>=0)&(mass>0)&np.array([not geometry_only or bool(r.get("review_only")) for r in records])).astype(np.int32);rd=d[reps];rnorm=(rd*rd).sum(1);flags=[];nscore=0;no_same=0
    for s in range(0,len(queries),512):
        ix=queries[s:s+512];x=d[ix];dist=(x*x).sum(1)[:,None]+rnorm[None,:]-2*x@rd.T
        dist[(pages[ix,None]==pages[reps][None,:])|(cur[ix,None]==lab[reps][None,:])]=np.inf
        k=min(shortlist,len(reps));nn=np.argpartition(dist,k-1,axis=1)[:,:k];alt=reps[nn];alt[~np.isfinite(np.take_along_axis(dist,nn,axis=1))]=-1
        cand=np.full((len(ix),k+cap),-1,np.int32);cand[:,:k]=alt
        for j,i in enumerate(ix):
            own=[v for v in by.get(cur[i],[]) if pages[v]!=pages[i]];cand[j,k:k+len(own)]=own
        vals=score(y,rows,cols,mass,ix,cand,.27);nscore+=int((cand>=0).sum())
        for j,i in enumerate(ix):
            own=float(vals[j,k:].min());
            if not (cand[j,k:]>=0).any():no_same+=1
            ranked=sorted((float(v),int(z)) for v,z in zip(vals[j,:k],cand[j,:k]) if z>=0 and v<=threshold)
            if not ranked:continue
            best,ref=ranked[0];delta=own-best
            if delta<margin:continue
            other=[(v,z) for v,z in ranked if lab[z]==lab[ref] and pages[z]!=pages[ref]]
            if not other and ref not in approved:continue
            # Return explicit source evidence, never auto-apply. Competing labels retained.
            flags.append({'index':int(i),'record':records[i],'before':current[i],'after':labels[ref],'same_residual':own,'alternative_residual':best,'margin':delta,'reference':records[ref],'reference_approved':ref in approved,'second_reference':records[other[0][1]] if other else None,'second_residual':other[0][0] if other else None})
        if s%8192==0:print('scan',s,'/',len(queries),'flags',len(flags),flush=True)
    flags.sort(key=lambda a:(-a['margin'],a['alternative_residual']))
    legacy_flags=flags;fixed_report={};native_raw=[];native_deferred=[]
    if fixed_native:
        from core.native_glyph_fixed import search,merge_advisory
        try:
            native,fixed_report=search(y,records,labels,current,lab,cur,pages,eligible,approved,queries)
            from core.native_glyph_marks import annotate,partition_native
            native_raw=[annotate(y[x['index']],x) for x in native]
            native,native_deferred=partition_native(native_raw)
            flags=merge_advisory(legacy_flags,native)
            # Preserve all legacy candidates and label their local-evidence risk.
            deferred_by_index={x['index']:x for x in native_deferred}
            for x in flags:
                if x['detector']=='legacy':annotate(y[x['index']],x)
                if x['index'] in deferred_by_index:x['native_deferred_evidence']=deferred_by_index[x['index']]
            fixed_report['local_deferred']=len(native_deferred)
            fixed_report['primary_candidates']=len(native)
        except Exception as exc:
            # The auxiliary index must never block the established audit.
            fixed_report={'status':'failed_legacy_preserved','error':str(exc)}
            flags=merge_advisory(legacy_flags,[])
    output=Path(output);output.mkdir(parents=True,exist_ok=True);dump(output/'second_pass_queue.json',flags)
    dump(output/'legacy_queue.json',legacy_flags)
    dump(output/'native_raw_queue.json',native_raw)
    dump(output/'native_deferred_queue.json',native_deferred)
    dump(output/'trusted_templates.json',[dict(records[i],label=v,approved=True) for i,v in approved.items()]);report={'schema':'native-glyph-second-pass-v1','candidate_instances':len(records),'mapped_queries':len(queries),'unmapped':int((cur<0).sum()),'geometry_only':geometry_only,'eligible_provisional_and_approved':int(eligible.sum()),'approved_instances':len(approved),'approved_clean':sum(bool(eligible[i]) for i in approved),'representatives':len(reps),'native_comparisons':nscore,'without_own_template':no_same,'review_candidates':len(flags),'automatic_changes':0,'reference_used':False,'seconds':time.monotonic()-t,'shortlist':shortlist,'threshold':threshold,'margin':margin,'legacy_review_candidates':len(legacy_flags),'legacy_candidates_retained':len({f['index'] for f in legacy_flags}&{a['index'] for a in flags}),'fixed_native':fixed_report};dump(output/'second_pass_summary.json',report);return flags,report
