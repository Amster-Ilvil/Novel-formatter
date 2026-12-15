"""Advisory fixed-grid native glyph retrieval; legacy candidates remain intact.
All eligible source instances are indexed, using approximate nearest neighbours.
No automatic relabeling, scaling or centering of native pixels.
"""
from __future__ import annotations
import time
import numpy as np
from numba import njit,prange

@njit(cache=True,parallel=True)
def native_features(y):
    size=y.shape[1];cell=size//8
    d=np.zeros((len(y),72),np.float32);g=np.zeros((len(y),6),np.float32)
    for i in prange(len(y)):
        x0=size;y0=size;x1=-1;y1=-1;n=0;sx=0.;sy=0.
        for a in range(size):
            for b in range(size):
                v=int(y[i,a,b]);d[i,(a//cell)*8+b//cell]+=v/(255.*cell*cell)
                if v>=64:
                    x0=min(x0,b);x1=max(x1,b);y0=min(y0,a);y1=max(y1,a);n+=1;sx+=b;sy+=a
        if n:
            g[i,0]=x1-x0+1;g[i,1]=y1-y0+1;g[i,2]=sx/n;g[i,3]=sy/n;g[i,4]=n;g[i,5]=1
            d[i,64]=g[i,0]/size;d[i,65]=g[i,1]/size;d[i,66]=g[i,2]/size;d[i,67]=g[i,3]/size;d[i,68]=n/(size*size/4.);d[i,69]=x0/size;d[i,70]=y0/size;d[i,71]=1.
    return d,g

@njit(cache=True)
def native_residual(a,b,ga,gb,shift=1):
    if not ga[5] or not gb[5]:return 2.
    size=a.shape[0];cell=size//4
    den=0
    for i in range(size):
        for j in range(size):den+=int(a[i,j])+int(b[i,j])
    if den==0:return 2.
    best=2.
    for dy in range(-shift,shift+1):
        for dx in range(-shift,shift+1):
            overlap=0;local=np.zeros(16,np.float32)
            for i in range(size):
                for j in range(size):
                    x=int(a[i,j]);u=i-dy;v=j-dx;z=int(b[u,v]) if 0<=u<size and 0<=v<size else 0
                    if x or z:
                        overlap+=min(x,z);local[(i//cell)*4+j//cell]+=abs(x-z)
            geometry=(abs(ga[0]-gb[0])+abs(ga[1]-gb[1]))/(2.*size)
            value=(den-2*overlap)/den+.18*local.max()/den+.18*geometry+.005*(abs(dx)+abs(dy))
            if value<best:best=value
    return best

@njit(cache=True,parallel=True)
def compare(y,g,queries,cand,shift):
    vals=np.full(cand.shape,2.,np.float32)
    for i in prange(len(queries)):
        for j in range(cand.shape[1]):
            r=cand[i,j]
            if r>=0:vals[i,j]=native_residual(y[queries[i]],y[r],g[queries[i]],g[r],shift)
    return vals


def merge_advisory(legacy,native):
    out=[dict(r,detector='legacy') for r in legacy];idx={r['index']:r for r in out}
    for n in native:
        if n['index'] in idx:idx[n['index']]['native_evidence']=n;idx[n['index']]['detector']='both'
        else:out.append(dict(n,detector='fixed_native'))
    return out


def search(y,records,labels,current,lab,cur,pages,eligible,approved,queries,*,threshold=.20,margin=.025,neighbors=48,shift=1):
    import cv2
    t=time.monotonic();d,g=native_features(y);ids=np.flatnonzero(eligible & (g[:,5]>0)).astype(np.int32)
    if len(ids)<2:return [],{'status':'insufficient_templates','queries':len(queries)}
    cv2.setRNGSeed(0);bank=np.ascontiguousarray(d[ids]);idx=cv2.flann_Index(bank,dict(algorithm=1,trees=4))
    k=min(neighbors,len(ids));out=[];nscore=0;own_missing=0;cross=0;own_supported=0;own_tested=0
    for s in range(0,len(queries),512):
        q=queries[s:s+512];nn,dist=idx.knnSearch(np.ascontiguousarray(d[q]),k,params=dict(checks=64));near=ids[nn]
        rows=[];cands=[]
        for j,i in enumerate(q):
            own=[];other=[];seen=set();own_distance=None
            for r,dd in zip(near[j],dist[j]):
                r=int(r);p=(int(lab[r]),int(pages[r]))
                if pages[r]==pages[i] or p in seen:continue
                seen.add(p)
                if lab[r]==cur[i]:
                    if len(own)<3:own.append(r)
                    if own_distance is None:own_distance=float(dd)
                elif len(other)<6:other.append((r,float(dd)))
            if not own:own_missing+=1;continue
            # Never treat a missing own neighbour as an error. Conservative
            # cross-label shortlist; legacy route remains available.
            if not other or other[0][1]>max(.16,2.5*own_distance+.02):continue
            rows.append(int(i));cand=np.full(9,-1,np.int32);cand[:len(own)]=own;alt=[r for r,_ in other];cand[3:3+len(alt)]=alt;cands.append(cand)
        if rows:
            qq=np.asarray(rows,np.int32);cc=np.asarray(cands,np.int32);v=compare(y,g,qq,cc,shift);nscore+=int((cc>=0).sum());cross+=len(rows)
            for j,i in enumerate(qq):
                own=float(v[j,:3].min());own_tested+=1;own_supported+=own<=threshold
                ranked=sorted((float(vv),int(r)) for vv,r in zip(v[j,3:],cc[j,3:]) if r>=0 and vv<=threshold)
                if not ranked:continue
                best,r=ranked[0];delta=own-best;others=[(vv,rr) for vv,rr in ranked if lab[rr]==lab[r] and pages[rr]!=pages[r]]
                if delta<margin or not (others or r in approved):continue
                out.append({'index':int(i),'record':records[i],'before':current[i],'after':labels[r],'same_residual':own,'alternative_residual':best,'margin':delta,'reference':records[r],'reference_approved':r in approved,'second_reference':records[others[0][1]] if others else None,'second_residual':others[0][0] if others else None,'native_geometry':g[i,:5].tolist(),'reference_geometry':g[r,:5].tolist()})
        if s%16384==0:print('fixed-native',s,'/',len(queries),'candidates',len(out),flush=True)
    out.sort(key=lambda r:(-r['margin'],r['alternative_residual']))
    return out,{'status':'ok','queries':len(queries),'all_indexed_instances':len(ids),'native_comparisons':nscore,'cross_label_shortlisted':cross,'own_support_within_threshold':int(own_supported),'own_support_tested':own_tested,'own_neighbour_missing':own_missing,'review_candidates':len(out),'shift_px':shift,'threshold':threshold,'margin':margin,'seconds':time.monotonic()-t,'approximate_neighbour_search':True,'automatic_changes':0}
