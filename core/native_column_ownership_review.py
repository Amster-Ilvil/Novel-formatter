"""Independent pixel evidence for ambiguous column ownership and long-strip OCR.
Original pixels remain untouched. Geometry/thresholds are evidence, not labels.
"""
import numpy as np
from PIL import Image


def _runs(mask):
    e=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [(int(a),int(b)) for a,b in zip(e[::2],e[1::2])]


def inspect_ownership(image, crop_box, ndl_box, guards):
    """Audit old Ruby evidence against actual connected ink and detector core.
    Do not equate small disconnected components with Ruby (e.g. kana dots).
    """
    import cv2
    a=np.asarray(image.convert('L')); h,w=a.shape
    l,t,_,_=crop_box
    ink=(a<220).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    x0,y0,x1,y1=ndl_box
    core=np.zeros_like(ink,dtype=bool)
    core[max(0,y0-t):min(h,y1-t),max(0,x0-l):min(w,x1-l)]=True
    rows=[]
    for g in guards:
        x,y,r,b=map(int,g); x=max(0,x-l);y=max(0,y-t);r=min(w,r-l);b=min(h,b-t)
        if x>=r or y>=b: continue
        ids=np.unique(labels[y:b,x:r]);ids=ids[ids!=0]
        core_ids=[int(i) for i in ids if np.any((labels==i)&core)]
        rows.append(dict(box=list(g),component_count=len(ids),core_connected_count=len(core_ids),
                         ink_pixels=int(ink[y:b,x:r].sum()),status='core_conflict' if core_ids else 'unresolved_outside_core',erase_allowed=False))
    return dict(guards=rows,core_conflicts=sum(r['status']=='core_conflict' for r in rows),
                components=n-1,review_only=True,auto_propagate=False)


def split_long_column(image, *, max_aspect=18, min_aspect=5):
    """Partition a long strip at persistent low-ink bands; no resampling or row loss.
    Return no split when safe seams cannot be found. Full-strip OCR retained.
    Thresholds are conservative experimental policy, not official model limits.
    """
    a=np.asarray(image.convert('L'));h,w=a.shape
    if h<=max_aspect*w or w<2:return []
    # At least 2 rows with no substantial ink at either threshold. A JPEG
    # background is not exactly white; split without dropping any pixels.
    gaps=_runs(~((a<220).any(1)|(a<180).any(1)))
    candidates=[(s,e,(s+e)//2) for s,e in gaps if e-s>=max(2,round(w*.12))]
    # DP: use the fewest segments satisfying the target length; prefer
    # balanced chunks and wider blank seams. Never split through dark ink.
    pts=[(0,0)]+[(m,e-s) for s,e,m in candidates if 0<m<h]+[(h,0)]
    best={0:(0.,[])}
    for j,(end,_) in enumerate(pts[1:],1):
        options=[]
        for i,(start,_) in enumerate(pts[:j]):
            if i not in best or not min_aspect*w<=end-start<=max_aspect*w:continue
            prev,path=best[i]
            options.append((prev+100+((end-start)/w-max_aspect*.75)**2*.08-min(pts[j][1]/w,1),path+[end]))
        if options:best[j]=min(options,key=lambda v:v[0])
    if len(pts)-1 not in best:return []
    ends=best[len(pts)-1][1]
    if len(ends)<2:return []
    starts=[0]+ends[:-1]
    return [(0,s,w,e) for s,e in zip(starts,ends)]
