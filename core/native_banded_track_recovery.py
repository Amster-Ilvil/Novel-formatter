"""Local-assignment fallback for sparse/leaning vertical print, with native pixels."""
from dataclasses import dataclass
import numpy as np
from .native_sparse_recovery import runs


@dataclass(frozen=True)
class Track:
    box: tuple
    tiles: tuple
    ink: int
    rows: int


def propose(gray, prior_count, max_columns):
    h,w=gray.shape
    if h<360 or not .32*h<=w<=.85*h or prior_count>max_columns:
        return ()
    sparse=prior_count==0 or prior_count>=24
    leaning=4<=prior_count<=12
    if not (sparse or leaning):
        return ()
    ink=gray<128
    ink[:round(.07*h)]=False
    ink[round(.90*h):]=False
    mass=int(ink.sum())
    if not mass or mass/(h*w)>(.014 if sparse else .025):
        return ()
    import cv2
    _, labels, stats, centers=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
    _,_,cw,ch,ca=stats.T
    witness=(cw>=.004*h)&(cw<=.038*h)&(ch>=.004*h)&(ch<=.040*h)&(ca>=.000008*h*h)
    witness[0]=False
    yy,xx=np.where(witness[labels])
    if len(xx)<.65*mass or len(xx)<max(300,h/3):
        return ()
    mid=h//2
    pad=round(.08*h)
    def projected(s):
        return np.bincount(xx-np.rint(s*(yy-mid)).astype(int)+pad,minlength=w+2*pad)
    def power(v):
        return np.dot(v.astype('float64'),v)
    zero=projected(0)
    slope=0.
    v=zero
    if leaning:
        candidates=np.arange(-25,26)*.002
        fits=[power(projected(s)) for s in candidates]
        slope=float(candidates[int(np.argmax(fits))])
        if not .022<=abs(slope)<=.048 or max(fits)<1.28*power(zero):
            return ()
        v=projected(slope)
    raw=[]
    for l,r in runs(v>=max(3,int(.005*h))):
        if not .009*h<=r-l<=.028*h:
            continue
        l,r=int(l-pad),int(r-pad)
        take=(xx-np.rint(slope*(yy-mid))>=l)&(xx-np.rint(slope*(yy-mid))<r)
        y=yy[take]
        if not len(y) or int(y.max()-y.min())<.075*h or len(y)<.035*len(xx):
            continue
        distinct=0
        last=-h
        for lo,hi in runs(np.bincount(y,minlength=h)>0):
            if hi-lo>=.004*h and lo-last>=.008*h:
                distinct+=1
                last=lo
        if distinct<4:
            continue
        raw.append((l,r,int(y.min()),int(y.max())+1,len(y),distinct))
    if sum(x[4] for x in raw)<.91*len(xx):
        return ()
    if (sparse and not 2<=len(raw)<=3) or (leaning and not (4<=len(raw)<=10 and abs(len(raw)-prior_count)<=2)):
        return ()
    if len(raw)>max_columns:
        return ()
    widths=np.asarray([r-l for l,r,*_ in raw])
    cell=float(np.median(widths))
    gaps=np.diff([(l+r)/2 for l,r,*_ in raw])
    if np.min(widths)<.76*cell or np.max(widths)>1.30*cell or min(gaps)<1.42*cell:
        return ()
    unit=float(min(gaps))
    if any(not any(abs(g/unit-k)<=.20 for k in (1,2,3)) for g in gaps):
        return ()
    # A local x(y) corridor, represented as lossless source rectangles. Assign
    # non-overlapping x bands in deskew coordinates; never rotate or resample.
    result=[]
    for i,(l,r,t,b,_,nrows) in enumerate(raw):
        band_l=max(l-round(.19*cell),round((raw[i-1][1]+l)/2) if i else 0)
        band_r=min(r+round(.19*cell),round((r+raw[i+1][0])/2) if i+1<len(raw) else w)
        t0=max(round(.07*h),t-round(.72*cell))
        b0=min(round(.90*h),b+round(.72*cell))
        offsets=np.rint(slope*(np.arange(t0,b0)-mid)).astype(int)
        tiles=[]
        for u,vv in zip(np.r_[0,np.flatnonzero(np.diff(offsets))+1],
                        np.r_[np.flatnonzero(np.diff(offsets))+1,len(offsets)]):
            x0=max(0,band_l+int(offsets[u])); x1=min(w,band_r+int(offsets[u]))
            y0=t0+int(u); y1=t0+int(vv)
            ys,xs=np.where(gray[y0:y1,x0:x1]<130)
            if len(xs):
                tiles.append((x0+max(0,int(xs.min())-2),y0+int(ys.min()),
                              x0+min(x1-x0,int(xs.max())+3),y0+int(ys.max())+1))
        if not tiles:
            return ()
        rect=(min(z[0] for z in tiles),min(z[1] for z in tiles),max(z[2] for z in tiles),max(z[3] for z in tiles))
        dark=sum(int(ink[y:b,x:r].sum()) for x,y,r,b in tiles)
        result.append(Track(rect,tuple(tiles),dark,nrows))
    if sum(t.ink for t in result)<.85*mass:
        return ()
    return tuple(reversed(result))
