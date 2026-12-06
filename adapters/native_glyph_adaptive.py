"""Geometry-guided native grayscale collection for other vertical book layouts.
No resizing, no inferred character labels. Ambiguous boundaries remain reviewable.
"""
import numpy as np
import hashlib
from .native_glyph_scan import trim,centers
from .native_glyph_ruby_guard import isolate_column


def boxes_from_history(rows, shape):
    h,w=shape; boxes=set()
    for row in rows:
        _,l,r,t,b=row['geo'];l,r,t,b=map(int,(l,r,t,b))
        if 0<=l<r<=w and 0<=t<b<=h:boxes.add((l,r,t,b))
    # source models normally share geometry; merge duplicate overlapping descriptions,
    # never sum OCR votes or treat a duplicate column as separate body text.
    result=[]
    for l,r,t,b in sorted(boxes,key=lambda v:(-(v[0]+v[1]),v)):
        if any(min(r,q[1])-max(l,q[0])>0.65*min(r-l,q[1]-q[0]) for q in result):continue
        result.append((l,r,t,b))
    return result


def is_legacy(page,boxes):
    if page.shape!=(1600,1200):return False
    if not boxes:return True
    cc,_=centers(page)
    # Keep tested fixed layout only where the observed columns actually fit it.
    return len(boxes)<=15 and all(min(abs(x-(l+r)/2) for x in cc)<=18 for l,r,t,b in boxes)


def recover_narrow_columns(page, boxes):
    """Only recover a conspicuous vertical ink band when all history boxes
    are unusably narrow. Keep the recorded vertical body bounds; never OCR
    the header or footer, and mark recovered geometry as unconfirmed."""
    if not boxes or any(r-l>=8 for l,r,t,b in boxes):return None
    t=max(0,min(t for l,r,t,b in boxes));b=min(page.shape[0],max(b for l,r,t,b in boxes))
    if b-t<40:return []
    q=(page[t:b]<128);counts=q.sum(0);active=np.flatnonzero(counts>=max(5,int((b-t)*.025)))
    if not len(active):return []
    runs=np.split(active,np.where(np.diff(active)>5)[0]+1);out=[]
    for z in runs:
        l,r=int(z[0]),int(z[-1])+1
        if not 8<=r-l<=max(12,int(page.shape[1]*.10)):continue
        if min(abs((l+r)/2-(x+y)/2) for x,y,_,_ in boxes)>max(20,2*(r-l)):continue
        ys=np.flatnonzero(q[:,l:r].sum(1)>=2)
        if len(ys)<max(12,int((b-t)*.07)) or ys[-1]-ys[0]<.18*(b-t):continue
        out.append((max(0,l-2),min(page.shape[1],r+2),t,b))
    return sorted(out,key=lambda x:-x[0])

def fit_grid(page,boxes):
    width=float(np.median([r-l for l,r,t,b in boxes if r-l>=8]))
    if not np.isfinite(width):raise ValueError('无法估计正文原生字号')
    p=np.zeros(page.shape[0],dtype=float)
    for l,r,t,b in boxes:
        if r-l>=width*.7:p[t:b]+=(page[t:b,l:r]<128).sum(1)
    # Estimate pitch from correlation on interior rows, then refine fractional
    # pitch and phase by minimizing the ink crossing candidate cell boundaries.
    lo=max(5,int(width*.78));hi=min(len(p)//4,int(width*1.4)+1)
    if hi<=lo:raise ValueError('无法估计纵向字格周期')
    score=[float(np.dot(p[k:],p[:-k]))/max(1,np.linalg.norm(p[k:])*np.linalg.norm(p[:-k])) for k in range(lo,hi)]
    k=lo+int(np.argmax(score)); ys=np.arange(-2,int(len(p)/max(1,k-2))+3)
    best=None
    for pitch in np.arange(max(lo,k-1.25),min(hi,k+1.26),.125):
        phase=np.arange(0,pitch,.5); ix=np.rint(phase[:,None]+ys[None,:]*pitch).astype(int)
        valid=(ix>0)&(ix<len(p)-1);ix=np.clip(ix,1,len(p)-2)
        val=((p[ix]+.25*(p[ix-1]+p[ix+1]))*valid).sum(1)/np.maximum(1,valid.sum(1))
        j=int(np.argmin(val)); item=(float(val[j]),float(pitch),float(phase[j]))
        if best is None or item<best:best=item
    return best[1],best[2],width


def scan_adaptive(page,scanner,boxes):
    if not boxes:raise ValueError('此版面需要已完成OCR的物理列坐标，不能套用固定版面')
    pitch,phase,width=fit_grid(page,boxes);cols=[]
    for l,r,t,b in boxes:
        if r<=l or b<=t:continue
        z=page[t:b,l:r]
        # Screenshot antialiasing may connect adjacent glyphs with near-white
        # pixels. Only derive segmentation from a darker mask; never rewrite
        # the source pixels or the byte-exact fingerprint.
        faint=int(((z>=240)&(z<255)).sum()); dark=int((z<128).sum())
        faint_only_rows=int(((z<255).any(1)&~(z<240).any(1)).sum())
        threshold=240 if dark and (faint>0.12*dark or faint_only_rows>0.08*len(z)) else 255
        occupancy=(z<threshold).sum(1)
        if not occupancy.any():continue
        # Per-column phase can differ (e.g. title / indented column). Fit using
        # actual gray rows; favor page phase if a short column is ambiguous.
        ink_rows=np.flatnonzero(occupancy);first,last=int(ink_rows[0]),int(ink_rows[-1])
        # Search pitch and phase independently per column. Fractional rasterization
        # makes a half-pixel pitch error accumulate over 40 characters.
        best=None
        for step in np.arange(max(3,pitch-1.25),pitch+1.26,.125):
            phases=np.arange(0,step,.5);base=np.arange(-2,int(page.shape[0]/step)+3)*step
            ix=np.rint(base[None,:]+phases[:,None]).astype(int)
            valid=(ix>first)&(ix<=last);q=np.clip(ix,1,len(occupancy)-2)
            near=np.minimum.reduce([occupancy[np.clip(q+d,0,len(occupancy)-1)] for d in (-2,-1,0,1,2)])
            cost=((near>0)*20+near+occupancy[q]*.08)*valid
            scores=cost.sum(1)/np.maximum(1,valid.sum(1))+.04*abs(step-pitch)
            j=int(np.argmin(scores));item=(float(scores[j]),float(step),float(phases[j]))
            if best is None or item<best:best=item
        _,step,localphase=best
        cuts=[];ambiguous=[]
        for v in np.rint(np.arange(-2,int(page.shape[0]/step)+3)*step+localphase).astype(int):
            if not 0<v<len(occupancy):continue
            near=range(max(1,v-3),min(len(occupancy),v+4));zero=[i for i in near if occupancy[i]==0]
            if zero:cuts.append(min(zero,key=lambda i:abs(i-v)))
            elif first<v<=last:ambiguous.append(t+int(v))
        cuts=sorted(set([0,len(occupancy),*cuts]))
        def segment(q,left,top):
            out=[]
            for u,v in zip(cuts,cuts[1:]):
                crop=q[u:v]
                if not (crop<threshold).any():continue
                yy,xx=np.where(crop<threshold)
                x0,y0,x1,y1=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
                raw=crop[y0:y1,x0:x1];h,w=raw.shape
                d=hashlib.sha256(raw.tobytes());match=scanner.bank.get((h,w,d.digest()))
                out.append([left+x0,top+u+y0,left+x1,top+u+y1,match[0] if match else None,d.hexdigest(),int((raw<255).sum())])
            return out
        groups=segment(z,l,t);_,groups,records=isolate_column(page,l,r,t,b,groups,segment)
        if groups:cols.append({'x':[l,r],'g':groups,'ruby_guard':records,'grid_pitch':step,'uncertain_boundaries':ambiguous,'segmentation_threshold':threshold})
    return {'pitch':pitch,'phase':phase,'body_width':width,'cols':cols,'adaptive':True}
