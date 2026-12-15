"""Book/page adaptive geometry: analysis masks only, never resample source glyphs."""
import cv2
import numpy as np
from adapters.native_glyph_independent_grid import segment


def analysis_mask(q):
    """Estimate local paper/ink separation and remove isolated scan specks.
    Return an analysis raster; caller must crop the original clean raster.
    """
    q=np.asarray(q,dtype=np.uint8)
    if not q.size:return q.copy()
    paper=float(np.percentile(q,85))
    otsu,_=cv2.threshold(q,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    threshold=int(np.clip((otsu+paper)/2, 0, min(220,paper-12)))
    ink=(q<threshold).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(ink,8)
    # Only isolated very small components, scale-relative, are noise in the
    # analysis mask. Original pixels (including punctuation) remain untouched.
    min_area=max(2,int(q.shape[1]**2*.0008))
    keep=(stats[:,4]>=min_area);keep[0]=False
    return np.where(keep[labels],q,255).astype(np.uint8)


def adaptive_pitch(data,width):
    """Native-pixel frequency consensus, without a fixed 60px upper bound.
    Search relative to the current page's observed body width.
    """
    if not data or not np.isfinite(width) or width<4:return None
    lo=max(5.,width*.64);hi=width*1.55
    step=max(.04,width/900)
    ps=np.arange(lo,hi+step,step);h=max(len(q) for q,_ in data)
    f=np.exp(-2j*np.pi*np.arange(h)[:,None]/ps)
    powers=[]
    for q,_ in data:
        m=(q<220).sum(1).astype(float);a=np.flatnonzero(m)
        if len(a)<width*2 or a[-1]-a[0]<width*5:continue
        m=m[a[0]:a[-1]+1];m-=m.mean()
        powers.append(abs(m@f[:len(m)])**2/(len(m)*max(np.dot(m,m),1)))
    if len(powers)<2:return None
    score=np.median(powers,axis=0);k=int(np.argmax(score))
    if score[k]<.015 or k in (0,len(ps)-1):return None
    return float(ps[k])


def adaptive_segment(q,p):
    """Independent image-derived slots. No OCR character count enters fitting."""
    return segment(analysis_mask(q),p) if p is not None else None
