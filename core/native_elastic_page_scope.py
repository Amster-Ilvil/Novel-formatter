"""Image-only page scope for elastic layout; all results provisional.
Never discard margins or classify artwork from a text lattice.
"""
from dataclasses import dataclass
import numpy as np
from core.native_elastic_layout import recover,estimate_pitch

@dataclass
class ScopedLayout:
    labels: np.ndarray
    unassigned: np.ndarray
    margin_review: np.ndarray
    top: int
    layout: object


def header_cut(ink,pitch):
    """Only propose removal of an isolated, short horizontal header band.
    No percent-based cutting of text. Uncertain material remains in review.
    """
    h,w=ink.shape
    p=ink.sum(1);edges=np.flatnonzero(np.diff(np.r_[False,p>0,False]));runs=list(zip(edges[::2],edges[1::2]))
    for i,(a,b) in enumerate(runs[:-1]):
        if a>h*.08:break
        if b-a>pitch*.85 or b-a<pitch*.20:continue
        nxt=runs[i+1][0]
        if nxt-b<pitch*.40:continue
        xs=np.flatnonzero(ink[a:b].any(0));
        if not len(xs) or xs[-1]-xs[0]<pitch*2.5:continue
        if ink[:a].sum()>max(5,.02*ink[a:b].sum()):continue
        if ink[nxt:].sum()<5*ink[a:b].sum():continue
        return int((b+nxt)//2)
    return 0


def recover_region(ink, pitch_hint=None, *, ordinary_page=False):
    ink=np.asarray(ink,dtype=bool)
    if ink.ndim!=2 or not all(ink.shape):raise ValueError('expected nonempty 2D mask')
    h,w=ink.shape
    if pitch_hint is None:
        pitch_hint,_=estimate_pitch(ink,max(12,h*.012),max(16,h*.038))
    top=header_cut(ink,pitch_hint) if ordinary_page and pitch_hint else 0
    r=recover(ink[top:],pitch=pitch_hint) if pitch_hint else recover(ink[top:])
    labels=np.zeros(ink.shape,np.int32);labels[top:]=r.labels
    margin=np.zeros_like(ink);margin[:top]=ink[:top]
    unassigned=ink&(labels==0)
    assert not (margin&(labels>0)).any()
    assert np.array_equal((labels>0)|unassigned,ink)
    return ScopedLayout(labels,unassigned,margin,top,r)


def short_track_review(ink,book_pitch,local_pitch):
    """Alternate short-column hypothesis, not a confirmed segmentation.

    Only when an isolated full-width strip has a conflicting local period.
    Narrow strips (including possible Ruby) remain unassigned. Do not use
    this hypothesis for automatic glyph-bank insertion or label propagation.
    """
    ink=np.asarray(ink,dtype=bool)
    if not book_pitch or not local_pitch or abs(local_pitch/book_pitch-1)<.12:return None
    if ink.ndim!=2 or not ink.any():return None
    def runs(v):
        e=np.flatnonzero(np.diff(np.r_[False,v,False]));return list(zip(e[::2],e[1::2]))
    strips=runs(ink.any(0));body=[(x,r) for x,r in strips if .65*book_pitch<=r-x<=1.15*book_pitch]
    if len(body)!=1:return None
    x,r=body[0];m=ink[:,x:r];ys=runs(m.any(1))
    if not 4<=len(ys)<=20 or ys[-1][1]-ys[0][0]>book_pitch*22:return None
    if any(b-a>book_pitch*1.1 for a,b in ys):return None
    groups=[]
    for a,b in ys:
        if groups and a-groups[-1][1]<=max(1,round(book_pitch*.055)) and b-groups[-1][0]<=book_pitch*1.08:
            groups[-1]=(groups[-1][0],b)
        else:groups.append((a,b))
    labels=np.zeros(ink.shape,np.int32)
    for k,(a,b) in enumerate(groups,1):labels[a:b,x:r][m[a:b]]=k
    return {'labels':labels,'unassigned':ink&(labels==0),'groups':[(int(a),int(b)) for a,b in groups],'strip':(int(x),int(r)),'review_only':True}
