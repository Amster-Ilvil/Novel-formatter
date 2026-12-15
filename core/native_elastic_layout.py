"""Experimental image-only vertical Japanese text layout recovery.

Call on a confirmed body region, not on an entire mixed illustration page.
No text, DOM, OCR, font or Ruby labels are used. Every unassigned dark pixel
is returned as review evidence, NOT classified as Ruby merely by its size.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

@dataclass
class Layout:
    pitch: float | None
    centers: np.ndarray
    labels: np.ndarray
    unassigned: np.ndarray
    columns: list
    pitch_strength: float


def estimate_pitch(ink, low=22., high=52.):
    """Pool per-strip Fourier magnitudes; never pool phases across tracks."""
    if not 5 <= low < high: raise ValueError('invalid pitch range')
    h,w=ink.shape
    q=np.arange(low,high+.0001,.1); y=np.arange(h)
    width=max(8,round(low*1.1)); step=max(4,round(width*2/3))
    ps=np.stack([ink[:,x:x+width].sum(1) for x in range(0,w,step)])
    ps=ps[ps.sum(1)>150]
    if not len(ps):return None,0.
    spec=np.exp(2j*np.pi*y[:,None]/q)
    scores=(np.abs(ps@spec)/ps.sum(1)[:,None]).mean(0)
    i=int(scores.argmax());return float(q[i]),float(scores[i])


def fit_lattice(p, pitch):
    ys=np.arange(len(p)); qv=np.arange(pitch-2,pitch+2.0001,.1)
    f=p@np.exp(2j*np.pi*ys[:,None]/qv); amps=np.abs(f)/max(1,p.sum())
    y,b=np.flatnonzero(p)[[0,-1]];b+=1;best=None
    for j in np.argsort(amps)[-12:]:
        q=float(qv[j]);ph0=(np.angle(f[j])/(2*np.pi)*q-q/2)%q
        for s in range(-5,6):
            ph=(ph0+s)%q
            ed=np.unique(np.clip(np.rint(np.arange(ph+np.floor((y-ph)/q)*q,b+q,q)).astype(int),0,len(p)))
            inner=ed[(ed>y)&(ed<b)]
            cost=float(p[inner].sum()/max(1,p.sum()))-.12*amps[j]+.002*abs(q-pitch)
            if best is None or cost<best[0]:best=(cost,q,ed)
    return best[1:]


def elastic_edges(p,ed):
    """Jointly choose local cuts, penalizing spacing distortion and ink cuts."""
    sm=gaussian_filter1d(p.astype(float),.65); scale=max(1,np.percentile(p[p>0],85))
    cand=[np.unique(np.clip(e+np.arange(-5,6),0,len(p))) for e in ed]
    cand[0]=np.array([ed[0]]);cand[-1]=np.array([ed[-1]])
    cost=np.zeros(1); backs=[]
    for i in range(1,len(cand)):
        a,b=cand[i-1],cand[i];delta=b[None,:]-a[:,None]
        v=cost[:,None]+.018*(delta-(ed[i]-ed[i-1]))**2+.008*((b-ed[i])**2)[None,:]
        v[delta<=0]=1e6
        if i<len(cand)-1:v+=sm[np.minimum(b,len(p)-1)][None,:]/scale
        back=v.argmin(0);cost=v[back,np.arange(len(b))];backs.append(back)
    k=cost.argmin();out=[cand[-1][k]]
    for i in range(len(backs)-1,-1,-1):
        k=backs[i][k];out.append(cand[i][k])
    return np.array(out[::-1])


def recover(ink, pitch=None, pitch_range=(22.,52.)):
    """Recover provisional slots, with exact accounting of all input ink.

    Assumes a near-upright vertical body region of roughly uniform body size.
    Does not force unresolved material into a glyph or discard it.
    """
    ink=np.asarray(ink,dtype=bool)
    if ink.ndim!=2 or not all(ink.shape):raise ValueError('expected nonempty 2-D mask')
    labels=np.zeros(ink.shape,np.int32)
    if pitch is None:pitch,strength=estimate_pitch(ink,*pitch_range)
    else:strength=float('nan')
    if pitch is None or not ink.any():return Layout(pitch,np.array([],int),labels,ink.copy(),[],strength)
    if not np.isfinite(pitch) or pitch<=5:raise ValueError('invalid pitch')
    h,w=ink.shape;pr=ink.sum(0);sm=gaussian_filter1d(pr.astype(float),pitch*.14)
    peaks,_=find_peaks(np.r_[0,sm,0],distance=pitch*.88,prominence=max(2,sm.max()*.012))
    peaks=peaks-1;peaks=peaks[(peaks>=0)&(peaks<w)];peaks=peaks[sm[peaks]>max(3,sm.max()*.018)]
    _,cc,st,cent=cv2.connectedComponentsWithStats(ink.astype('uint8'),8)
    owner=np.zeros(ink.shape,np.int32)
    for j,(x,y,ww,hh,n) in enumerate(st[1:],1):
        cx,cy=cent[j];k=int(np.argmin(abs(peaks-cx))) if len(peaks) else -1
        if k<0:continue
        dist=abs(peaks[k]-cx)
        # Only exclude from provisional BODY assignment; preserve in residual.
        if dist>pitch*.48 and ww<pitch*.56 and hh<pitch*.65:continue
        if dist>pitch*.64 or ww>pitch*1.35:continue
        sl=np.s_[y:y+hh,x:x+ww];owner[sl][cc[sl]==j]=k+1
    n=0;columns=[]
    # right-to-left reading order; within each column top to bottom
    for k in range(len(peaks),0,-1):
        peak=peaks[k-1];x=max(0,int(peak-pitch*.8));r=min(w,int(peak+pitch*.8+1))
        m=owner[:,x:r]==k;p=m.sum(1)
        if p.sum()<12:continue
        q,ed=fit_lattice(p,pitch);ed=elastic_edges(p,ed)
        yy=np.flatnonzero(p);ed[0]=min(ed[0],yy[0]);ed[-1]=max(ed[-1],yy[-1]+1)
        ids=[]
        for y,b in zip(ed[:-1],ed[1:]):
            sl=m[y:b]
            if sl.any():n+=1;labels[y:b,x:r][sl]=n;ids.append(n)
        columns.append(dict(center=int(peak),pitch=float(q),edges=ed.tolist(),ids=ids))
    return Layout(pitch,peaks,labels,ink&(labels==0),columns,strength)
