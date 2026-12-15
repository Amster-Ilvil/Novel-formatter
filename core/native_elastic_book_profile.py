"""Book-local image-only calibration, independent of other books and text."""
from dataclasses import dataclass
import numpy as np
from .native_elastic_layout import estimate_pitch
from .native_elastic_page_scope import recover_region,short_track_review
@dataclass(frozen=True)
class Profile:
    shape:tuple
    pitch:float
    votes:int
    total:int
    mad:float

def measure(ink):
    h,w=ink.shape
    return estimate_pitch(ink,max(10,h*.009),max(18,h*.045))

def calibrate(votes):
    groups={}
    for shape,p,s in votes:
        if p is not None and s>=.08:groups.setdefault(tuple(shape),[]).append(float(p))
    out={}
    for shape,ps in groups.items():
        v=np.array(ps);n=len(v)
        if n<3:continue
        k=max(range(n),key=lambda k:int((abs(v-v[k])<=.035*v[k]).sum()))
        z=v[abs(v-v[k])<=.035*v[k]]
        if len(z)<3 or len(z)<.75*n:continue
        m=float(np.median(z));out[shape]=Profile(shape,m,len(z),n,float(np.median(abs(z-m))))
    return out

def choose_pitch(local,strength,profile,*,ordinary):
    if profile is None:return local,'local_only_review'
    if local is None or strength<.08:return profile.pitch,'book_prior_review'
    if abs(local/profile.pitch-1)<=.06:return local,'local_agrees'
    if ordinary:return local,'conflicting_page_review'
    return profile.pitch,'mixed_conflict_review'

def recover_book_region(ink,profile=None,*,ordinary=False):
    p,s=measure(ink) if ordinary or profile is None else estimate_pitch(ink,max(8,profile.pitch*.65),profile.pitch*1.55)
    chosen,reason=choose_pitch(p,s,profile,ordinary=ordinary)
    r=recover_region(ink,chosen,ordinary_page=ordinary)
    alt=short_track_review(ink,profile.pitch,p) if profile is not None and not ordinary else None
    return r,dict(local=p,strength=s,chosen=chosen,reason=reason,short_review=alt is not None),alt
