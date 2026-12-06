"""Conservative single-column recovery from native ink, within recorded body bounds.
Recovered geometry is advisory only; caller must withhold glyph training labels.
"""
from __future__ import annotations
import numpy as np


def recover_single_ink_column(page, boxes):
    """Return a single replacement box only when old geometry misses an obvious
    sole ink band or invents empty columns. Never scan outside the existing
    vertical body range. Do not touch multi-column pages or short ornaments.
    """
    if not boxes or len(boxes)>10:
        return None
    top=max(0,min(t for l,r,t,b in boxes));bottom=min(page.shape[0],max(b for l,r,t,b in boxes))
    if bottom-top<80:return None
    q=page[top:bottom]<128
    active=np.flatnonzero(q.sum(axis=0)>=max(3,int((bottom-top)*.008)))
    if not len(active):return None
    runs=np.split(active,np.where(np.diff(active)>6)[0]+1)
    # Reject isolated horizontal debris and short decorations; no inference from faint noise.
    bands=[]
    for z in runs:
        l,r=int(z[0]),int(z[-1])+1
        if r-l<10:continue
        ys=np.flatnonzero(q[:,l:r].sum(1)>=2)
        if len(ys)>=30 and ys[-1]-ys[0]>=75:bands.append((l,r))
    if len(bands)!=1:return None
    l,r=bands[0]
    if not 12<=r-l<=min(80,page.shape[1]*.10):return None
    # Real body ink outside this column (including short columns) blocks recovery.
    outside=q.copy();outside[:,max(0,l-7):min(q.shape[1],r+7)]=False
    if outside.sum()>max(18,.012*q[:,l:r].sum()):return None
    if not any(min(r,x1)>=max(l,x0)-5 for x0,x1,_,_ in boxes):return None
    if len(boxes)==1:
        x0,x1,_,_=boxes[0]
        if x0<=l+1 and x1>=r-1:return None
    return [(max(0,l-2),min(page.shape[1],r+2),top,bottom)]
