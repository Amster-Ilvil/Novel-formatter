"""Conservative image-only review of split horizontal chapter headings.
Never changes page type, OCR text, or reading order automatically.
"""
import numpy as np


def heading_boxes(a):
    import cv2
    a=np.asarray(a)
    if a.ndim!=2 or not a.size:return []
    h,w=a.shape; ink=a<128
    n,_,stats,_=cv2.connectedComponentsWithStats(ink.astype('uint8'),8)
    # Ignore edge-connected scanner streaks only for candidate search.
    c=[tuple(map(int,s)) for s in stats[1:] if s[4]>=3 and s[0]>max(2,w*.008) and s[0]+s[2]<w*(1-.008) and s[1]>2 and s[1]+s[3]<h-2]
    div=[s for s in c if s[2]<=max(6,w*.01) and h*.055<=s[3]<=h*.22 and s[3]>=12*s[2]]
    if len(div)!=1:return []
    d=div[0];x,y,dw,dh,_=d;cy=y+dh/2
    rest=[s for s in c if s!=d]
    valid=[s for s in rest if abs(s[1]+s[3]/2-cy)<dh*.24 and s[3]<=dh*.35 and s[2]<=dh*.5]
    if sum(s[4] for s in valid)<.94*sum(s[4] for s in rest):return []
    g=[[s for s in valid if s[0]+s[2]<x],[s for s in valid if s[0]>x+dw]]
    if any(len(s)<2 or sum(q[4] for q in s)<100 for s in g):return []
    out=[]
    for ss in g:
        x0=min(s[0] for s in ss);y0=min(s[1] for s in ss);x1=max(s[0]+s[2] for s in ss);y1=max(s[1]+s[3] for s in ss)
        pad=round(dh*.035);out.append([max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)])
    return out
