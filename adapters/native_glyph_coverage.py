"""Advisory missing vertical column proposals, independent of OCR text.
Never add to the publication automatically. Short columns may be missed.
"""
import numpy as np
def runs(mask):
 a=np.flatnonzero(mask);return [(int(b[0]),int(b[-1])+1) for b in np.split(a,np.where(np.diff(a)>1)[0]+1) if len(b)]
def uncovered(a,boxes):
 if not boxes:return []
 h,w=a.shape;t=int(.04*h);b=int(.96*h);q=(a[t:b]<128);p=q.sum(0); covered=np.zeros(w,bool)
 for l,r,_,_ in boxes:covered[max(0,l-7):min(w,r+7)]=True
 raw=runs((p>=max(12,int(h*.035)))&~covered); out=[]
 for l,r in raw:
  if out and l-out[-1][1]<=4:out[-1][1]=r
  else:out.append([l,r])
 W=float(np.median([r-l for l,r,_,_ in boxes]));res=[]
 for l,r in out:
  if not .57*W<=r-l<=1.5*W:continue
  ys=np.flatnonzero(q[:,l:r].sum(1)>=2)
  if len(ys)<int(h*.095) or ys[-1]-ys[0]<h*.18:continue
  res.append([l,t+int(ys[0]),r,t+int(ys[-1])+1])
 return res
