"""Read-only page-shared straight wall experiment. No reference text."""
import numpy as np,cv2
from adapters.native_column_envelope import page_grid

def straight_page(page,cols):
 g=page_grid(cols)
 if g is None:return None,[dict(status='no_grid') for c in cols]
 centers,fitted,pitch,good=g
 widths=np.array([c.width for c in cols]);med=float(np.median(widths[good]));base=int(round(med))+2
 # same page width; no independent width changes, no curved paths
 options=range(max(3,base-1),min(int(pitch*.72),base+3)+1)
 if not options:return None,[dict(status='no_width') for c in cols]
 slots=[]
 for i,c in enumerate(cols):
  ctr=fitted[i];a=max(0,int(round(ctr-pitch/2)));z=min(page.shape[1],int(round(ctr+pitch/2)));t,b=c.top,c.bottom
  if not good[i] or c.width>pitch*.72 or z<=a or b<=t:slots.append(None);continue
  raw=page[t:b,a:z];mid=ctr-a;h,w=raw.shape; ink=raw<220;weak=raw<240
  _,lab,st,_=cv2.connectedComponentsWithStats(ink.astype('uint8'),connectivity=8)
  _,wl,ws,_=cv2.connectedComponentsWithStats(weak.astype('uint8'),connectivity=8)
  # Body proxy: whole dark components whose center is in central font band.
  # Not ground truth; isolated radical or ruby may violate this proxy.
  x,y,ww,hh,area=st.T;cx=x+(ww-1)/2
  bodyids=(abs(cx-mid)<=med*.39)&(np.arange(len(st))>0)
  body=ink&bodyids[lab]
  proj=ink.sum(0);wp=weak.sum(0);bp=body.sum(0)
  slots.append((a,z,t,b,mid,raw,ink,weak,lab,wl,st,ws,body,proj,wp,bp))
 def choices(slot,width):
  a,z,t,b,mid,raw,ink,weak,lab,wl,st,ws,body,proj,wp,bp=slot;w=z-a
  # width constant; shift horizontal placement within 4 px of shared grid
  for shift in range(-4,5):
   l=int(round(mid-(width-1)/2))+shift;r=l+width-1
   if l<0 or r>=w:continue
   # cut count = connected components on both sides of the retained INTERIOR.
   def cross(stats):
    x=stats[1:,0];end=x+stats[1:,2]-1
    return int(((x<=l)&(end>l)|(x<r)&(end>=r)).sum())
   deepcut=cross(st);weakcut=cross(ws)
   lost=int(bp[:l+1].sum()+bp[r:].sum());edge=int(proj[l]+proj[r]);weakedge=int(wp[l]+wp[r]);removed=int(proj[:l+1].sum()+proj[r:].sum())
   # penalize body truncation first, then boundary ink; width priors prevent ruby capture.
   score=lost*15+deepcut*80+edge*8+weakedge*.18+weakcut*.2+abs(shift)*.35
   yield (score,l,r,lost,deepcut,weakcut,edge,weakedge,removed,shift)
 # Robust common width minimizing loss, with width prior (one pixel larger incurs small cost per col).
 scores=[]
 for width in options:
  selected=[min(choices(s,width),default=None) if s else None for s in slots]
  cost=sum(min(v[0],250) for v in selected if v is not None)+len([v for v in selected if v is not None])*abs(width-base)*.9
  scores.append((cost,width,selected))
 _,width,selected=min(scores,key=lambda v:v[0]);results=[]
 for c,s,v in zip(cols,slots,selected):
  if s is None or v is None:results.append(dict(status='special'));continue
  a,z,t,b,mid,raw,ink,weak,lab,wl,st,ws,body,proj,wp,bp=s
  _,l,r,lost,deepcut,weakcut,edge,weakedge,removed,shift=v
  clean=raw.copy();clean[:,:l+1]=255;clean[:,r:]=255
  status='strict240' if not (lost or deepcut or edge or weakcut or weakedge) else ('strong220' if not(lost or deepcut or edge) else 'review')
  results.append(dict(status=status,roi=[a,t,z,b],bounds=[a+l,t,a+r+1,b],width=width,shift=shift,body_proxy_loss=lost,cross220=deepcut,cross240=weakcut,edge220=edge,edge240=weakedge,removed220=removed,removed240=int((weak&(raw!=clean)).sum()),raw=raw,clean=clean))
 return dict(pitch=pitch,median_old_width=med,width=width,eligible=sum(s is not None for s in slots)),results
