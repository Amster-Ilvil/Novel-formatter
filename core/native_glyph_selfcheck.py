"""V71 bounded native L1 collision, no image rescaling, advisory results."""
import json, time,collections,sys
from pathlib import Path
import numpy as np
from numba import njit,prange
# Exact grayscale L1 = total ink - 2*overlap. 48 canvas, original pixels; no resizing.
# Keep no wrap: support is confined by the original crop + zero padding; explicit bounds.
SH=np.array(sorted([(dy,dx) for dy in range(-4,5) for dx in range(-4,5)],key=lambda p:(abs(p[0])+abs(p[1]),*p)),np.int32)
@njit(cache=True)
def collide(q,b,qr,qc,br,bc,qa,ba,yy,xx,limit):
 size=q.shape[0]
 den=qa+ba
 if den==0:return 1.,0,0
 best=int(limit*den)+1;dybest=0;dxbest=0
 lr=np.empty(9,np.int32);lc=np.empty(9,np.int32)
 for k in range(-4,5):
  rs=0;cs=0
  for j in range(size):
   s=j-k;rs+=abs(qr[j]-(br[s] if 0<=s<size else 0));cs+=abs(qc[j]-(bc[s] if 0<=s<size else 0))
  # any shifted mass outside canvas is counted in the denominator and projection bound
  if k>0:
   for j in range(size-k,size):rs+=br[j];cs+=bc[j]
  elif k<0:
   for j in range(-k):rs+=br[j];cs+=bc[j]
  lr[k+4]=rs;lc[k+4]=cs
 for k in range(len(SH)):
  dy,dx=SH[k];bound=max(lr[dy+4],lc[dx+4]);
  if bound>=best:continue
  ov=0
  for j in range(len(yy)):
   y,x=yy[j],xx[j];a=y-dy;c=x-dx
   if 0<=a<size and 0<=c<size:ov+=min(int(q[y,x]),int(b[a,c]))
  val=den-2*ov
  if val<best:best=val;dybest=dy;dxbest=dx
 return best/den,dybest,dxbest
@njit(cache=True,parallel=True)
def scan(Y,rows,cols,mass,pages,labidx,table,counts,indices,limit,need):
 n=len(indices);out=np.full((n,7),-1.,np.float64)
 for k in prange(n):
  i=indices[k];label=labidx[i];yy,xx=np.nonzero(Y[i]);m=mass[i];best=2.;second=2.;bidx=-1;sid=-1;dy=0;dx=0;count=0
  for j in range(counts[label]):
   r=table[label,j]
   if pages[r]==pages[i]:continue
   count+=1
   # templates table has <=1 reference per page
   val,ddy,ddx=collide(Y[i],Y[r],rows[i],cols[i],rows[r],cols[r],m,mass[r],yy,xx,min(limit,second))
   if val<best:second=best;sid=bidx;best=val;bidx=r;dy=ddy;dx=ddx
   elif val<second:second=val;sid=r
   if second<=need:break
  out[k,0]=best;out[k,1]=second;out[k,2]=bidx;out[k,3]=sid;out[k,4]=dy;out[k,5]=dx;out[k,6]=count
 return out


@njit(cache=True,parallel=True)
def altsearch(Y,rows,cols,mass,pages,lab,queries,reps,limit):
 out=np.full((len(queries),5),-1.,np.float64)
 for k in prange(len(queries)):
  i=queries[k];yy,xx=np.nonzero(Y[i]);best=limit;ref=-1;dy=0;dx=0;tested=0
  for r in reps:
   if pages[r]==pages[i] or lab[r]==lab[i]:continue
   if abs(mass[i]-mass[r])>=best*(mass[i]+mass[r]):continue
   val,a,b=collide(Y[i],Y[r],rows[i],cols[i],rows[r],cols[r],mass[i],mass[r],yy,xx,best)
   tested+=1
   if val<best:best=val;ref=r;dy=a;dx=b
  out[k,0]=best;out[k,1]=ref;out[k,2]=dy;out[k,3]=dx;out[k,4]=tested
 return out
