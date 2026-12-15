"""V68 independent vertical segmentation; native pixels only, no OCR count."""
import hashlib
import numpy as np
def costs(q):
 d=q<220;a,b=d[:-1],d[1:];adj=a&(b|np.pad(b[:,:-1],((0,0),(1,0)))|np.pad(b[:,1:],((0,0),(0,1))));m=(255-q.astype(float)).sum(1)/255;c=np.zeros(len(q)+1);c[1:-1]=adj.sum(1)*3+.7*np.minimum(m[:-1],m[1:])+.15*(m[:-1]+m[1:]);return c,np.r_[0,adj.sum(1),0]
def pitch_est(data, width=None):
 lo,hi=(19,32) if width is None or 20<=width<=30 else (max(5,width*.70),min(60,width*1.45))
 if hi<=lo or not data:return None
 ps=np.arange(lo,hi+.001,.025);h=max(len(q) for q,t in data);f=np.exp(-2j*np.pi*np.arange(h)[:,None]/ps);power=np.zeros(len(ps));num=0
 for q,t in data:
  m=(q<220).sum(1).astype(float);a=np.flatnonzero(m>0)
  if len(a)<80 or a[-1]-a[0]<240:continue
  m=m[a[0]:a[-1]+1];m-=m.mean();power+=abs(m@f[:len(m)])**2/(len(m)*max(np.dot(m,m),1));num+=1
 return float(ps[np.argmax(power)]) if num else None
def segment(q,p):
 if not np.isfinite(p) or p<5 or q.ndim!=2 or not q.size:return None
 c,adj=costs(q);ink=(q<220).sum(1);active=np.flatnonzero(ink>0)
 if not len(active):return None
 first,last=active[[0,-1]];cum=np.r_[0,np.cumsum(ink)];nmax=int(np.ceil(len(q)/(p-1.5)))+3
 ps=np.arange(max(3,p-1.45),p+1.451,.05);ph=np.arange(0,ps[-1],.5);pp,offset=np.meshgrid(ps,ph,indexing='ij');pp=pp.ravel();offset=offset.ravel();valid=offset<pp;pp=pp[valid];offset=offset[valid]
 start=first-offset;ys=np.rint(start[:,None]+pp[:,None]*np.arange(nmax)).astype(int);ys=np.clip(ys,0,len(q));nn=np.argmax(ys>last,axis=1);valid=(nn>0)&(ys[:,0]<=first);ix=np.arange(len(ys));j=np.arange(nmax);internal=(j[None,:]>0)&(j[None,:]<nn[:,None]);cost=(c[ys]*internal).sum(1)/np.maximum(nn-1,1)
 counts=np.diff(cum[ys],axis=1);inside=j[None,:-1]<nn[:,None];empty=((counts<3)&inside).sum(1);firstmass=counts[:,0];lastmass=counts[ix,np.maximum(nn-1,0)];edgepen=.8*((firstmass<5).astype(float)+(lastmass<5).astype(float))
 score=cost+.025*(pp-p)**2+.22*empty+edgepen;score[~valid]=np.inf;
 if not np.isfinite(score).any():return None
 k=int(score.argmin());best=(None,ys[k,:nn[k]+1]);p=float(pp[k])
 eq=best[1];n=len(eq)-1;cand=np.clip(eq[:,None]+np.arange(-5,6),0,len(q));pen=c[cand]+.16*(cand-eq[:,None])**2;pen[0,cand[0]>first]=np.inf;pen[-1,cand[-1]<=last]=np.inf;dp=pen[0];backs=[]
 for j in range(1,n+1):
  delta=cand[j,:,None]-cand[j-1,None,:];v=dp[None,:]+.60*(delta-p)**2;v[(delta<.62*p)|(delta>1.38*p)]=np.inf;k=v.argmin(1);backs.append(k);dp=pen[j]+v[np.arange(len(k)),k]
 if np.isfinite(dp.min()):
  k=int(dp.argmin());path=[int(cand[-1,k])]
  for j in range(n-1,-1,-1):k=int(backs[j][k]);path.append(int(cand[j,k]))
  new=np.array(path[::-1])
 else:new=eq
 slots=[]
 for a,b in zip(new,new[1:]):
  tile=q[a:b];slots.append(dict(y=[int(a),int(b)],ink=int((tile<220).sum()),sha256=hashlib.sha256(tile.tobytes()).hexdigest()))
 return dict(fitted_pitch=p,equal=eq.tolist(),new=new.tolist(),slots=slots,cross=int((adj[new]>0).sum()),cross_pixels=int(adj[new].sum()),covered=int(ink[new[0]:new[-1]].sum()),total=int(ink.sum()))
