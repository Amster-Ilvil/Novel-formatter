"""Native Glyph scanner; white-background 1200x1600 vertical novel profile.
No history OCR or Ruby recognition is used. Guard enabled by default; raw page is immutable.
The layout profile must be replaced for other formats. Used by the independent v3.0 Native Glyph workbench.
"""
import base64, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
from .native_glyph_ruby_guard import isolate_column

def runrows(z):
 a=np.flatnonzero((z<255).any(1));return [(int(b[0]),int(b[-1]+1)) for b in np.split(a,np.where(np.diff(a)>1)[0]+1) if len(b)]
def trim(q):
 yy,xx=np.where(q<255);return int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)

def centers(a):
 v=(a[65:1540]<128).sum(0);s=np.convolve(v,np.ones(31),'same');opts=[]
 for pitch in np.arange(69.8,70.9,.1):
  for x in range(1103,1112):
   cc=np.rint(x-pitch*np.arange(15)).astype(int);opts.append((float(s[cc].sum()),x,pitch))
 _,x,pitch=max(opts);return np.rint(x-pitch*np.arange(15)).astype(int),float(pitch)

class NativeGlyphScanner:
    def __init__(self, entries):
        self.bank={}
        for r in entries:
            b=base64.b64decode(r['gray_base64'],validate=True)
            h,w=int(r['height']),int(r['width'])
            if h<=0 or w<=0 or len(b)!=h*w or hashlib.sha256(b).hexdigest()!=r['hash']:
                raise ValueError('invalid glyph fingerprint or dimensions')
            ref=r['reference']
            if not isinstance(ref,str) or not ref:raise ValueError('unconfirmed label')
            key=(h,w,hashlib.sha256(b).digest());value=(ref,r['hash'])
            if key in self.bank and self.bank[key]!=value:raise ValueError('conflicting glyph labels')
            self.bank[key]=value

        self.heights={k[0] for k in self.bank};self.maxh=max(self.heights,default=0)

    @classmethod
    def from_json(cls,path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def scan(self,z,l,top):
     rr=runrows(z); m=len(rr); hits=[[] for _ in rr];pix=(z<255).sum(1);pre=np.r_[0,pix.cumsum()]; rowmin=np.where(z<255,np.arange(z.shape[1]),z.shape[1]).min(1);rowmax=np.where(z<255,np.arange(z.shape[1])+1,0).max(1)
     for j,(y0,_) in enumerate(rr):
      for k in range(j,min(j+18,m)):
       y1=rr[k][1];h=y1-y0
       if h>self.maxh:break
       if h not in self.heights:continue
       x0=int(rowmin[y0:y1].min());x1=int(rowmax[y0:y1].max()); q=z[y0:y1,x0:x1]; key=(h,x1-x0,hashlib.sha256(q.tobytes()).digest());v=self.bank.get(key)
       if v:hits[j].append((k+1,x0,x1,v,int(pre[y1]-pre[y0])))
     dp=[(0,0,[]) for _ in range(m+1)]
     for j in range(m-1,-1,-1):
      best=dp[j+1]
      for k,x0,x1,v,count in hits[j]:
       b=dp[k];score=(count+b[0],b[1]-1)
       if score>best[:2]:best=(*score,[(j,k,x0,x1,v)]+b[2])
      dp[j]=best
     out=[];cursor=0
     def unknown(a,b):
      if a==b:return
      chunks=[]
      for u,v in rr[a:b]:
       if chunks and u-chunks[-1][1]<=7 and v-chunks[-1][0]<=43:chunks[-1][1]=v
       else:chunks.append([u,v])
      for u,v in chunks:
       x0=int(rowmin[u:v].min());x1=int(rowmax[u:v].max());q=z[u:v,x0:x1];out.append([l+x0,top+u,l+x1,top+v,None,hashlib.sha256(q.tobytes()).hexdigest(),int(pre[v]-pre[u])])
     for j,k,x0,x1,(ref,h), in dp[0][2]:
      unknown(cursor,j);u,v=rr[j][0],rr[k-1][1];out.append([l+x0,top+u,l+x1,top+v,ref,h,int(pre[v]-pre[u])]);cursor=k
     unknown(cursor,m)
     return out

    def scan_column(self,page,left,right,top,bottom,*,ruby_guard=True):
        groups=self.scan(page[top:bottom,left:right],left,top)
        if ruby_guard:
            _,groups,records=isolate_column(page,left,right,top,bottom,groups,self.scan)
        else:records=[]
        return groups,records

    def scan_page(self,page,*,ruby_guard=True):
        if page.ndim!=2 or page.shape!=(1600,1200) or page.dtype!=np.uint8:
            raise ValueError('this layout profile requires native 1200x1600 uint8 grayscale')
        cc,pitch=centers(page);cols=[]
        for x in cc:
            l,r=int(x-24),int(x+25)
            g,records=self.scan_column(page,l,r,65,1540,ruby_guard=ruby_guard)
            if g or records:cols.append({'x':[l,r],'g':g,'ruby_guard':records})
        return {'pitch':pitch,'centers':cc.tolist(),'cols':cols}


def main():
    """Low-level CLI for the scanner, no GUI or traditional OCR needed."""
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary',required=True,type=Path)
    parser.add_argument('--pages',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--glob',default='*_txt.png')
    parser.add_argument('--no-ruby-guard',action='store_true',help='diagnostic baseline only')
    args=parser.parse_args();scanner=NativeGlyphScanner.from_json(args.dictionary)
    files=sorted(args.pages.glob(args.glob));results=[]
    if not files:parser.error('no matching pages')
    for f in files:
        with Image.open(f) as im:page=np.asarray(im.convert('L'))
        result=scanner.scan_page(page,ruby_guard=not args.no_ruby_guard);result['file']=f.name;results.append(result)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print(f'{len(results)} pages; output: {args.output}')


if __name__=='__main__':main()
