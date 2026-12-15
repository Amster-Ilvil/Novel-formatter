"""Source-attested EPUB repair with stale-input, pixel-evidence and round-trip checks."""
import argparse, json,pathlib,hashlib,zipfile,re,unicodedata,posixpath,collections,tempfile,os
from lxml import etree as E
from PIL import Image

def require(condition, message):
 if not condition: raise ValueError(message)
from rapidfuzz.distance import Levenshtein as L
TRANS={i:i-0xfee0 for i in range(0xff01,0xff5f)};TRANS.update(str.maketrans({'─':'―','—':'―','−':'―','–':'―','⋯':'…','頰':'頬'}))
def norm(s):return re.sub(r'\s+','',unicodedata.normalize('NFC',s)).translate(TRANS)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sections(z):
 opf=next(n for n in z.namelist() if n.endswith('.opf'));root=E.fromstring(z.read(opf)); mp={x.get('id'):x.get('href') for x in root.xpath('//*[local-name()="manifest"]/*')};trees={};els=[]
 for item in root.xpath('//*[local-name()="spine"]/*'):
  p=posixpath.join(posixpath.dirname(opf),mp[item.get('idref')]);
  if not p.endswith(('.xhtml','.html')):continue
  r=E.fromstring(z.read(p));trees[p]=r
  for el in r.xpath('//*[local-name()="body"]//*[local-name()="p" or local-name()="h1" or local-name()="h2" or local-name()="h3" or local-name()="h4"]'):
   # Refuse editing formatted/Ruby text unless a safe text-node map is available; retain unaffected markup.
   for v in el.xpath('.//text()[not(ancestor::*[local-name()="rt" or local-name()="rp"])]'):
    par=v.getparent();attr='tail' if v.is_tail else 'text';raw=str(v);els.append((p,par,attr,raw))
 return trees,els

def _apply(src,dst,ledger,orig,expected_hash):
 if src.resolve()==dst.resolve():raise ValueError('input and output must differ')
 if sha(src)!=expected_hash:raise ValueError('stale input EPUB')
 hashes={};edits=[]
 with zipfile.ZipFile(src) as z:
  trees,els=sections(z);chars=[];coords=[]
  for i,(_,el,attr,t) in enumerate(els):
   # Native input uses precomposed text. Never silently misalign decomposed graphemes.
   if unicodedata.normalize('NFC',t)!=t:raise ValueError('non-NFC input requires grapheme map')
   for j,c in enumerate(t):
    n=norm(c)
    if not n:continue
    require(len(n)==1, "unsupported normalization expansion")
    chars.append(n);coords.append((i,j))
  base="".join(chars)
  last=-1
  for d in sorted(ledger,key=lambda a:a['start']):
   a,b=d['start'],d['end'];before,after=d['before'],d['after'];require(isinstance(a,int) and isinstance(b,int) and 0<=a<b<=len(base) and a>=last and base[a:b]==before, 'invalid, overlapping or stale decision span');last=b
   require(norm(after)==after, 'replacement must use normalized coordinate form');require(bool(d['evidence']), 'missing source evidence')
   for e in d['evidence']:
    p=orig/e['file'];require(p.resolve().parent==orig.resolve(), 'invalid source path')
    if p not in hashes: hashes[p]=sha(p)
    require(hashes[p]==e['sha256'], 'stale source image')
    with Image.open(p) as im: w,h=im.size
    box=e['box'];require(len(box)==4 and all(isinstance(k,int) for k in box) and 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h, 'invalid evidence bounds')
   for tag,j,k,l,m in L.opcodes(before,after):
    if tag!='equal':edits.append((a+j,a+k,after[l:m]))
  node_edits=collections.defaultdict(list)
  for a,b,t in edits:
   if a==b:
    if a==len(coords):i,j=coords[a-1];j+=1
    else:i,j=coords[a]
    node_edits[i].append((j,j,t));continue
   ids=[coords[k] for k in range(a,b)];groups=[]
   for i,j in ids:
    if groups and groups[-1][0]==i:groups[-1][2]=j+1
    else:groups.append([i,j,j+1])
   for gi,(i,j,k) in enumerate(groups):node_edits[i].append((j,k,t if gi==0 else ''))
  updated=set()
  for i,es in node_edits.items():
   p,el,attr,raw=els[i]
   owner=el.getparent() if attr=='tail' else el
   require(owner is not None and not any(E.QName(n).localname in ('ruby','rb','rt','rp') for n in [owner,*owner.iterancestors()]), 'Ruby base edits require explicit Ruby remapping')
   for a,b,t in sorted(es,key=lambda e:(e[0],e[1]),reverse=True):raw=raw[:a]+t+raw[b:]
   setattr(el,attr,raw);updated.add(p)
  expect=base
  for a,b,t in reversed(edits):expect=expect[:a]+t+expect[b:]
  with zipfile.ZipFile(dst,'w') as out:
   for info in z.infolist():out.writestr(info,E.tostring(trees[info.filename],encoding='UTF-8',xml_declaration=True) if info.filename in updated else z.read(info.filename))
 with zipfile.ZipFile(dst) as z:
  require(z.testzip() is None, 'invalid output ZIP');_,els=sections(z);actual=''.join(t for _,_,_,t in els);require(norm(actual)==expect, 'text read-back mismatch')
 return actual,{'input_sha256':expected_hash,'output_sha256':sha(dst),'approved_rows':len(ledger),'edit_operations':len(edits),'source_pages':len(hashes),'updated_xhtml':len(updated),'text_roundtrip':True,'reference_used_in_repair':False}
def apply(src,dst,ledger,orig,expected_hash):
 if src.resolve()==dst.resolve(): raise ValueError('input and output must differ')
 dst.parent.mkdir(parents=True, exist_ok=True)
 fd,tmp=tempfile.mkstemp(prefix='.nf_patch_',suffix='.epub',dir=dst.parent);os.close(fd);tmp=pathlib.Path(tmp)
 try:
  text,report=_apply(src,tmp,ledger,orig,expected_hash);os.replace(tmp,dst);return text,report
 finally:
  tmp.unlink(missing_ok=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('source',type=pathlib.Path);ap.add_argument('destination',type=pathlib.Path);ap.add_argument('ledger',type=pathlib.Path);ap.add_argument('originals',type=pathlib.Path);ap.add_argument('--sha256',required=True);a=ap.parse_args();t,r=apply(a.source,a.destination,json.loads(a.ledger.read_text()),a.originals,a.sha256);a.destination.with_suffix('.txt').write_text(t);a.destination.with_suffix('.freeze.json').write_text(json.dumps(r,indent=2));print(r)
