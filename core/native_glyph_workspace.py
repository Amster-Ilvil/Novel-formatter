"""Offline, series-scoped Native Glyph workflow. No network, no OCR execution.
Legacy validated layout plus native adaptive OCR-column geometry for other vertical layouts.
Labels require explicit approval; exact matching is not proof of correct Unicode.
"""
from __future__ import annotations
import base64, collections, contextlib, gzip, hashlib, io, json, os, re, tempfile, zipfile, uuid
from pathlib import Path, PurePosixPath
import numpy as np
import cv2
from rapidfuzz.distance import Levenshtein
from PIL import Image, ImageDraw
from adapters.native_glyph_scan import NativeGlyphScanner
from adapters.native_glyph_adaptive import boxes_from_history,is_legacy,scan_adaptive,recover_narrow_columns
from core.native_glyph_variant_review import VariantReview
from adapters.native_glyph_coverage import uncovered
from adapters.native_glyph_sparse_v41 import recover_single_ink_column

PROFILE='native-vertical-1200x1600-v1'
SCHEMA=1
IMAGE_SUFFIXES=frozenset({'.png','.jpg','.jpeg','.webp'})

def supported_image(name):
    p=PurePosixPath(str(name).replace('\\','/'))
    return p.suffix.lower() in IMAGE_SUFFIXES and '__MACOSX' not in p.parts and not p.name.startswith('._')

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'));f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(b):return hashlib.sha256(b).hexdigest()
def ident(r):return f"{int(r['width'])}x{int(r['height'])}:{r['hash']}"
def validate_entry(r, *, approved=True):
    if not isinstance(r,dict):raise ValueError('invalid entry')
    w,h=int(r['width']),int(r['height']); b=base64.b64decode(r['gray_base64'],validate=True)
    if not (0<w<=8192 and 0<h<=8192 and len(b)==w*h and sha(b)==r['hash']):raise ValueError('invalid fingerprint or size')
    if approved:
        label=r.get('reference')
        if not isinstance(label,str) or not 1<=len(label)<=12 or any(c.isspace() or ord(c)<32 for c in label) or '□' in label:raise ValueError('invalid confirmed label')
    return b

def load_bank(path):
    p=Path(path)
    if not p.exists():raise ValueError('字库不存在，请先创建系列字库')
    o=read(p)
    if not isinstance(o,dict) or o.get('schema')!=SCHEMA or o.get('profile')!=PROFILE or not o.get('series_id'):raise ValueError('invalid or incompatible series bank; use init --seed to import legacy dictionary')
    entries=o['entries']; seen={}
    for r in entries:
        validate_entry(r); k=ident(r)
        if k in seen:raise ValueError('duplicate fingerprint in bank')
        seen[k]=r['reference']
    return o

@contextlib.contextmanager
def bank_lock(path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);lock=p.with_name(p.name+'.lock')
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:raise ValueError('字库正在写入；请关闭另一写入任务。若上次异常退出，确认无运行任务后删除 .lock 文件。')
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd);yield
    finally:lock.unlink(missing_ok=True)

def init_bank(path,seed=None,*,series_id=None,managed=False):
    with bank_lock(path):
        if Path(path).exists():raise ValueError('字库已存在，不允许覆盖')
        entries=read(seed) if seed else []
        if isinstance(entries,dict):entries=entries['entries']
        dedup={}
        for r in entries:
            validate_entry(r); k=ident(r)
            if k in dedup and dedup[k]['reference']!=r['reference']:raise ValueError('seed contains conflicting labels')
            dedup[k]=r
        dump(path,{'schema':SCHEMA,'profile':PROFILE,'series_id':series_id or uuid.uuid4().hex,'managed':bool(managed),'entries':list(dedup.values())})
        return len(dedup)

class Source:
    """Read original supported raster images directly; never extract arbitrary ZIP paths or edit workspace."""
    def __init__(self,path):
        self.path=Path(path); self.z=None;self.root=None
    def __enter__(self):
        if self.path.is_file() and self.path.suffix.lower()=='.zip':
            self.z=zipfile.ZipFile(self.path); names=self.z.namelist(); candidates=[n for n in names if '/source/original/' in '/'+n and supported_image(n)]
            if not candidates:candidates=[n for n in names if supported_image(n)]
            self.names=candidates
        elif self.path.is_dir():
            self.root=self.path/'source'/'original' if (self.path/'source'/'original').is_dir() else self.path
            self.names=[str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file() and supported_image(p)]
        else:raise ValueError('请选择原图目录、解压工作区或 ZIP')
        # A split screenshot is the physical page used by the new OCR run.
        # Prefer the active page-state list only for processed-page projects;
        # preserve its right-to-left order rather than sorting by filename.
        active=None
        if self.z:
            states=[n for n in self.z.namelist() if n.endswith('pages/state.json') and '__MACOSX' not in n]
            if len(states)==1:
                state=json.loads(self.z.read(states[0])); prefix=states[0][:-len('pages/state.json')]
                paths=state.get('page_images',[])
                if paths:
                    active=[prefix+str(p) for p in paths]
                    if not all(not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts and p in names for p in active):raise ValueError('活动页面状态含缺失或不安全的原图路径')
        elif (self.path/'pages'/'state.json').is_file():
            paths=read(self.path/'pages'/'state.json').get('page_images',[])
            if paths:
                self.root=self.path
                active=[str(p) for p in paths]
                if not all(not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts and (self.root/p).resolve().is_relative_to(self.root.resolve()) and (self.root/p).is_file() for p in active):raise ValueError('活动页面状态含缺失或不安全的原图路径')
        if active is not None:
            self.names=[n for n in active if supported_image(n)]
            if len({PurePosixPath(n).name for n in self.names})!=len(self.names):raise ValueError('存在重复活动页文件名')
            self.active_processed=True
            self.active_names={PurePosixPath(n).name for n in self.names}
            return self
        self.active_processed=False
        txt=[n for n in self.names if PurePosixPath(n).name.endswith('_txt.png')]
        if txt:self.names=txt
        self.names=sorted(self.names,key=lambda n:[(0,int(x)) if x.isdigit() else (1,x.lower()) for x in re.split(r'(\d+)',PurePosixPath(n).name)])
        if len({PurePosixPath(n).name for n in self.names})!=len(self.names):raise ValueError('存在重复原图文件名，请指定单卷目录')
        return self
    def __exit__(self,*args):
        if self.z:self.z.close()
    def bytes(self,n):return self.z.read(n) if self.z else (self.root/n).read_bytes()
    def page(self,n):
        with Image.open(io.BytesIO(self.bytes(n))) as im:return np.asarray(im.convert('L')).copy()
    def history(self):
        # Snapshot format used by the existing ProjectWorkspaceManager. Fail closed.
        try:
            if self.z:
                hits=[n for n in self.z.namelist() if n.endswith('artifacts/ocr/multi/latest.json')]
                if len(hits)!=1:return [],'no unique multi-OCR snapshot'
                latest=hits[0];prefix=latest[:-len('artifacts/ocr/multi/latest.json')];v=json.loads(self.z.read(latest));ref=v['payload_ref']['path'].removeprefix('project://');raw=self.z.read(prefix+ref)
            else:
                latest=self.path/'artifacts/ocr/multi/latest.json'
                if not latest.exists():return [],'no multi-OCR snapshot'
                v=read(latest);ref=v['payload_ref']['path'].removeprefix('project://');p=(self.path/ref).resolve()
                if not p.is_relative_to(self.path.resolve()):raise ValueError('invalid snapshot path')
                raw=p.read_bytes()
            if raw[:2]==b'\x1f\x8b':raw=gzip.decompress(raw)
            snap=json.loads(raw);models=[]
            if getattr(self,'active_processed',False):
                active_names=self.active_names
                for doc in snap['documents']:
                    doc_names={PurePosixPath(str(p.get('image_path','')).replace('\\','/')).name for p in doc.get('pages',[]) if p.get('image_path')}
                    if not doc_names or not doc_names <= active_names:
                        return [],'旧 OCR 页面与当前活动页不一致，请重新 OCR'
            for doc in snap['documents']:
                texts=collections.defaultdict(set);flags=collections.defaultdict(set);geo={}
                for block in doc['blocks']:
                    md=block.get('metadata') or {};ids=md.get('source_column_ids',[]);ts=md.get('source_column_texts',[]);fs=md.get('source_column_consensus_seed_flags',[])
                    for reg in md.get('ocr_review_regions',[]):
                        if 'column_geometry' in reg and 'column_id' in reg:
                            k=reg['column_id'];box=reg['column_geometry'];fn=PurePosixPath(doc['pages'][reg['page']-1]['image_path'].replace('\\','/')).name;geo[k]=(fn,box['left'],box['right'],box['top'],box['bottom'])
                    if len(ids)==len(ts):
                        for i,(k,t) in enumerate(zip(ids,ts)):
                            texts[k].add(t);flags[k].add(fs[i] if i<len(fs) else None)
                models.append({'engine':doc.get('metadata',{}).get('source_engine','unknown'),'rows':[{'id':k,'text':next(iter(t)),'geo':geo[k],'independent':flags[k]=={False}} for k,t in texts.items() if len(t)==1 and k in geo]})
            return models,'loaded'
        except Exception as e:return [],'history unavailable: '+str(e)

def verify_source_hashes(project, hashes):
    """Resolve evidence against the same active page list used during scanning."""
    if not isinstance(hashes,dict) or not hashes:raise ValueError('旧版任务没有原图指纹，请重新扫描')
    with Source(project) as source:
        names={PurePosixPath(n).name:n for n in source.names}
        if any(name not in names or sha(source.bytes(names[name]))!=expected for name,expected in hashes.items()):
            raise ValueError('核字任务的活动页面已变更，请重新扫描')

def norm(s):return re.sub(r'\s+','',s).translate({i:i-0xfee0 for i in range(0xff01,0xff5f)}).translate(str.maketrans({'─':'―','—':'―','−':'―','–':'―'}))

def scan_book(source,bank_path,out_dir,*,first=None,last=None,progress=None,binding=None,page_names=None):
    bank=load_bank(bank_path)
    if bank.get('managed') and (not binding or binding.get('series_id')!=bank['series_id']):raise ValueError('此字库由工作区系列管理，请通过系列入口操作')
    scanner=NativeGlyphScanner(bank['entries']);out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    known={ident(r):r['reference'] for r in bank['entries']};unknown={}; pages=[];skipped=[]; disagreements=[];audit_count=0;total=0;direct=0;gaps=[];layout=[];residual_hits=[];verified=0;source_hashes={};variants=VariantReview();coverage_proposals=[]
    with Source(source) as src:
        if page_names is not None:
            selected=set(page_names)
            available={PurePosixPath(n).name for n in src.names}
            if not selected or not selected <= available:raise ValueError("正文页范围包含缺失或不支持的原图")
            src.names=[n for n in src.names if PurePosixPath(n).name in selected]
        models,history_status=src.history(); indexed=[]
        for model in models:
            d=collections.defaultdict(list)
            for r in model['rows']:d[r['geo'][0]].append(r)
            indexed.append((model['engine'],d))
        for i,n in enumerate(src.names):
            name=PurePosixPath(n).name;m=re.match(r'\d+',name);pn=int(m.group()) if m else (int(re.search(r"\d+",name).group()) if re.search(r"\d+",name) else i+1)
            if first is not None and pn<first or last is not None and pn>last:continue
            raw_image=src.bytes(n);source_hashes[name]=sha(raw_image)
            with Image.open(io.BytesIO(raw_image)) as im:a=np.asarray(im.convert('L')).copy()
            rows=next((d.get(name,[]) for _,d in indexed if d.get(name)),[])
            boxes=boxes_from_history(rows,a.shape)
            if boxes:
                proposals=uncovered(a,boxes)
                if proposals:coverage_proposals.append({"file":name,"boxes":proposals,"status":"unconfirmed"})
            recovered=recover_single_ink_column(a,boxes)
            if recovered is None:recovered=recover_narrow_columns(a,boxes)
            if recovered is not None:
                if not recovered:
                    skipped.append({'file':name,'reason':'异常窄列，无法安全定位正文；需人工确认'});continue
                coverage_proposals.append({'file':name,'boxes':[[l,t,r,b] for l,r,t,b in recovered],'status':'unconfirmed_narrow_recovery'})
                boxes=recovered
            try:
                if recovered is None and is_legacy(a,boxes):res=scanner.scan_page(a)
                elif boxes:res=scan_adaptive(a,scanner,boxes)
                else:skipped.append({'file':name,'reason':f'unsupported native size {a.shape}: requires OCR column geometry'});continue
            except ValueError as e:
                skipped.append({'file':name,'reason':str(e)});continue
            if recovered is not None:
                for c in res['cols']:
                    c['geometry_recovered_unconfirmed']=True
                    c['uncertain_boundaries']=list(c.get('uncertain_boundaries',[])) or [-1]
            cols=[];unassigned=(a<255)
            if not res['cols']:skipped.append({'file':name,'reason':'no detected columns'});continue
            for ci,c in enumerate(res['cols']):
                gs=c['g'];audit_count+=len(c['ruby_guard']);text=''.join(g[4] or '□' for g in gs);cx=sum(c['x'])/2;hist=[]
                for engine,d in indexed:
                    candidates=sorted(d.get(name,[]),key=lambda r:abs(sum(r['geo'][1:3])/2-cx))
                    if candidates and abs(sum(candidates[0]['geo'][1:3])/2-cx)<30:
                        r=candidates[0];hist.append({'engine':engine,'text':r['text'],'independent':r['independent']})
                if any(norm(h['text'])!=norm(text) for h in hist if h['independent']):disagreements.append({'file':name,'column':ci,'native':text,'history':hist})
                positions=[j for j,g in enumerate(gs) for _ in norm(g[4] or '□')]; votes=collections.defaultdict(list)
                for h in hist:
                    if not h['independent']:continue
                    t=norm(h['text'])
                    if res.get('adaptive'):
                        if len(t)==len(positions) and not c.get('uncertain_boundaries'):
                            for x,ch in enumerate(t):
                                if gs[positions[x]][4] is None:votes[positions[x]].append({'engine':h['engine'],'candidate':ch})
                        continue
                    for op in Levenshtein.opcodes(norm(text),t):
                        if op.tag=='replace' and op.src_end-op.src_start==op.dest_end-op.dest_start:
                            for x,y in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)):
                                if x<len(positions) and gs[positions[x]][4] is None:votes[positions[x]].append({'engine':h['engine'],'candidate':t[y]})
                for j,g in enumerate(gs):
                    total+=1
                    x0,y0,x1,y1=g[:4];q=a[y0:y1,x0:x1];b=q.tobytes()
                    if sha(b)!=g[5] or int((q<255).sum())!=g[6]:raise ValueError('source pixel mismatch')
                    verified+=1;unassigned[y0:y1,x0:x1]=False
                    if j and (49 if not res.get('adaptive') else .95*res['pitch'])<=y0-gs[j-1][3]<=(100 if not res.get('adaptive') else 2.2*res['pitch']):gaps.append({'file':name,'column':ci,'prev':gs[j-1][:4],'next':g[:4],'gap':y0-gs[j-1][3],'context':''.join(v[4] or '□' for v in gs[max(0,j-4):j+5])})
                    if g[4] is not None:direct+=1;continue
                    loc={'file':name,'column':ci,'box':g[:4],'context':''.join(v[4] or '□' for v in gs[max(0,j-8):j+9]),'history':hist,'independent_candidates':votes[j]}
                    if res.get('adaptive'):
                        ctx=[max(0,c['x'][0]-8),max(0,y0-100),min(a.shape[1],c['x'][1]+8),min(a.shape[0],y1+100)]
                        variants.add(q,a,name,ci,g[:4],ctx,loc,votes[j],bool(c.get('uncertain_boundaries')))
                        continue
                    r={'hash':g[5],'width':x1-x0,'height':y1-y0,'gray_base64':base64.b64encode(b).decode()};k=ident(r)
                    if k not in unknown:
                        # Only the relevant column neighbourhood, never a full-page upload.
                        l=max(0,c['x'][0]-8);right=min(a.shape[1],c['x'][1]+8);top=max(0,y0-100);bottom=min(a.shape[0],y1+100);buf=io.BytesIO();Image.fromarray(a[top:bottom,l:right]).save(buf,format='PNG')
                        unknown[k]={**r,'id':k,'count':0,'examples':[],'context_png_base64':base64.b64encode(buf.getvalue()).decode(),'context_box':[l,top,right,bottom],'candidate_counts':{},'independent_agreement_counts':{},'geometry_uncertain_count':0}
                    u=unknown[k];u['count']+=1
                    if c.get('uncertain_boundaries'):u['geometry_uncertain_count']+=1
                    vset={v['candidate'] for v in votes[j]}
                    for v in vset:u['candidate_counts'][v]=u['candidate_counts'].get(v,0)+1
                    if len({v['engine'] for v in votes[j]})>=2 and len(vset)==1:
                        v=next(iter(vset));u['independent_agreement_counts'][v]=u['independent_agreement_counts'].get(v,0)+1
                    if len(u['examples'])<3:u['examples'].append(loc)
                cols.append(c)
            # Residual ink is diagnostic: it includes Ruby and margins, not necessarily missed body text.
            _,_,components,_=cv2.connectedComponentsWithStats(unassigned.astype(np.uint8),connectivity=8)
            large=[]
            for x,y,w,h,area in components[1:]:
                x,y,w,h,area=map(int,(x,y,w,h,area))
                if area>=20 and (w>=18 or h>=22):large.append([x,y,x+w,y+h,area])
                if h not in scanner.heights:continue
                q=a[y:y+h,x:x+w];v=scanner.bank.get((h,w,hashlib.sha256(q.tobytes()).digest()))
                if v and int((q<255).sum())==area:residual_hits.append({'file':name,'box':[x,y,x+w,y+h],'label':v[0],'hash':v[1],'pixels':area})
            layout.append({'file':name,'unassigned_ink':int(unassigned.sum()),'components':len(components)-1,'large_components':large})
            pages.append({'file':name,'cols':cols,'size':[int(a.shape[1]),int(a.shape[0])],'layout_profile':'adaptive-history-grid' if res.get('adaptive') else 'legacy-native','pitch':res['pitch']})
            if progress:progress(i+1,len(src.names),name)
    if not pages:raise ValueError('没有符合当前版面配置的页面')
    vitems=variants.items();vsummary=variants.summary()
    # Mixed layout collections must not produce duplicate task IDs. Prefer the
    # adaptive representative and retain the original exact scan for audit.
    combined={r['id']:r for r in unknown.values()};combined.update({r['id']:r for r in vitems})
    items=sorted(combined.values(),key=lambda r:(-r.get('group_count',r['count']),r['id']));task={'schema':SCHEMA,'profile':PROFILE,'bank_sha256':sha(json.dumps(bank,ensure_ascii=False,separators=(',',':')).encode()),'items':items,'binding':binding,'source_hashes':source_hashes,'scan_sha256':sha(json.dumps(pages,ensure_ascii=False,separators=(',',':')).encode())}
    if vitems:
        dump(out/'adaptive_variant_members.json',variants.members)
        task['variant_review']=vsummary
    else:(out/'adaptive_variant_members.json').unlink(missing_ok=True)
    task['task_id']=sha(json.dumps(task,ensure_ascii=False,separators=(',',':')).encode())
    dump(out/'uncovered_columns.json',coverage_proposals);dump(out/'scan.json',pages);dump(out/'glyph_task.json',task);dump(out/'ocr_differences.json',disagreements);dump(out/'gap_candidates.json',gaps);dump(out/'layout_audit.json',{'pages':layout,'residual_exact_candidates':residual_hits});dump(out/'local_session.json',{'source':str(Path(source).resolve()),'bank':str(Path(bank_path).resolve()),'first':first,'last':last,'page_names':list(page_names) if page_names is not None else None})
    stats={'pages':len(pages),'columns':sum(len(p['cols']) for p in pages),'regions':total,'matched':direct,'unknown_positions':total-direct,'unknown_shapes':len(set(unknown)|set(variants.exact)),'review_items':len(items),'variant_review':vsummary,'ruby_actions':audit_count,'history_status':history_status,'independent_difference_columns':len(disagreements),'skipped':skipped,'profile':'adaptive-history-grid-v1' if any(p['layout_profile']=='adaptive-history-grid' for p in pages) else PROFILE,'scope':{'first':first,'last':last},'bank_size':len(known),'pixel_verified':verified,'gap_candidates':len(gaps),'residual_exact_candidates':len(residual_hits),'source_hashes':source_hashes,'adaptive_pages':sum(p['layout_profile']=='adaptive-history-grid' for p in pages),'uncertain_boundaries':sum(len(c.get('uncertain_boundaries',[])) for p in pages for c in p['cols'])}
    stats['uncovered_column_proposals']=sum(len(x['boxes']) for x in coverage_proposals);stats['pages_with_uncovered_proposals']=len(coverage_proposals)
    dump(out/'report.json',stats); export_text(out,pages);return stats

def export_text(out,pages):
    out=Path(out)
    with (out/'正文_草稿.txt').open('w',encoding='utf-8') as f:
        for p in pages:
            f.write(''.join(''.join(g[4] or '□' for g in c['g'])+'\n' for c in p['cols'])+'\n')
    # no auto-publish; page scope, layout, missing ink still require review

def export_packet(out_dir,zip_path,*,start=0,count=None):
    out=Path(out_dir);task=read(out/'glyph_task.json');all_items=task['items']
    if start<0 or start>len(all_items) or count is not None and count<1:raise ValueError('无效核字批次范围')
    items=all_items[start:] if count is None else all_items[start:start+count]
    subset=start!=0 or len(items)!=len(all_items)
    target=Path(zip_path);target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        if subset:
            z.writestr('review_subset.json',json.dumps({'task_id':task['task_id'],'total_review_items':len(all_items),'start':start,'items':items},ensure_ascii=False,separators=(',',':')))
        else:z.writestr('glyph_task.json',json.dumps(task,ensure_ascii=False,separators=(',',':')))
        z.writestr('decisions_template.json',json.dumps({'task_id':task['task_id'],'decisions':[]},ensure_ascii=False,indent=2))
        z.writestr('README.txt','上下文 PNG 见 context/，编号与印章表对应。若存在 review_subset.json 则本包是分批候选，所有批次结果需在本地合并确认后保存；task_id 对应完整本地任务。逐张检查墨迹，参考实际尺寸和上下文。不要改动 task_id 或 id。只返回 decisions.json：{"task_id":"...","decisions":[{"id":"...","reference":"字","approved":true}]}。仅确认完整印章；残片、Ruby、错误分割或不确定者跳过。candidate_counts 与 independent_agreement_counts 是候选证据而非已核准标签；geometry_uncertain_count 大于0时须额外核查原图切分。带 group_policy=representative_only 的条目为辅助分组，只核准代表指纹，绝不能自动确认其余变体。返回不代表自动入库；本地用户确认后才能应用。')
        for start in range(0,len(items),48):
            group=items[start:start+48];im=Image.new('RGB',(960,((len(group)+7)//8)*112),'white');d=ImageDraw.Draw(im)
            index=[]
            for j,r in enumerate(group):
                b=validate_entry(r,approved=False);
                if r.get('context_png_base64'):z.writestr(f'context/{start+j:05}.png',base64.b64decode(r['context_png_base64']))
                for vi,ex in enumerate(r.get('variant_examples',[])):
                    tmp=io.BytesIO();Image.frombytes('L',(ex['width'],ex['height']),base64.b64decode(ex['gray_base64'])).save(tmp,format='PNG');z.writestr(f'variants/{start+j:05}_{vi}.png',tmp.getvalue())
                g=Image.frombytes('L',(r['width'],r['height']),b);g=g.resize((g.width*3,g.height*3),Image.Resampling.NEAREST);g.thumbnail((114,80));x=j%8*120;y=j//8*112;im.paste(g,(x+(120-g.width)//2,y+24));d.text((x+2,y+3),f"{start+j} x{r['count']} {r['width']}x{r['height']}",fill='black');index.append({'index':start+j,'id':r['id']})
            buf=io.BytesIO();im.save(buf,format='PNG');z.writestr(f'sheet_{start//48:03}.png',buf.getvalue());z.writestr(f'sheet_{start//48:03}.json',json.dumps(index,ensure_ascii=False))
    return len(items)

def apply_decisions(bank_path,out_dir,decisions,*,confirm=False,binding=None):
    if not confirm:raise ValueError('必须明确确认候选标签后才能写入永久字库')
    task=read(Path(out_dir)/'glyph_task.json');t=task.copy();tid=t.pop('task_id');
    if sha(json.dumps(t,ensure_ascii=False,separators=(',',':')).encode())!=tid:raise ValueError('task fingerprint mismatch')
    decisions=read(decisions) if isinstance(decisions,(str,Path)) else decisions
    if decisions.get('task_id')!=tid:raise ValueError('decision task mismatch')
    items={r['id']:r for r in task['items']};added={}
    for d in decisions['decisions']:
        if d.get('approved') is not True:continue
        k=d['id'];r=items.get(k)
        if not r or k!=ident(r):raise ValueError('unknown or invalid fingerprint')
        entry={a:r[a] for a in ('hash','width','height','gray_base64')};entry.update(reference=d['reference'],source='explicit-review:'+tid)
        if r.get('group_policy')=='representative_only':entry['review_scope']='representative_only'
        validate_entry(entry)
        if k in added and added[k]['reference']!=entry['reference']:raise ValueError('conflicting decisions')
        added[k]=entry
    with bank_lock(bank_path):
        bank=load_bank(bank_path)
        if bank.get('managed') and (not binding or binding.get('series_id')!=bank['series_id'] or task.get('binding')!=binding):raise ValueError('此字库由工作区系列管理，请通过系列入口操作')
        existing={ident(r):r for r in bank['entries']}
        # A review packet is series-specific and may not be imported into another bank.
        if sha(json.dumps(bank,ensure_ascii=False,separators=(',',':')).encode())!=task['bank_sha256']:raise ValueError('字库版本已改变，请重新扫描/导出待核准印章')
        for k,r in added.items():
            if k in existing and existing[k]['reference']!=r['reference']:raise ValueError('refusing to overwrite confirmed fingerprint')
        new=[r for k,r in added.items() if k not in existing];
        if new:
            backup=Path(bank_path).with_name(Path(bank_path).stem+'.history')/(task['bank_sha256']+'.json');dump(backup,bank);bank['entries'].extend(new);dump(bank_path,bank)
    return {'added':len(new),'bank_size':len(bank['entries']),'rescan_required':True}

def export_reader(out_dir):
    """Self-contained local vertical reader. Character click uses clipboard where available."""
    out=Path(out_dir);pages=read(out/'scan.json');payload=json.dumps(pages,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html='''<!DOCTYPE html><meta charset="utf-8"><title>Native Glyph 竖排草稿</title><style>body{font:16px system-ui;margin:20px;background:#f0f2f5;color:#222}header{position:sticky;top:0;background:#f0f2f5;padding:10px;z-index:1}button,input,select{font:inherit;padding:6px;margin:3px}#paper{background:white;margin:auto;padding:24px;position:relative;width:600px;height:800px;box-shadow:0 1px 8px #aaa}#paper button{position:absolute;margin:0;padding:0;border:0;background:none;font:22px serif;writing-mode:vertical-rl;line-height:1;white-space:nowrap;cursor:pointer}#paper button:hover,#paper button.hit{background:#d6e9ff}#paper button.unknown{color:#c44}#info{white-space:pre-wrap}textarea{width:98%;height:120px}</style><header><b>原生活字 · 竖排草稿（未校勘）</b> <button id="prev">上一页</button><select id="pg"></select><button id="next">下一页</button><input id="query" placeholder="搜索同字"><button id="find">搜索</button><button id="copyPage">复制本页</button><span id="status"></span><div id="info"></div></header><main id="paper"></main><textarea id="copybox" readonly placeholder="选中字或复制的文本；若浏览器禁止剪贴板，可在这里手动复制。"></textarea><script>const pages=__DATA__;let cur=0,query='';const $=id=>document.getElementById(id);for(let i=0;i<pages.length;i++){$('pg').add(new Option(pages[i].file,i))}function copy(t){$('copybox').value=t;$('copybox').select();try{if(navigator.clipboard)navigator.clipboard.writeText(t).catch(()=>{});else document.execCommand('copy')}catch(e){}}function show(){let p=pages[cur];$('pg').value=cur;$('paper').replaceChildren();let size=p.size||[1200,1600];$('paper').style.width=(size[0]/2)+'px';$('paper').style.height=(size[1]/2)+'px';for(const c of p.cols)for(const g of c.g){let b=document.createElement('button');b.textContent=g[4]||'□';b.style.left=(g[0]/2)+'px';b.style.top=(g[1]/2)+'px';b.style.fontSize=Math.min(24,Math.max(14,(g[3]-g[1])/2))+'px';b.className=(g[4]?'':'unknown')+(query&&g[4]===query?' hit':'');b.onclick=()=>{copy(g[4]||'□');$('info').textContent=p.file+' | '+g.slice(0,4).join(',')+' | '+g[5]};$('paper').append(b)}$('status').textContent=(cur+1)+' / '+pages.length} $('prev').onclick=()=>{cur=Math.max(0,cur-1);show()};$('next').onclick=()=>{cur=Math.min(pages.length-1,cur+1);show()};$('pg').onchange=()=>{cur=+$('pg').value;show()};$('find').onclick=()=>{query=$('query').value;let ix=pages.findIndex(p=>p.cols.some(c=>c.g.some(g=>g[4]===query)));if(ix>=0)cur=ix;show();$('info').textContent='全书匹配区间：'+pages.reduce((n,p)=>n+p.cols.reduce((m,c)=>m+c.g.filter(g=>g[4]===query).length,0),0)};$('copyPage').onclick=()=>copy(pages[cur].cols.map(c=>c.g.map(g=>g[4]||'□').join('')).join('\\n'));show()</script>'''.replace('__DATA__',payload)
    path=out/'竖排阅览.html';path.write_text(html,encoding='utf-8');return path
