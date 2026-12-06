"""Conservative Native Glyph -> reviewed UnifiedDocument -> EPUB bridge.
No network, no Ruby recognition. Review is mandatory; no text is changed by scanning.
"""
from __future__ import annotations
import bisect, copy, hashlib, io, json, re, zipfile, tempfile, os
from pathlib import Path
from PIL import Image
from rapidfuzz.distance import Levenshtein
from core.native_glyph_workspace import read,dump,sha,norm,export_packet,bank_lock,Source,verify_source_hashes,supported_image
from core.native_glyph_series import GlyphSeries
from core.project_workspace import ProjectWorkspaceManager
from models.document import UnifiedDocument, Block, BlockType, TocEntry

TEXT={'paragraph','dialogue','chapter','section'}
SCHEMA='native-glyph-publication-v1'

def digest(o):return sha(json.dumps(o,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode())
def filehash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def basename(s):return str(s).replace('\\','/').rsplit('/',1)[-1]
def plain(s):return re.sub(r'\s+','',s)

def _manager(g,project):
    p,_=g.project(project);m=ProjectWorkspaceManager(g.workspace);m.open_project(p);return m

def _source_doc(m):
    result=m.load_current_stage_document()
    if not result:raise ValueError('请先完成 OCR 并保存当前融合正文')
    stage,doc=result
    if doc.get('metadata',{}).get('ocr_mode','ja_vertical')!='ja_vertical':raise ValueError('当前仅支持日文竖排正文')
    return stage,doc

def body_pages(doc):
    rows=[(int(p['page_no']),basename(p['image_path'])) for p in doc['pages'] if p['page_type']=='paragraph']
    if not rows or len(set(n for _,n in rows))!=len(rows):raise ValueError('正文页范围为空或文件名重复')
    if any(not supported_image(n) for _,n in rows):raise ValueError('原生扫描支持 PNG、JPG、JPEG、WebP 正文页')
    return rows

def auto_collect(workspace,project,document=None,*,expected_lineage=None):
    """Only called after completed OCR snapshot; disabled/unjoined is a no-op.
    Explicit scope from OCR classification, never filename range guesses.
    """
    g=GlyphSeries(workspace)
    try:p,bank,out,b=g.context(project)
    except ValueError as e:
        result={'status':'skipped','reason':str(e)}
        try:
            p,_=g.project(project);out=p/'artifacts'/'native_glyph'
            if out.resolve()==out:dump(out/'auto_collect.json',result)
        except (ValueError,OSError):pass
        return result
    m=_manager(g,p)
    if expected_lineage is not None and m.current_page_lineage_hash()!=expected_lineage:
        return {'status':'skipped','reason':'页面已变更'}
    doc=document if document is not None else _source_doc(m)[1]
    if doc.get('metadata',{}).get('ocr_mode','ja_vertical')!='ja_vertical':return {'status':'skipped','reason':'非日文竖排'}
    try:
        names=[n for _,n in body_pages(doc)]
        result=g.scan(p,expected_binding=b,page_names=names)
    except Exception as exc:
        # Surface failed retries in series management; do not present a stale
        # successful report as the latest collection status.
        dump(out/'auto_collect.json',{'status':'error','reason':str(exc)})
        raise
    result['status']='collected';dump(out/'auto_collect.json',result);return result

def _boundaries(a,b):
    """Map all old plain boundaries monotonically to new; insertion at a boundary
    belongs to the following block, except trailing insertions. Never reorder.
    """
    mapping=[None]*(len(a)+1)
    for op in Levenshtein.opcodes(norm(a),norm(b)):
        i,j,k,l=op.src_start,op.src_end,op.dest_start,op.dest_end
        if i==j:
            if mapping[i] is None:mapping[i]=k
            continue
        for t in range(i,j+1):
            if mapping[t] is None:mapping[t]=k+((t-i)*(l-k))//(j-i)
    mapping[0]=0;mapping[-1]=len(b)
    if any(x is None for x in mapping):raise ValueError('无法完整映射正文边界')
    return mapping

def _restore_ws(old,new):
    if not new:return ''
    a=plain(old);mp=_boundaries(a,new);inserts={};i=0
    for c in old:
        if c.isspace():inserts.setdefault(mp[i],[]).append(c)
        else:i+=1
    return ''.join(''.join(inserts.get(j,[]))+(new[j] if j<len(new) else '') for j in range(len(new)+1))

def _scan_stream(pages,pgno):
    chars=[];positions=[];heads=[]
    for p in pages:
        for ci,c in enumerate(p['cols']):
            start=len(chars);gs=c['g'];text=''.join(g[4] or '□' for g in gs)
            for g in gs:
                for ch in g[4] or '□':chars.append(ch);positions.append({'file':p['file'],'column':ci,'box':g[:4]})
            # Isolated numeric title in the validated novel layout. A suggestion,
            # not an automatic chapter classification: requires explicit review.
            if re.fullmatch(r'[0-9０-９]{1,3}',text) and 185<=gs[0][1]<=245 and gs[-1][3]<=275:
                heads.append((start,len(chars),pgno[p['file']]))
    return ''.join(chars),positions,heads

def _build_rows(doc,pages):
    pgno={n:p for p,n in body_pages(doc)};expected=set(pgno)
    if len(pages)!=len(expected) or {p['file'] for p in pages}!=expected:raise ValueError('扫描正文页与工作区分类不一致，禁止全文写回；请重新执行自动范围扫描')
    # Preserve image boundaries. No text is permitted to migrate across an image.
    blocks=doc['blocks'];runs=[];cur=[];lo=0
    for i,b in enumerate(blocks):
        if b['type'] in TEXT and not b.get('metadata',{}).get('consumed'):
            if b.get('text'):cur.append(i)
        elif b['type']=='image_ref':
            hi=int(b['page'])
            if cur:runs.append((cur,lo,hi));cur=[]
            lo=hi
        elif b.get('text') and not b.get('metadata',{}).get('consumed'):
            raise ValueError('存在非标准正文块，需先人工处理：'+b['type'])
    if cur:runs.append((cur,lo,10**9))
    pages=sorted(pages,key=lambda p:pgno[p['file']])
    seen=set();rows=[];totals={'native_chars':0,'base_chars':0,'native_heading_candidates':0}
    for ids,lo,hi in runs:
        pp=[p for p in pages if lo<pgno[p['file']]<hi];seen.update(p['file'] for p in pp)
        new,loc,heads=_scan_stream(pp,pgno);old=''.join(plain(blocks[i]['text']) for i in ids)
        if not new or not old or Levenshtein.normalized_similarity(norm(old),norm(new))<0.90:raise ValueError('插图间正文对齐置信不足，禁止自动写回')
        mp=_boundaries(old,new);cursor=0;totals['native_chars']+=len(new);totals['base_chars']+=len(old);totals['native_heading_candidates']+=len(heads)
        used_heads=set()
        for ix in ids:
            block=blocks[ix];before=block['text'];a,b=mp[cursor],mp[cursor+len(plain(before))];cursor+=len(plain(before));raw=new[a:b]
            hs=[(s,e,p) for s,e,p in heads if a<=s<e<=b]
            # A chapter crossing a prior block boundary is not guessed.
            if any(s<b and e>a and not(a<=s<e<=b) for s,e,p in heads):raise ValueError('章节候选跨段落边界，需人工拆分后再校勘')
            parts=[];j=a
            kind=block['type'] if block['type']!='chapter' else 'paragraph'
            def append_text(t,start):
                if t:parts.append({'text':t,'type':kind,'page':pgno[loc[start]['file']]})
            for s,e,p in hs:
                append_text(new[j:s],j);parts.append({'text':new[s:e],'type':'chapter','page':p});j=e;used_heads.add((s,e,p))
            append_text(new[j:b],j)
            if len(parts)==1:
                if parts[0]['type']==block['type'] and norm(before)==norm(raw):parts[0]['text']=before
                else:parts[0]['text']=_restore_ws(before,parts[0]['text'])
            elif parts:
                # Preserve leading indentation on the first body fragment only.
                indent=re.match(r'^\s*',before).group()
                if parts[0]['type']!='chapter':parts[0]['text']=indent+parts[0]['text']
            if len(parts)==1 and parts[0]['text']==before and parts[0]['type']==block['type']:continue
            ev=[]
            for op in Levenshtein.opcodes(norm(plain(before)),norm(raw)):
                if op.tag=='equal':continue
                x=max(a,a+op.dest_start-2);y=min(b,a+op.dest_end+2)
                ev.extend(loc[x:y] or loc[max(0,a-1):min(len(loc),a+1)])
            if not ev:ev=loc[a:min(b,a+8)]
            if not ev:ev=loc[max(0,a-1):min(len(loc),a+1)]
            evidence={}
            for e in ev:
                key=(e['file'],e['column']);box=e['box'];q=evidence.setdefault(key,list(box));q[:]=[min(q[0],box[0]),min(q[1],box[1]),max(q[2],box[2]),max(q[3],box[3])]
            row={'block_index':ix,'block_id':block['id'],'before':before,'before_type':block['type'],'parts':parts,'evidence':[{'file':f,'column':c,'box':v} for (f,c),v in evidence.items()]}
            row['id']=digest(row);rows.append(row)
        if set(heads)!=used_heads:raise ValueError('章节候选未完整映射')
    if seen!=expected:raise ValueError('存在未映射正文页或插图锚点冲突')
    return rows,totals

def prepare(g,project):
    bank,out,task,b=g.task_context(project);m=_manager(g,project);stage,doc=_source_doc(m)
    if task['items']:raise ValueError('先完成未知印章核准并重扫，再生成全文校勘任务')
    if task.get('scan_sha256')!=filehash(out/'scan.json'):raise ValueError('扫描结果与任务指纹不一致，请重新扫描')
    pages=read(out/'scan.json');report=read(out/'report.json')
    if report.get('adaptive_pages'):raise ValueError('自适应版面暂仅支持字形收集和核准；未完成独立漏列/结构验收，禁止自动出版写回')
    if report['skipped'] or report['unknown_positions'] or report['pixel_verified']!=report['regions']:raise ValueError('仍有跳过页面、未知墨迹或像素复验失败')
    hashes=task.get('source_hashes')
    if not hashes or set(hashes)!={p['file'] for p in pages} or report.get('source_hashes')!=hashes:raise ValueError('扫描后原图已变更或旧版任务没有原图指纹，请重新扫描')
    verify_source_hashes(project,hashes)
    task_copy=task.copy();tid=task_copy.pop('task_id')
    if sha(json.dumps(task_copy,ensure_ascii=False,separators=(',',':')).encode())!=tid:raise ValueError('字形任务指纹无效')
    rows,totals=_build_rows(doc,pages)
    gaps=read(out/'gap_candidates.json');residual=read(out/'layout_audit.json')['residual_exact_candidates']
    audits=[]
    for kind,items in [('gap',gaps),('residual',residual)]:
        for item in items:
            row={'kind':kind,**item};row['id']=digest(row);audits.append(row)
    plan={'schema':SCHEMA,'binding':b,'stage':stage,'stage_digest':digest(doc),'scan_digest':filehash(out/'scan.json'),'glyph_task_id':task['task_id'],'page_lineage':m.current_page_lineage_hash(),'source_hashes':hashes,'rows':rows,'audits':audits,'totals':totals}
    plan['task_id']=digest(plan);dump(out/'publication_task.json',plan);return plan

def export_publication(g,project,target):
    plan=prepare(g,project);_,out,_,_=g.task_context(project);target=Path(target).resolve();target.parent.mkdir(parents=True,exist_ok=True)
    if target.suffix.lower()!='.zip' or target.exists() or target.is_relative_to(g.root.resolve()) or target.is_relative_to(Path(project).resolve()/'source'):raise ValueError('请选择新的 ZIP 导出位置，不允许覆盖字库或原图')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('publication_task.json',json.dumps(plan,ensure_ascii=False,indent=2))
        z.writestr('decisions_template.json',json.dumps({'task_id':plan['task_id'],'decisions':[],'audits':[]},ensure_ascii=False,indent=2))
        z.writestr('README.txt','逐条查看 before、parts、原图证据。只返回 JSON：task_id, decisions:[{id,action:"accept"|"keep"|"replace",text:仅单段replace时填写}], audits:[{id,action:"clear"|"insert",text:仅异常空白的标点补全时填写}]。accept 接受明确列出的文字和结构变化，keep 保留原文；不确定的条目不要提交。异常空白或未归属墨迹不能仅凭字形推定；clear 表示实际核图后确认无需改字；若确需补入缺失引号等标点，使用 gap 的 insert，并明确填写字符；不允许自动猜测。其他需补字的残余墨迹先人工校勘后重建任务。禁止从电子版补写，禁止重新识别 Ruby。没有核准所有条目不能发布。')
        z.write(out/'ocr_differences.json','ocr_differences.json')
        z.write(out/'report.json','scan_report.json')
        cache={}
        def crop(e,path):
            name=e['file'];box=e['box'];im=cache.get(name)
            if im is None:
                with Source(project) as source:
                    names={basename(n):n for n in source.names}
                    with Image.open(io.BytesIO(source.bytes(names[name]))) as src:im=src.convert('L')
                if len(cache)>=8:cache.clear()
                cache[name]=im
            x,y,x1,y1=box;buf=io.BytesIO();im.crop((max(0,x-14),max(0,y-65),min(im.width,x1+14),min(im.height,y1+65))).save(buf,format='PNG');z.writestr(path,buf.getvalue())
        for i,r in enumerate(plan['rows']):
            for j,e in enumerate(r['evidence']):crop(e,f'patch/{i:05}_{j:02}.png')
        for i,r in enumerate(plan['audits']):
            if r['kind']=='gap':
                a,b=r['prev'],r['next'];box=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
            else:box=r['box']
            crop({'file':r['file'],'box':box},f'audit/{i:05}.png')
    return {'task_id':plan['task_id'],'patches':len(plan['rows']),'audits':len(plan['audits'])}

def _validate_plan(g,project):
    _,out,task,b=g.task_context(project);plan=read(out/'publication_task.json');c=plan.copy();tid=c.pop('task_id')
    if digest(c)!=tid or plan['schema']!=SCHEMA or b!=plan['binding'] or task['task_id']!=plan['glyph_task_id'] or filehash(out/'scan.json')!=plan['scan_digest']:raise ValueError('校勘任务或字库已变更')
    m=_manager(g,project);stage,doc=_source_doc(m)
    if stage!=plan['stage'] or digest(doc)!=plan['stage_digest'] or m.current_page_lineage_hash()!=plan['page_lineage']:raise ValueError('原融合正文或页面已修改，请重新导出任务')
    verify_source_hashes(project,plan['source_hashes'])
    return m,doc,plan,out

def _decisions(items,provided,actions):
    valid={r['id']:r for r in items};result={}
    for d in provided:
        k=d.get('id')
        if k not in valid or k in result or d.get('action') not in actions:raise ValueError('未知、重复或无效的裁决记录')
        result[k]=d
    if len(result)!=len(valid):raise ValueError(f'还有 {len(valid)-len(result)} 条未裁决，禁止发布')
    return result

def _apply_gap_insertions(doc,pages,audits,decisions):
    requested=[r for r in audits if decisions[r['id']]['action']=='insert']
    if not requested:return 0
    names={p['file']:i for i,p in enumerate(pages)}
    native,positions,_=_scan_stream(pages,names)
    locations={}
    for i,e in enumerate(positions):
        k=(e['file'],e['column'],tuple(e['box']));locations.setdefault(k,[]).append(i)
    blocks=[b for b in doc.blocks if b.type.value in TEXT and b.text and not b.metadata.get('consumed')]
    target=''.join(plain(b.text) for b in blocks);normalized=norm(target);starts=[0]
    for b in blocks:starts.append(starts[-1]+len(plain(b.text)))
    edits={}
    for r in requested:
        text=decisions[r['id']].get('text','')
        if r['kind']!='gap' or not isinstance(text,str) or len(text) not in (1,2) or any(c not in '〝〟「」『』“”‘’！？!?、。…―—' for c in text):raise ValueError('异常空白仅允许明确核准的标点补全')
        prev=locations.get((r['file'],r['column'],tuple(r['prev'])));nxt=locations.get((r['file'],r['column'],tuple(r['next'])))
        if not prev or not nxt or prev[-1]+1!=nxt[0]:raise ValueError('空白位置无法安全定位')
        pos=nxt[0];left=norm(native[max(0,pos-18):pos]);right=norm(native[pos:pos+18]);needle=left+right
        if not left or not right or normalized.count(needle)!=1:raise ValueError('空白上下文不唯一或已被修订，禁止猜测插入')
        at=normalized.index(needle)+len(left);idx=bisect.bisect_right(starts,at)-1
        if idx>=len(blocks):raise ValueError('空白在正文边界，需人工处理')
        local=at-starts[idx];b=blocks[idx];nonspace=[i for i,c in enumerate(b.text) if not c.isspace()];offset=nonspace[local] if local<len(nonspace) else len(b.text)
        key=(idx,offset)
        if key in edits:raise ValueError('重复的空白修订')
        edits[key]=text
    for (i,offset),text in sorted(edits.items(),reverse=True):
        b=blocks[i];b.text=b.text[:offset]+text+b.text[offset:];b.modified_by='native_glyph_publication'
    return len(edits)

def apply_publication(g,project,decisions,target,*,confirm=False):
    if not confirm:raise ValueError('必须明确确认全部校勘决策')
    decisions=read(decisions) if isinstance(decisions,(str,Path)) else decisions
    with bank_lock(g.registry):
        m,raw,plan,out=_validate_plan(g,project)
        if decisions.get('task_id')!=plan['task_id']:raise ValueError('校勘任务编号不匹配')
        ds=_decisions(plan['rows'],decisions.get('decisions',[]),{'accept','keep','replace'});ads=_decisions(plan['audits'],decisions.get('audits',[]),{'clear','insert'})
        source=UnifiedDocument.from_dict(copy.deepcopy(raw));result=UnifiedDocument.from_dict(copy.deepcopy(raw));rows={r['block_index']:r for r in plan['rows']};blocks=[];changes=0
        for i,block in enumerate(result.blocks):
            r=rows.get(i);d=ds.get(r['id']) if r else None
            if not d or d['action']=='keep':blocks.append(block);continue
            if block.id!=r['block_id'] or block.text!=r['before']:raise ValueError('原正文块不匹配')
            parts=copy.deepcopy(r['parts'])
            if d['action']=='replace':
                if len(parts)!=1 or not isinstance(d.get('text'),str) or not d['text'].strip() or '□' in d['text'] or len(d['text'])>max(1000,len(r['before'])*3):raise ValueError('自定义正文仅支持单个有效段落')
                parts[0]['text']=d['text']
            primary=next((j for j,part in enumerate(parts) if part['type']==block.type.value),0)
            if not parts and any(b.image_anchor==block.id for b in result.blocks):raise ValueError('删除正文会使插图锚点丢失，请人工修订')
            for j,part in enumerate(parts):
                v=copy.deepcopy(block);v.text=part['text'];v.type=BlockType(part['type']);v.page=int(part['page']);v.page_index=v.page;v.page_number=v.page
                if j!=primary:
                    v.id=sha((block.id+':native:'+str(j)).encode())[:32]
                    v.metadata['formatter_source_block_ids']=list(dict.fromkeys([block.id]+list(v.metadata.get('formatter_source_block_ids') or [])))
                v.modified_by='native_glyph_publication';v.metadata['native_glyph_source_block']=block.id;v.metadata['native_glyph_review_id']=r['id'];blocks.append(v)
            changes+=1
        result.blocks=blocks
        inserted=_apply_gap_insertions(result,read(out/'scan.json'),plan['audits'],ads)
        result.toc=[];chapter=0
        for i,b in enumerate(blocks):
            b.reading_order=i
            if b.type==BlockType.CHAPTER:
                chapter+=1;result.toc.append(TocEntry(b.text.strip(),chapter,i))
            b.chapter_index=chapter
        ruby={'source_pairs':0,'matched_pairs':0,'unmatched_pairs':0}
        if getattr(source.metadata,'ruby_preservation_enabled',False):
            from adapters.findtext_centernet_ruby import carry_ruby_overlay
            ruby=carry_ruby_overlay(source,result)
            if ruby.get('unmatched_pairs',0) or ruby.get('render_unmatched_pairs',0) or ruby.get('source_pairs',0)!=ruby.get('rendered_pairs',0):raise ValueError('存在无法安全迁移的 Ruby；禁止发布，请人工处理对应基底')
        elif any(b.metadata.get('ruby_annotations') or b.metadata.get('ruby_aozora') for b in source.blocks):
            raise ValueError('发现未明确启用的历史 Ruby 数据，请先确认原工作区 Ruby 状态')
        if any('□' in b.text for b in result.blocks if b.type.value in TEXT):raise ValueError('正文仍存在未知占位符')
        result.add_log('native_glyph_publication',f'已核准 {changes} 个段落修订，保留原始工作区版本',0)
        target=Path(target).resolve()
        if target.suffix.lower()!='.epub' or target.exists():raise ValueError('请选择尚不存在的 EPUB 输出文件')
        if target.is_relative_to(g.root.resolve()) or target.is_relative_to(Path(project).resolve()/'source'):raise ValueError('禁止覆盖字库或原始图片')
        target.parent.mkdir(parents=True,exist_ok=True)
        from builder.epub_builder import build_epub
        from utils.epub_quality_gate import validate_epub_quality
        with tempfile.TemporaryDirectory(prefix='native-publication-',dir=target.parent) as tmp:
            ep=Path(tmp)/'reviewed.epub';build_epub(result,str(ep),vertical=True,verbose=False,preserve_image_bytes=True)
            quality=validate_epub_quality(ep,expect_vertical=True)
            if not quality.valid:raise ValueError('EPUB 结构质量门未通过：'+str(quality.errors))
            # Save as a new stage, not as edits to the original OCR snapshot.
            _validate_plan(g,project)  # prevent a stale result replacing newly edited text
            # Exclusive publication: never overwrite another file, even if created during export.
            os.link(ep,target)
            try:m.save_stage_document('native_glyph_publication',result.to_dict())
            except Exception:
                target.unlink(missing_ok=True);raise
        summary={'task_id':plan['task_id'],'patches':len(plan['rows']),'applied':changes,'audits':len(plan['audits']),'gap_insertions':inserted,'chapters':chapter,'ruby':ruby,'quality':quality.to_dict(),'epub_sha256':filehash(target),'epub':str(target)}
        dump(out/'publication_result.json',summary);dump(out/'publication_decisions.json',decisions);return summary
