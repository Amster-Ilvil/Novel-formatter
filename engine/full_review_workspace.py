"""Explicit, non-mutating whole-book visual review export and resumable ZIP.

Inputs are current OCR documents, not reference text or editable comparison rows.
A common page file hash proves present image identity, not historical inference.
No approval/automatic replacement is produced from textual agreement.
"""
from __future__ import annotations
import collections, json, math, os, re, shutil, stat, tempfile, zipfile
from pathlib import Path, PurePosixPath
from PIL import Image
import numpy as np
from engine.native_page_review_evidence import Observation, unique_geometry_matches
from engine.full_review_tools.review_roundtrip import sha, stable_sha, dump_jsonl, check_page
from engine.full_review_tools import review_ledger, evidence_triage, make_next_batch

TOOLS=Path(__file__).with_name('full_review_tools')
_TEXT={'paragraph','dialogue','chapter','section','ruby','footnote','toc_entry','header_footer'}
_ENGINES=('ndlocr_lite','hayai_ocr','manga_48px','findtext_centernet')

def _kind(value): return str(getattr(value,'value',value))
def _engine(doc):
    name=str(doc.metadata.source_engine or '').lower()
    return next((x for x in _ENGINES if x in name),name)
def _box(block,size):
    b=block.bbox
    if b is None: return None
    w,h=size
    v=[b.x*w,b.y*h,(b.x+b.w)*w,(b.y+b.h)*h]
    if not all(math.isfinite(x) for x in v): return None
    if not (0<=v[0]<v[2]<=w+.00001 and 0<=v[1]<v[3]<=h+.00001): return None
    box=[max(0,math.floor(v[0]+1e-7)),max(0,math.floor(v[1]+1e-7)),min(w,math.ceil(v[2]-1e-7)),min(h,math.ceil(v[3]-1e-7))]
    return box if box[0]<box[2] and box[1]<box[3] else None

def _matches(a,b,digest):
    if a and b and b[0].get('engine')=='screen_ai' and all(o.get('text_direction') and o.get('box_xyxy') for o in a+b):
        from types import SimpleNamespace
        from engine.native_geometry_guard import unique_matches
        # Common scale on all observations preserves coordinate ratios; the
        # page hash was already validated by build_workspace.
        scale=max(max(o['box_xyxy']) for o in a+b)
        def native(o):
            l,t,r,d=o['box_xyxy']
            return SimpleNamespace(bbox=SimpleNamespace(x=l/scale,y=t/scale,w=(r-l)/scale,h=(d-t)/scale),text_direction=o['text_direction'],metadata={})
        return unique_matches([native(o) for o in a],[native(o) for o in b])
    ia=[i for i,o in enumerate(a) if o['box_xyxy'] is not None]
    ib=[i for i,o in enumerate(b) if o['box_xyxy'] is not None]
    def obs(rows,indices):return [Observation(rows[i]['raw_text'],tuple(rows[i]['box_xyxy']),digest) for i in indices]
    return {ia[i]:ib[j] for i,j in unique_geometry_matches(obs(a,ia),obs(b,ib)).items()}

def pixel_layout_evidence(image):
    """Independent projection hint, not a layout classification or proof of text.

    The shared vertical crops can hide horizontal pages from all three models.
    Compare horizontal/vertical ink-band concentration on the original pixels.
    Use only a conservative candidate threshold; the reviewer sees the full page.
    """
    gray=image.convert('L')
    w,h=gray.size
    if w<50 or h<50:return {'horizontal_candidate':False,'reason':'small_image'}
    a=np.asarray(gray.crop((int(w*.04),int(h*.04),int(w*.96),int(h*.96))))<155
    density=float(a.mean())
    def profile(v):
        sm=np.convolve(v,np.ones(7)/7,'same')
        threshold=max(.004,float(np.quantile(sm,.95))*.16)
        return float(sm.std()/(sm.mean()+1e-6)),float((sm<=threshold).mean())
    r,rg=profile(a.mean(1));c,cg=profile(a.mean(0))
    candidate=.003<=density<=.20 and r>=1.1 and r>=1.5*c and rg>=cg+.15
    return {'horizontal_candidate':bool(candidate),'ink_density':round(density,5),
            'row_concentration':round(r,4),'column_concentration':round(c,4),
            'row_gap_fraction':round(rg,4),'column_gap_fraction':round(cg,4),
            'method':'original_grayscale_projection_v1'}

def _observation(block,engine,slot,index,size):
    md=block.metadata or {}
    raw=block.ocr_raw or block.text or ''
    not_run=md.get('column_ocr_failure_reason')=='not_selected_for_sparse_review'
    rejected=bool(md.get('recognition_error') or md.get('column_manual_placeholder') or md.get('column_ocr_empty'))
    return {'engine':engine,'slot':slot,'index':index,'block_id':str(block.id),'raw_text':str(raw),
            'document_text':str(block.text or ''),'raw_field_present':bool(block.ocr_raw),
            'box_xyxy':_box(block,size),'block_type':_kind(block.type),
            'confidence':float(block.confidence),'column_id':str(md.get('column_id') or ''),
            'seeded_reuse':bool(md.get('column_consensus_seeded')),
            'modified_by':str(block.modified_by or ''),
            'consumed':bool(md.get('consumed')),
            'text_direction':str(block.text_direction or md.get('direction') or ''),
            'recognition_status':'not_run' if not_run else 'rejected' if rejected else 'recognized',
            'recognition_error':str(md.get('recognition_error') or (md.get('column_ocr_failure_reason') if rejected and not not_run else '') or ''),
            'native_geometry_evidence':{k:md[k] for k in ('screenai_runtime_line_id','screenai_runtime_column_index','screenai_native_page_order','screenai_detached_ruby_evidence','screenai_ruby_geometry_evidence','screenai_input_size','shared_column_parent_block_id','shared_column_physical_view','shared_column_native_observation_index','shared_column_parent_context_candidate') if k in md}}

def build_workspace(documents,root,*,batch_size=10,fusion_target=None,rescue=False,local_project=None,prepare_local=False,manual_headings=None):
    docs=list(documents); root=Path(root)
    from adapters.findtext_body_evidence import collect_fourth_source
    fourth, findtext_geometry = collect_fourth_source(docs)
    from engine.shared_column_geometry import review_documents
    docs,shared_geometry = review_documents(docs)
    if fourth is not None:
        docs.append(fourth)
    if not 2<=len(docs)<=6 or not 1<=batch_size<=50: raise ValueError('需要2–6份 OCR 文档，批量1–50页')
    engines=[_engine(d) for d in docs]
    if any(not e for e in engines): raise ValueError('OCR 来源标识缺失')
    if len(set(engines))!=len(engines): raise ValueError('OCR 来源重复；不能作为独立证据合并')
    anchor=0 if shared_geometry else engines.index('ndlocr_lite') if 'ndlocr_lite' in engines else 0
    if root.exists(): raise ValueError('工作区已存在')
    root.mkdir(parents=True);(root/'pages').mkdir();(root/'batches').mkdir();(root/'tools').mkdir()
    for name in ('review_roundtrip.py','review_ledger.py','evidence_triage.py','make_next_batch.py'):
        shutil.copyfile(TOOLS/name,root/'tools'/name)
    shutil.copyfile(Path(__file__).with_name('publication_ruby_review.py'),root/'tools'/'publication_ruby_review.py')
    shutil.copyfile(TOOLS/'GPT_PROMPT.txt',root/'GPT_PROMPT.txt')
    page_maps=[];block_maps=[]
    for doc in docs:
        pm={}
        for p in doc.pages:
            n=int(p.page_no)
            if n in pm:raise ValueError(f'重复页码 {n}')
            pm[n]=p
        bm=collections.defaultdict(list)
        for idx,b in enumerate(doc.blocks):
            if _kind(b.type) in _TEXT:
                n=int(b.page)
                if n not in pm:raise ValueError(f'文字块缺少页面记录：{n}')
                bm[n].append((idx,b))
        page_maps.append(pm);block_maps.append(bm)
    keys=sorted(set().union(*(set(m) for m in page_maps)))
    if not keys:raise ValueError('没有原图页面')
    pages=[];counts=collections.Counter()
    for n in keys:
        avail=[(i,m[n]) for i,m in enumerate(page_maps) if n in m]
        digest=None;data=None;ext=None;size=None;original_name=None
        for i,p in avail:
            if not p.image_path:raise ValueError(f'第{n}页缺少原图路径（来源 {engines[i]}）')
            path=Path(p.image_path)
            content=path.read_bytes();h=sha(content)
            if digest is not None and h!=digest:raise ValueError(f'第{n}页各来源原图哈希不同，拒绝误配')
            if digest is None:
                with Image.open(path) as im:
                    size=list(im.size);pixel_layout=pixel_layout_evidence(im);ext={'PNG':'.png','JPEG':'.jpg','WEBP':'.webp','TIFF':'.tiff','BMP':'.bmp','GIF':'.gif'}.get(im.format)
                if ext is None:raise ValueError(f'不支持的原图格式：第{n}页')
                digest=h;data=content;original_name=path.name
        page_id=f'p{n:05d}';image=f'pages/{page_id}{ext}';(root/image).write_bytes(data)
        from engine.side_annotation_review import annotate_side_readings
        lists=[]
        for i,bm in enumerate(block_maps):
            seq=sorted(bm.get(n,[]),key=lambda x:(x[1].reading_order,x[0]))
            observations=[_observation(b,engines[i],i,j,size) for j,(_,b) in enumerate(seq)]
            annotate_side_readings(root/image, size, digest, observations, [b.metadata for _,b in seq])
            lists.append(observations)
        base=lists[anchor]
        if shared_geometry:
            maps={}
            for i,ls in enumerate(lists):
                if i==anchor:continue
                index=collections.defaultdict(list)
                for j,o in enumerate(ls):
                    if o.get('column_id'):index[o['column_id']].append(j)
                if index or any(o.get('native_geometry_evidence',{}).get('shared_column_native_observation_index') is not None for o in ls):
                    maps[i]={}
                    for j,o in enumerate(base):
                        cid=o.get('column_id');hits=index.get(cid,[])
                        if not cid or len(hits)!=1:continue
                        candidate=ls[hits[0]];md=candidate.get('native_geometry_evidence',{})
                        # Only native observations mapped by the same geometry
                        # view may have a different bounding box. Shared crop IDs
                        # themselves are not proof of matching pixels.
                        if md.get('shared_column_physical_view') and (not o.get('box_xyxy') or o['box_xyxy']!=candidate.get('box_xyxy')):continue
                        maps[i][j]=hits[0]
                else:maps[i]=_matches(base,ls,digest)
        else:maps={i:_matches(base,rows,digest) for i,rows in enumerate(lists) if i!=anchor}
        used={i:set(m.values()) for i,m in maps.items()};rows=[];unassigned=[]
        for j,ob in enumerate(base):
            observations=[ob]+[lists[i][m[j]] for i,m in maps.items() if j in m]
            before=ob['document_text']
            active=[o for o in observations if o.get('recognition_status')!='not_run']
            texts={o['raw_text'] for o in active}
            risks=[]
            if len(observations)!=len(docs):risks.append('missing_or_ambiguous_model_match')
            if len(texts)>1:risks.append('raw_text_disagreement')
            if any(o['seeded_reuse'] for o in observations):risks.append('seeded_reuse_not_independent')
            if any(o['modified_by'] or o['raw_text']!=o['document_text'] for o in observations):risks.append('prior_text_transformation')
            if ob['box_xyxy'] is None:risks.append('missing_geometry')
            if any(o.get('native_geometry_evidence',{}).get('side_annotation_review') or o.get('native_geometry_evidence',{}).get('screenai_detached_ruby_evidence') or o.get('native_geometry_evidence',{}).get('screenai_ruby_geometry_evidence') for o in observations):risks.append('ruby_geometry_review')
            if re.fullmatch(r'[0-9０-９]{1,3}',before.strip()):risks.append('numeric_heading_preserve')
            if any(o.get('recognition_status')=='rejected' or not o['raw_text'].strip() or '□' in o['raw_text'] or '�' in o['raw_text'] for o in active):risks.append('rejected_or_placeholder_review')
            if re.search(r'[A-Za-z0-9]',before):risks.append('ascii_width_check')
            if re.search(r'[へヘ―─〝〟]',before):risks.append('glyph_or_encoding_check')
            if len(before.strip())<=4:risks.append('short_column_boundary')
            if ob['block_type'] in {'header_footer','footnote','toc_entry','ruby'} or ob['consumed']:risks.append('structure_or_nonbody_review')
            row={'index':j,'before':before,'before_sha256':sha(before.encode()),'box_xyxy':ob['box_xyxy'],
                 'observations':observations,'reason':'raw_agreement' if len(texts)==1 and len(active)>=2 and all(o['recognition_status']=='recognized' for o in active) and len(observations)==len(docs) else 'disagreement_or_missing_match',
                 'risk_flags':risks,'missing_model_slots':[i for i in range(len(docs)) if i not in {o['slot'] for o in observations}],'proposals':[],'requires_review':True}
            from engine.publication_evidence_integrated import row_evidence
            evidence=row_evidence(before,observations,digest)
            row['proposals']=[{**edit,"base_sha256":evidence.get("base_sha256"),"page_sha256":digest,"approved":False}
                              for edit in evidence.get("edits",[]) if edit.get("suggested")]
            if row['proposals']:row['risk_flags'].append('publication_local_candidate')
            if evidence.get('visual_only'):
                row['publication_visual_only']=[{**v,'base_sha256':evidence.get('base_sha256'),'page_sha256':digest} for v in evidence['visual_only']]
                row['risk_flags'].extend(sorted({v['reason'] for v in evidence['visual_only']}))
            row['row_id']=stable_sha({'page':page_id,'source_sha256':digest,'row':row});rows.append(row)
        for i,items in enumerate(lists):
            if i==anchor:continue
            for j,o in enumerate(items):
                if j in used[i]:continue
                extra={'reason':'unassigned_observation','observations':[o],'crop_box_xyxy':o['box_xyxy']}
                if o['native_geometry_evidence'].get('side_annotation_review'):
                    extra['reason']='side_annotation_review'
                extra['review_id']=stable_sha({'page':page_id,'source_sha256':digest,'extra':extra});unassigned.append(extra)
        p={'page':page_id,'page_number':n,'original_image_name':original_name,'image':image,'size':size,'source_sha256':digest,'rows':rows,'rows_sha256':stable_sha(rows),
           'unassigned':unassigned,'page_structure_review':'pending','requires_full_page_review':True,
           'page_types':{engines[i]:_kind(info.page_type) for i,info in avail},'missing_source_slots':[i for i,m in enumerate(page_maps) if n not in m],
           'anchor_engine':engines[anchor],'pixel_layout':pixel_layout,'shared_column_geometry_review':shared_geometry}
        if fourth is not None:
            p["findtext_geometry"] = findtext_geometry.get(n, {"status":"not_scanned_or_failed","requires_visual_review":True})
            from engine.findtext_crop_advice import build as build_crop_advice
            p["findtext_crop_advice"] = build_crop_advice(p)
        # No observation can disappear, even when the anchor has no text or a box is missing.
        got=[(o['slot'],o['index']) for r in rows for o in r['observations']]+[(o['slot'],o['index']) for u in unassigned for o in u['observations']]
        expected=[(i,j) for i,ls in enumerate(lists) for j in range(len(ls))]
        if sorted(got)!=expected:raise ValueError(f'第{n}页模型观察数量不一致')
        check_page(root,p);pages.append(p);counts.update(rows=len(rows),observations=len(got),unassigned=len(unassigned),agreement=sum(r['reason']=='raw_agreement' for r in rows))
    from engine.publication_evidence_integrated import boundary_evidence,page_start_edge_evidence,page_ink_coverage_evidence,anchor_ruby_geometry_evidence
    def full_streams(p):
        streams={}
        for engine in engines:
            pieces=[]
            for row in p['rows']:
                matches=[o for o in row['observations'] if o['engine']==engine and not o['seeded_reuse'] and o['recognition_status']=='recognized' and o['raw_text']]
                if len(matches)!=1:break
                pieces.append(matches[0]['raw_text'])
            else:
                if pieces:streams[engine]=''.join(pieces)
        return streams
    from engine.publication_evidence_reconcile import proposals,norm
    for p in pages:
        base=''.join(norm(r['before']) for r in p['rows'])
        sources=full_streams(p)
        # Complete native page observations may be split or merged; retain
        # their source ordering rather than dropping legitimate candidates.
        for engine in engines:
            if 'screen' not in engine:continue
            obs=[o for r in p['rows'] for o in r['observations'] if o['engine']==engine]+[o for u in p['unassigned'] for o in u['observations'] if o['engine']==engine]
            if obs and all(o['recognition_status']=='recognized' and not o['seeded_reuse'] for o in obs):
                sources[engine]=''.join(norm(o['raw_text']) for o in sorted(obs,key=lambda o:o['index']) if o['block_type'] not in {'ruby','header_footer','footnote'})
        draft,ev=proposals(base,sources,page_sha256=p['source_sha256'],source_sha256=p['source_sha256'])
        p['publication_page_evidence']={**ev,"provisional_text":draft}
        edge=page_start_edge_evidence(p)
        if edge:p['publication_edge_evidence']=edge
        primary_ruby=anchor_ruby_geometry_evidence(p)
        if primary_ruby:p['publication_anchor_ruby_evidence']=primary_ruby
        with Image.open(root/p['image']) as im:
            p['publication_ink_coverage']=page_ink_coverage_evidence(im,p)
    for left,right in zip(pages,pages[1:]):
        if right['page_number']!=left['page_number']+1:continue
        a=''.join(r['before'] for r in left['rows']);b=''.join(r['before'] for r in right['rows'])
        hints=boundary_evidence(a,b,full_streams(left),full_streams(right),left['source_sha256'],right['source_sha256'])
        if hints:right['publication_boundary_evidence']={"left_page":left['page'],"hints":hints,"approved":False}
    if fusion_target is not None:
        from engine.full_review_writeback import bind_pages,target_digest
        bindings,issues=bind_pages(pages,fusion_target)
        # Ruby is candidate evidence, never a machine-certified visual review.
        # Keep the exact source annotation, including its independent model boxes.
        ruby_pages={p['page_number']:[] for p in pages}
        for b in fusion_target.blocks:
            for i,a in enumerate((b.metadata or {}).get('ruby_annotations') or []):
                reported=a.get('findtext_page')
                n=reported if type(reported) is int and reported in ruby_pages else b.page
                if n not in ruby_pages:raise ValueError('Ruby候选缺少来源页面')
                item={'block_id':b.id,'annotation_index':i,'annotation':a,'status':'pending_visual_review','source_page_resolved':type(reported) is int and reported in ruby_pages}
                item['ruby_id']=stable_sha({'page':n,'item':item});ruby_pages[n].append(item)
        for p in pages:
            p['fusion_binding']=bindings[p['page']]
            p['ruby_evidence']={'requires_full_page_ruby_review':True,'candidates':ruby_pages[p['page_number']]}

        with (root/'GPT_PROMPT.txt').open('a',encoding='utf-8') as f:
            f.write('\n融合写回：fusion_binding.rows 提供当前融合区间与稳定ID。before 仍是锚定OCR原文；keep 表示确认该 before，replace 表示明确选择 after；uncertain 不改融合稿。请查看当前融合区间，避免覆盖原本正确的文字。未绑定项不自动写回。若 fusion_binding.groups 存在，请看整句 before 与原图；先确认组内全部物理列，再提交 fusion_group_decisions（group_id、before_sha256、action=keep/replace/uncertain、after、reason），仅可明确调整已确认列之间的连接空白；不确认就保持待审。\n')
    rescue_report=None
    if rescue:
        from engine.findtext_rescue import collect
        rescue_report=collect(pages,root)
    # Nothing reaches OCR, binding, rescue or voting. Manual ink is an
    # additional mandatory *human review* item even when all models agree.
    from engine.manual_chapter_headings import attach, read_project_marks, INSTRUCTIONS
    if manual_headings is None:
        manual_headings = read_project_marks(local_project) if local_project is not None and Path(local_project).is_dir() else []
    if manual_headings:
        marked = attach(pages, manual_headings)
        # Opt-in visual aids only for new marked workspaces. Do not change
        # existing review IDs, original crops, observations or decisions.
        from engine.manual_chapter_headings import section_number_checks
        for page in pages:
            if not any("manual_heading" in u for u in page["unassigned"]):
                continue
            with Image.open(root/page["image"]) as im:
                checks = section_number_checks(im, page)
            if checks:
                page["section_number_checks"] = checks
        counts.update(manual_headings=marked, unassigned=marked)
        with (root/'GPT_PROMPT.txt').open('a', encoding='utf-8') as f:
            f.write(INSTRUCTIONS)
    dump_jsonl(root/'pages.jsonl',pages)
    for i in range(0,len(pages),batch_size):dump_jsonl(root/'batches'/f'batch_{i//batch_size+1:03d}.jsonl',pages[i:i+batch_size])
    manifest={'schema':'nf_full_page_review_v1','pages':len(pages),'rows':counts['rows'],'observations_total':counts['observations'],'counts':dict(counts),
              'engines':engines,'anchor_engine':engines[anchor],'reference_included':False,'auto_approved_rows':0,
              'all_model_observations_accounted':True,'shared_column_geometry_review':shared_geometry,'pages_jsonl_sha256':sha((root/'pages.jsonl').read_bytes()),
              'source_scope':'current_loaded_ocr_documents','image_identity':'current_page_files_not_historical_inference_proof',
              'batches':math.ceil(len(pages)/batch_size)}
    if fourth is not None:
        manifest.update(findtext_body_pages=len(findtext_geometry),findtext_body_role='independent_full_page_ai_evidence',findtext_body_automatic_vote=False)
    if fusion_target is not None:
        manifest.update(fusion_target_sha256=target_digest(fusion_target),fusion_bound_rows=sum(len(x['rows']) for x in bindings.values()),fusion_binding_issues=issues)
    if rescue_report is not None:manifest['findtext_rescue']=rescue_report
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    evidence_triage.build(root,root/'evidence_triage')
    (root/'README.txt').write_text('全卷证据工作区；所有页面待审。基线是锚定OCR文档，不是当前融合稿。原图哈希仅校验当前文件。\n使用 GPT_PROMPT.txt、ai_review/COPY_TO_AI.txt 和逐页索引；未归属及无几何项不得丢弃。\n导回生成独立审校草稿，不直接修改程序正文或 EPUB。\n',encoding='utf-8')
    from engine.full_review_tools.publication_ai import capture_local, refresh_full_view, prepare_local_audits
    preparation=prepare_local_audits(local_project,fusion_target) if prepare_local else {'status':'read_only_snapshot'}
    capture=capture_local(root,local_project)
    capture['preparation']=preparation
    (root/'local_evidence/manifest.json').write_text(json.dumps(capture,ensure_ascii=False),encoding='utf-8')
    manifest['ai_publication_view']=refresh_full_view(root)
    return manifest

def _pack(root,output):
    root=Path(root);output=Path(output)
    with output.open('xb') as stream:
        try:
            with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                for path in sorted(root.rglob('*')):
                    if path.is_file():z.write(path,path.relative_to(root).as_posix())
        except BaseException:
            stream.close();output.unlink(missing_ok=True);raise
    return output

def export_zip(documents,output,*,batch_size=10,fusion_target=None,rescue=False,local_project=None,prepare_local=False,manual_headings=None):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='nf-full-review-') as t:
        root=Path(t)/'workspace';manifest=build_workspace(documents,root,batch_size=batch_size,fusion_target=fusion_target,rescue=rescue,local_project=local_project,prepare_local=prepare_local,manual_headings=manual_headings);_pack(root,output)
    return manifest

def _unpack(source,root):
    # No execution of archive content. Reject traversal, symlinks and collisions.
    seen=set();total=0
    with zipfile.ZipFile(source) as z:
        for info in z.infolist():
            name=info.filename;p=PurePosixPath(name)
            if not name or '\\' in name or ':' in name or p.is_absolute() or '..' in p.parts or stat.S_ISLNK(info.external_attr>>16):raise ValueError('不安全的ZIP路径')
            key=p.as_posix().casefold()
            if key in seen:raise ValueError('重复ZIP路径')
            seen.add(key);total+=info.file_size
            if total>20*1024**3 or len(seen)>100000:raise ValueError('工作区ZIP超过安全限制')
        for info in z.infolist():
            dest=root/PurePosixPath(info.filename)
            if info.is_dir():dest.mkdir(parents=True,exist_ok=True);continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)

def resume_zip(workspace,decisions,output,*,revisions=None):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='nf-review-resume-') as t:
        root=Path(t);_unpack(workspace,root)
        _validate_review_workspace(root)
        report=review_ledger.append(root,root/'ledger.json',decisions,revisions)
        if (root/'resume').exists():shutil.rmtree(root/'resume')
        summary=review_ledger.export(root,root/'ledger.json',root/'resume')
        from engine.full_review_tools.publication_ai import refresh_full_view
        refresh_full_view(root)
        _pack(root,output)
    return {**report,**summary}

def _validate_review_workspace(root):
    m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if m.get('schema')!='nf_full_page_review_v1' or m.get('reference_included') is not False:
        raise ValueError('仅接受无电子版参照的全卷证据工作区格式')

def next_batch_zip(workspace,output,*,count=10,priority=False):
    if not 1<=count<=50:raise ValueError('批次应为1–50页')
    with tempfile.TemporaryDirectory(prefix='nf-review-next-') as t:
        root=Path(t);_unpack(workspace,root)
        _validate_review_workspace(root)
        return make_next_batch.make(root,root/'ledger.json',output,count,priority=priority)


def compact_batch_zip(workspace,output,*,count=None,priority=False,glyph_groups=False):
    """Read-only AI transport; the full checkpoint stays local."""
    from engine.full_review_tools import compact_ai
    with tempfile.TemporaryDirectory(prefix='nf-compact-batch-') as t:
        root=Path(t);_unpack(workspace,root);_validate_review_workspace(root)
        return compact_ai.export(root,output,count,priority=priority,glyph_groups=glyph_groups)


def resume_compact_zip(workspace,batch,answer,output):
    """Rebuild canonical decisions from trusted local IDs and merge only explicit results."""
    from engine.full_review_tools import compact_ai
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='nf-compact-return-') as t:
        root=Path(t)/'workspace';root.mkdir();_unpack(workspace,root);_validate_review_workspace(root)
        canonical=Path(t)/'canonical.jsonl'
        # This fresh, private extraction is never shared with other writers.
        # Reuse its verified source inventory, NOT the mutable ledger: each
        # stage below rechecks the chain and its required image/row hashes.
        loaded=review_ledger.load_workspace(root)
        crops={}
        revisions,coverage=compact_ai.convert(root,batch,answer,canonical,_workspace=loaded,_crop_cache=crops)
        report=review_ledger.append(root,root/'ledger.json',canonical,revisions,_workspace=loaded)
        if (root/'resume').exists():shutil.rmtree(root/'resume')
        summary=review_ledger.export(root,root/'ledger.json',root/'resume',_workspace=loaded)
        (root/'resume'/'compact_batch_coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding='utf-8')
        from engine.full_review_tools.publication_ai import refresh_full_view
        refresh_full_view(root,_workspace=loaded,_crop_cache=crops)
        _pack(root,output)
    return {**report,**summary,**coverage}
