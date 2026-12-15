"""Local, read-only publication evidence and provider-neutral AI reading view.
Sidecars never alter canonical rows, tickets, ledger or fusion; no electronic reference.
"""
from __future__ import annotations
import collections, io, json, re, shutil
from pathlib import Path
from PIL import Image
from .review_roundtrip import sha, check_page, load_jsonl

FILES={'alternative_candidates.json':'alternative','disagreement_review.json':'disagreement','agreement_review.json':'agreement_risk','column_holds.json':'column_hold'}

def js(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def box_ok(b,p):return isinstance(b,list) and len(b)==4 and all(type(v) is int for v in b) and 0<=b[0]<b[2]<=p['size'][0] and 0<=b[1]<b[3]<=p['size'][1]
def unique_names(pages):
    names=collections.defaultdict(list)
    for p in pages:names[p.get('original_image_name')].append(p)
    return {k:v[0] for k,v in names.items() if k and len(v)==1}

def capture_local(root,project=None):
    """Snapshot existing project audits with explicit coverage/failure accounting.
    No untrusted path from report is opened; only the selected project's latest run.
    """
    root=Path(root);pages=load_jsonl(root/'pages.jsonl');names=unique_names(pages)
    report={'schema':'nf_local_publication_evidence_v1','reference_included':False,'automatic_decisions':0,'status':'no_project','counts':{},'sources':{},'unavailable':[]}
    records=[];counts=collections.Counter();verified=set()
    if project:
        project=Path(project).resolve();groot=project/'artifacts/native_glyph_candidates';report['status']='collected'
        latest=None;source_hashes={}
        try:
            latest=read(groot/'latest.json');run=latest['run']
            if not isinstance(run,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',run):raise ValueError('invalid run')
            gd=groot/run
            if not gd.resolve().is_relative_to(project):raise ValueError('redirected glyph run')
            source_hashes=read(gd/'source_hashes.json')
            verified={name for name,p in names.items() if source_hashes.get(name)==p['source_sha256']}
            report['sources']['glyph']={'run':run,'verified_pages':len(verified),'audit_pages':latest.get('pages'),'status':latest.get('status','unknown')}
            for filename,kind in FILES.items():
                f=gd/filename
                if not f.is_file():report['unavailable'].append(filename+': missing');continue
                data=read(f)
                if not isinstance(data,list):raise ValueError('invalid glyph audit list')
                report['sources'][kind]={'input_count':len(data),'sha256':sha(f.read_bytes())}
                for x in data:
                    name=x.get('file');p=names.get(name)
                    if not p or name not in verified or x.get('source_sha256',source_hashes.get(name))!=p['source_sha256']:
                        counts[kind+'_unverified_or_outside']+=1;continue
                    b=x.get('box') or x.get('old_box');cids=x.get('column_ids') or [x.get('column_id')]
                    ids=[r['row_id'] for r in p['rows'] if any(o.get('column_id') in cids and o.get('column_id') for o in r['observations'])]
                    if not box_ok(b,p):
                        if kind=='column_hold' and b is None:pass # page-level hold is still evidence
                        else:counts[kind+'_invalid_box']+=1;continue
                    rec={'kind':kind,'page':p['page'],'source_sha256':p['source_sha256'],'box':b,'row_ids':ids,'column_ids':cids,'binding':'unique' if len(ids)==1 else 'unbound_or_ambiguous','authority':'visual_candidate_only'}
                    for key in ('pos','labels','ocr_labels','label','alternative','reason','support','best_residual','alternative_residual','geometry_profile','slots','cross'):
                        if key in x:rec[key]=x[key]
                    ref=x.get('alternative_reference')
                    if isinstance(ref,dict):
                        rp=names.get(ref.get('file'))
                        if rp and ref.get('file') in verified and ref.get('source_sha256')==rp['source_sha256'] and box_ok(ref.get('box'),rp):
                            rec['reference']={'page':rp['page'],'source_sha256':rp['source_sha256'],'box':ref['box'],'label':ref.get('label')}
                    records.append(rec);counts[kind]+=1
                    if len(ids)!=1:counts[kind+'_unbound']+=1
        except (OSError,ValueError,KeyError,TypeError) as e:
            report['unavailable'].append('glyph audit unavailable or incomplete: '+type(e).__name__)
        # Saved coverage is a historical hint, not a proof of a current fusion defect.
        # Require matching lineage AND individually verified page hash; otherwise disclose omission.
        try:
            f=project/'artifacts/native_coverage/sparse_review.json';data=read(f)
            if not latest or not latest.get('page_lineage_hash') or data.get('page_lineage_hash')!=latest['page_lineage_hash']:raise ValueError('coverage lineage unverified')
            byno={p['page_number']:p for p in pages}
            report['sources']['sparse_coverage']={'status':'historical_hint','sha256':sha(f.read_bytes()),'scanned':data.get('scanned'),'pending':data.get('pending'),'findings':len(data.get('findings',[]))}
            for x in data.get('findings',[]):
                p=byno.get(x.get('page'))
                if not p or p.get('original_image_name') not in verified or (x.get('source') and x['source']!=p['original_image_name']):counts['coverage_unverified_or_outside']+=1;continue
                b=x.get('box')
                if b is not None and not box_ok(b,p):counts['coverage_invalid_box']+=1;continue
                records.append({'kind':'coverage_history','page':p['page'],'source_sha256':p['source_sha256'],'box':b,'row_ids':[],'authority':'historical_visual_hint_only','finding':{k:x[k] for k in ('kind','placeholders','valid_boxes','ink','uncovered') if k in x}});counts['coverage_history']+=1
        except (OSError,ValueError,KeyError,TypeError) as e:report['unavailable'].append('sparse coverage unavailable or lineage unverified: '+type(e).__name__)
    else:report['unavailable'].append('No active local project supplied; original OCR evidence still included.')
    report['counts']=dict(counts);report['records']=len(records)
    dest=root/'local_evidence';dest.mkdir(exist_ok=True)
    payload=''.join(js(r)+'\n' for r in records).encode();(dest/'records.jsonl').write_bytes(payload);report['records_sha256']=sha(payload)
    (dest/'manifest.json').write_text(js(report),encoding='utf-8');return report


def prepare_local_audits(project, fusion_target=None):
    """GUI-only preparation. Reuse current project audits or collect missing ones.
    Permanent series banks, OCR models, and live正文 are never modified here.
    """
    if not project:return {'status':'no_active_project'}
    project=Path(project).resolve();result={}
    try:
        from core.project_workspace import ProjectWorkspaceManager
        if project.parent.name!='projects':return {'status':'not_managed_project'}
        manager=ProjectWorkspaceManager(project.parent.parent);manager.open_project(project)
        lineage=manager.current_page_lineage_hash()
        if not lineage:raise ValueError('missing page lineage')
        doc=fusion_target.to_dict() if fusion_target is not None else manager.load_current_stage_document()[1]
    except Exception as e:return {'status':'not_prepared','reason':type(e).__name__}
    # Existing local audit is reusable only with the same ordered page lineage.
    try:
        g=project/'artifacts/native_glyph_candidates';latest=read(g/'latest.json');run=latest['run']
        if not isinstance(run,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',run):raise ValueError('invalid run')
        if latest.get('page_lineage_hash')!=lineage or not all((g/run/f).is_file() for f in (*FILES,'source_hashes.json')):raise ValueError('stale or incomplete candidate audit')
        result['glyph']='reused'
    except Exception:
        try:
            from core.native_glyph_candidate_store import collect_project
            r=collect_project(project.parent.parent,project,doc,expected_lineage=lineage,allow_unjoined=True)
            result['glyph']={'status':r.get('status'),'reason':str(r.get('reason',''))[:300]}
        except Exception as e:result['glyph']={'status':'unavailable','reason':type(e).__name__}
    try:
        r=read(project/'artifacts/native_coverage/sparse_review.json')
        if r.get('page_lineage_hash')!=lineage:raise ValueError('stale coverage')
        result['coverage']='reused'
    except Exception:
        try:
            from core.native_sparse_recovery import review_project
            r=review_project(manager,doc,expected_lineage=lineage);result['coverage']={'status':r.get('status'),'findings':r.get('findings')}
        except Exception as e:result['coverage']={'status':'unavailable','reason':type(e).__name__}
    return result

def build_view(root,original,packets,*,all_pages=None,mode='compact',batch_size=10,_crop_cache=None):
    """Generate a bounded page-oriented reading view with exact protocol identifiers."""
    root=Path(root);original=list(original);packets=list(packets);all_pages=list(all_pages or original)
    byid={p['page']:p for p in all_pages};ordered=sorted(all_pages,key=lambda p:p['page_number']);positions={p['page']:i for i,p in enumerate(ordered)}
    if len(original)!=len(packets) or len({p['page'] for p in original})!=len(original):raise ValueError('AI view inventory mismatch')
    files={};local=collections.defaultdict(list);local_report={'status':'not_collected','records':0,'unavailable':['Local audit not present; re-export from active project to collect it.']}
    if (root/'local_evidence/manifest.json').is_file():
        local_report=read(root/'local_evidence/manifest.json');raw=(root/'local_evidence/records.jsonl').read_bytes()
        if sha(raw)!=local_report['records_sha256']:raise ValueError('local evidence hash mismatch')
        for line in raw.splitlines():
            r=json.loads(line);p=byid.get(r['page'])
            if p and r['source_sha256']==p['source_sha256']:local[r['page']].append(r)
    selected={p['page'] for p in original};crop_count=0;cache={};verified=set()
    def crop(p,b):
        nonlocal crop_count
        if not box_ok(b,p):return None
        key=sha(js([p['source_sha256'],b]).encode())[:32];name='ai_review/glyphs/'+key+'.png'
        if name not in files:
            # Operation-local only: verified bytes from this immutable extraction,
            # keyed by source image SHA-256 + exact pixel rectangle. Never read
            # crops from an incoming batch to populate the cache.
            if _crop_cache is not None and name in _crop_cache:
                files[name]=_crop_cache[name];crop_count+=1
                return name
            if p['page'] not in verified:check_page(root,p);verified.add(p['page'])
            if p['page'] not in cache:
                with Image.open(root/p['image']) as im:cache.clear();cache[p['page']]=im.copy()
            buf=io.BytesIO();cache[p['page']].crop(b).save(buf,format='PNG');files[name]=buf.getvalue();crop_count+=1
            if _crop_cache is not None:_crop_cache[name]=files[name]
        return name
    def context(p,tail):
        binding=(p.get('fusion_binding') or {}).get('rows',{})
        rows=p['rows'][-2:] if tail else p['rows'][:2]
        return {'page':p['page'],'in_current_batch':p['page'] in selected,'text':[binding.get(r['row_id'],{}).get('target_text',r['before']) for r in rows],'authority':'locked_snapshot_context_not_final'}
    index=[];counter=collections.Counter();manual_count=0
    for p,q in zip(original,packets):
        if p['page']!=q['page']:raise ValueError('AI view page mismatch')
        aliases={r['row_id']:f'r{i+1}' for i,r in enumerate(p['rows'])};i=positions[p['page']];evidence=[]
        for r in local[p['page']]:
            entry=dict(r);entry['rows']=[aliases[x] for x in r['row_ids'] if x in aliases];entry['id']=sha(js(r).encode())[:24]
            if r.get('box') and r['kind']!='column_hold':entry['crop']=crop(p,r['box'])
            ref=r.get('reference')
            if ref and ref['page'] in selected:
                rp=byid[ref['page']];entry['reference']={**ref,'crop':crop(rp,ref['box'])}
            evidence.append(entry);counter[r['kind']]+=1
        glyph_by_row=collections.defaultdict(list)
        for e in evidence:
            for rid in e['rows']:glyph_by_row[rid].append(e['id'])
        rows=[]
        for r,s in zip(p['rows'],q['rows']):
            before=r['before'];fused=s['texts'][s['fusion']] if 'fusion'in s else None
            src=[]
            for o in r['observations']:
                status=o.get('recognition_status','unknown');reuse=bool(o.get('seeded_reuse'))
                src.append({'engine':o['engine'],'raw':o['raw_text'],'document':o.get('document_text'),'independent_recognition':not reuse and status=='recognized','status':status,'seeded_reuse':reuse,'raw_field_present':o.get('raw_field_present'),'box':o.get('box_xyxy'),'recognition_error':o.get('recognition_error')})
            rows.append({'id':s['id'],'row_id':r['row_id'],'before_sha256':r['before_sha256'],'box':s['box'],'anchor':before,'current_fusion':fused,'if_fusion_correct':'keep' if fused==before or fused is None else 'replace_with_exact_current_fusion','bound':s['bound'],'sources':src,'risks':s['risks'],'proposals':s['proposals'],'local_evidence_ids':glyph_by_row[s['id']],**({'prior':s['prior']} if 'prior'in s else {})})
        view={**q,'unassigned':[dict(u) for u in q['unassigned']],'groups':[dict(g) for g in q['groups']],'source_sha256':p['source_sha256'],'rows_sha256':p['rows_sha256'],'rows':rows,'local_evidence':evidence,'previous_page':context(ordered[i-1],True) if i else None,'next_page':context(ordered[i+1],False) if i+1<len(ordered) else None,'protocol':mode,'full_visual_review_required':True}
        # Include the left-hand body and the complete side run together. A
        # full-height narrow slot alone gives no view of the possible base.
        for kind in ('rows','unassigned'):
            for original_item, display in zip(p[kind],view[kind]):
                for obs in original_item['observations']:
                    hint=(obs.get('native_geometry_evidence') or {}).get('side_annotation_review')
                    if not hint or hint.get('source_sha256')!=p['source_sha256']:continue
                    ref=crop(p,hint.get('context_box_xyxy'))
                    if ref:
                        display.setdefault('side_annotation_previews',[]).append({
                            **hint, 'crop':ref, 'engine':obs['engine'], 'index':obs['index']})
        # Canonical group/u IDs for full protocol; aliases are for compact only.
        for v,u in zip(view['unassigned'],p.get('unassigned',[])):
            v['review_id']=u['review_id']
            if 'manual_heading' in u:
                if crop(p,u['crop_box_xyxy'])!=u['manual_heading']['crop']:
                    raise ValueError('章标题框原图证据无效')
                manual_count+=1
                if mode=='full':v['manual_heading']=dict(u['manual_heading'])
                check=p.get('section_number_checks',{}).get(u['manual_heading']['id'])
                if check:
                    if check.get('source_sha256')!=p['source_sha256']:
                        raise ValueError('节号复核原图身份不一致')
                    tight=crop(p,check['ink_box_xyxy'])
                    wide=crop(p,check['landscape_box_xyxy'])
                    if not tight or not wide:
                        raise ValueError('节号复核裁片超出原图')
                    v['section_number_preview']={**check,'ink_crop':tight,'landscape_crop':wide}
                    counter['section_number_preview']+=1
        for v,g in zip(view['groups'],(p.get('fusion_binding') or {}).get('groups',[])):v.update(group_id=g['group_id'],before_sha256=g['before_sha256'])
        path='ai_review/pages/'+p['page']+'.json';files[path]=js(view).encode()
        index.append({'page':p['page'],'page_number':p['page_number'],'image':p['image'],'review':path,'rows':len(rows),'unassigned':len(q['unassigned']),'unbound':sum(not s['bound'] for s in rows),'local_evidence':len(evidence),'risks':q['risks'],'missing_source_slots':q['missing_source_slots'],'full_visual_review_required':True})
    index.sort(key=lambda p:p['page_number']);plan=[{'batch':i//batch_size+1,'pages':[p['page'] for p in index[i:i+batch_size]],'review_files':[p['review'] for p in index[i:i+batch_size]]} for i in range(0,len(index),batch_size)]
    files['ai_review/index.jsonl']=''.join(js(x)+'\n' for x in index).encode();files['ai_review/plan.json']=js(plan).encode()
    files['ai_review/COPY_TO_AI.txt']=('请先读根目录的 '+('START_HERE.txt' if mode=='compact' else 'GPT_PROMPT.txt')+'，再读 ai_review/plan.json 和 index.jsonl。逐批打开完整原图及逐页证据，按该协议输出可直接导回的 UTF-8 JSONL。目标为忠实原图的出版级日文，不是自动融合，不参考电子版。独立模型有分歧、拒识或疑似漏列时，必须逐组看原图盲裁，不得靠多数票或默认融合跳过。容量不足时分批返回，不把未审算作完成。全卷终审还须检查一致项、全部列及未归属项；封存后方可用电子版计分。不能读取原图或工具容量不足时只返回已核验部分，未审保持待审。\nEnglish: Read the root protocol, then the page plan and original images. Proofread every source page against its pixels, including agreement cases. Return only validated JSONL decisions for actually reviewed items; never invent IDs, readings, or approvals.').encode()
    if manual_count:
        from engine.manual_chapter_headings import INSTRUCTIONS
        files['ai_review/COPY_TO_AI.txt']+=INSTRUCTIONS.encode()
        if counter['section_number_preview']:
            files['ai_review/COPY_TO_AI.txt']+=(
                "独立编号复核：section_number_preview 是正文前的疑似节号，不是新增 OCR 票。"
                "请对照原页、手工框、ink_crop 和 landscape_crop，区分独立节号、横排章名与正文。"
                "no_compact_ocr 不等于缺字；narrow_ink_multiple_digits 提醒核对位数，不要默认删字。"
                "按原框提交一次决定，禁止根据前后编号推断。\n").encode()
    summary={'schema':'nf_publication_ai_view_v2','protocol':mode,'pages':len(index),'rows':sum(x['rows'] for x in index),'batches':len(plan),'local_evidence_counts':dict(counter),'local_collection':local_report,'glyph_crops':crop_count,'reference_included':False,'automatic_decisions':0,'files':{k:sha(v) for k,v in files.items()}}
    if manual_count:summary['manual_headings']=manual_count
    files['ai_review/manifest.json']=js(summary).encode();return summary,files


def refresh_full_view(root,*,_workspace=None,_crop_cache=None):
    from .review_ledger import load_workspace,load_ledger
    from .compact_ai import compact_page
    root,idx,digest=_workspace if _workspace is not None else load_workspace(root);_,latest=load_ledger(root/'ledger.json',root,idx,digest)
    pages=sorted(idx.values(),key=lambda p:p['page_number']);summary,files=build_view(root,pages,[compact_page(p,latest.get(p['page']),digest) for p in pages],mode='full',_crop_cache=_crop_cache)
    dest=root/'ai_review'
    if dest.exists():shutil.rmtree(dest)
    for n,b in files.items():f=root/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
    return {k:v for k,v in summary.items() if k!='files'}
