"""Compact AI transport. Local immutable workspace is the only ID/hash authority.
Never infer approval from agreement or from absent AI output. No network calls.
"""
from __future__ import annotations
import copy, json, zipfile
from pathlib import Path
from .review_roundtrip import sha, stable_sha, check_page, load_jsonl, dump_jsonl
from .review_ledger import load_workspace, load_ledger, validate_snapshot
from .evidence_triage import classify

SCHEMA='nf_compact_ai_v1'

def aliases(p):
    return ({f'r{i+1}':r for i,r in enumerate(p['rows'])},
            {f'u{i+1}':u for i,u in enumerate(p.get('unassigned',[]))},
            {f'g{i+1}':g for i,g in enumerate((p.get('fusion_binding') or {}).get('groups',[]))})

def evidence(obs, base=None, before=None, fused=None):
    texts=[]
    def ix(t):
        if t not in texts:texts.append(t)
        return texts.index(t)
    result={}
    if before is not None:result['before']=ix(before)
    if fused is not None:result['fusion']=ix(fused)
    sources=[]
    for o in obs:
        x={'index':o['index'],'raw':ix(o['raw_text'])}
        if 'slot' in o:x['slot']=o['slot']
        else:x['engine']=o['engine']
        if 'document_text' in o:
            if o['document_text']!=o['raw_text']:x['document']=ix(o['document_text'])
        else:x['document_unavailable']=True
        if 'normalized_text' in o:x['normalized']=ix(o['normalized_text'])
        if o.get('box_xyxy')!=base:x['box']=o.get('box_xyxy')
        for key in ('confidence','block_type','column_id','seeded_reuse','modified_by','consumed','raw_field_present','text_direction','native_geometry_evidence','recognition_status','recognition_error'):
            if key in o:x[key]=o[key]
        sources.append(x)
    return {**result,'texts':texts,'sources':sources}

def compact_page(p,prior,digest):
    rows,extras,groups=aliases(p);rids={v['row_id']:k for k,v in rows.items()}
    binding=p.get('fusion_binding') or {};brows=binding.get('rows',{})
    route=classify(p)
    ret={'page':p['page'],'image':p['image'],'size':p['size'],'original_image_name':p.get('original_image_name'),'ticket':stable_sha([SCHEMA,digest,p,prior]),'route':route['route'],'risks':route['reasons'],'missing_source_slots':p.get('missing_source_slots',[]),'page_types':p.get('page_types',{}),'rows':[],'unassigned':[],'groups':[]}
    old={a['row_id']:a for a in (prior or {}).get('decisions',[])}
    oldu={a['review_id']:a for a in (prior or {}).get('unassigned_decisions',[])}
    oldg={a['group_id']:a for a in (prior or {}).get('fusion_group_decisions',[])}
    def clean(a):return {k:v for k,v in a.items() if k not in {'row_id','review_id','group_id','before_sha256'}}
    for key,r in rows.items():
        b=brows.get(r['row_id']);x={'id':key,'box':r.get('box_xyxy'),'risks':r.get('risk_flags',[]),'missing_model_slots':r.get('missing_model_slots',[]),'proposals':r.get('proposals',[]),'bound':bool(b),**evidence(r['observations'],r.get('box_xyxy'),r['before'],b['target_text'] if b else None)}
        if r.get('publication_visual_only'):x['publication_visual_only']=r['publication_visual_only']
        if r['row_id'] in old:x['prior']=clean(old[r['row_id']])
        ret['rows'].append(x)
    for key,u in extras.items():
        x={'id':key,'box':u.get('crop_box_xyxy'),'reason':u.get('reason'),**evidence(u['observations'],u.get('crop_box_xyxy'))}
        if 'manual_heading' in u:
            item=copy.deepcopy(u['manual_heading'])
            item['matching_row_ids']=[rids[r] for r in item['matching_row_ids']]
            if item['after_row_id'] is not None:item['after_row_id']=rids[item['after_row_id']]
            x['manual_heading']=item
        if u['review_id'] in oldu:x['prior']=clean(oldu[u['review_id']])
        ret['unassigned'].append(x)
    for key,g in groups.items():
        x={'id':key,'rows':[rids[r] for r in g['row_ids']],'before':g['before']}
        if g['group_id'] in oldg:x['prior']=clean(oldg[g['group_id']])
        ret['groups'].append(x)
    if prior:
        ret['prior_structure']=prior.get('page_structure_review','pending')
        ret['prior_insertions']=[{**a,'after_row_id':rids[a['after_row_id']] if a['after_row_id'] is not None else None} for a in prior.get('insertions',[])]
    if prior and prior.get('ruby_reviews'):
        ret['prior_ruby_reviews']=[{**{k:v for k,v in a.items() if k not in {'reading_row_id','base_row_id'}},
                                    'reading_id':rids[a['reading_row_id']],
                                    **({'base_id':rids[a['base_row_id']]} if 'base_row_id' in a else {})} for a in prior['ruby_reviews']]
    if 'publication_page_evidence' in p:ret['publication_page_evidence']=p['publication_page_evidence']
    if 'publication_boundary_evidence' in p:ret['publication_boundary_evidence']=p['publication_boundary_evidence']
    if 'publication_edge_evidence' in p:
        uids={u['review_id']:key for key,u in extras.items()}
        ret['publication_edge_evidence']=[{**{k:v for k,v in e.items() if k!='review_id'},'id':uids[e['review_id']]} for e in p['publication_edge_evidence']]
    if 'publication_anchor_ruby_evidence' in p:
        ret['publication_anchor_ruby_evidence']=[{**{k:v for k,v in e.items() if k not in {'reading_row_id','candidate_base_row_id'}},'reading_id':rids[e['reading_row_id']],'candidate_base_id':rids[e['candidate_base_row_id']]} for e in p['publication_anchor_ruby_evidence']]
    if 'publication_ink_coverage' in p:
        cov=copy.deepcopy(p['publication_ink_coverage'])
        uids={u['review_id']:key for key,u in extras.items()}
        for region in cov.get('regions',[]):
            region['related_ids']=[uids[i] for i in region.pop('related_review_ids',[])]
        ret['publication_ink_coverage']=cov
    if 'ruby_evidence' in p:ret['ruby_evidence']=p['ruby_evidence']
    if 'findtext_geometry' in p:ret['findtext_geometry']=p['findtext_geometry']
    if 'findtext_crop_advice' in p:ret['findtext_crop_advice']=p['findtext_crop_advice']
    if 'findtext_rescue' in p:ret['findtext_rescue']=p['findtext_rescue']
    return ret

def rank(p):
    t=classify(p)
    return (-bool((p.get('fusion_binding') or {}).get('groups')),-bool(t['suspect_row_ids']),-int(t['route']=='full_page_layout_review'),-bool(p.get('missing_source_slots')),-len(t['unassigned_ids']),-len((p.get('findtext_crop_advice') or {}).get('risk_rows',[])),-len(t['missing_geometry_row_ids']),-len(t['disagreement_row_ids']))

def line(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n'

def export(root,out,count=None,*,priority=False,glyph_groups=False):
    if count is not None and (type(count) is not int or count<1):raise ValueError('count must be a positive integer or None (all pending pages)')
    root,idx,digest=load_workspace(root);_,latest=load_ledger(root/'ledger.json',root,idx,digest)
    pages=[];original=[]
    # Default: original page order. Optional risk priority keeps unattempted pages first.
    ordered=sorted(idx.values(),key=(lambda p:(p['page'] in latest,rank(p))) if priority else (lambda p:p['page_number']))
    for p in ordered:
        old=latest.get(p['page'])
        if old and validate_snapshot(p,old)['review_complete']:continue
        check_page(root,p);pages.append(compact_page(p,old,digest));original.append(p)
        if count is not None and len(pages)>=count:break
    if not pages:raise ValueError('no pending pages')
    manifest={'schema':SCHEMA,'workspace_manifest_sha256':digest,'pages':[p['page'] for p in pages],'tickets':{p['page']:p['ticket'] for p in pages},'engines':json.loads((root/'manifest.json').read_text(encoding='utf-8')).get('engines',[]),'selection':'risk_priority' if priority else 'page_order','reference_included':False}
    # One full resolution original per page, not duplicated for every row.
    instructions=''
    if any('manual_heading' in u for p in pages for u in p['unassigned']):
        from engine.manual_chapter_headings import INSTRUCTIONS
        instructions=INSTRUCTIONS
    payload=''.join(map(line,pages));manifest['compact_sha256']=sha(payload.encode())
    sidefiles={}
    if glyph_groups:
        from .glyph_review_groups import native_sidecar
        manifest['glyph_review'],sidefiles=native_sidecar(root,original,pages)
    from .publication_ai import build_view
    ai_report, ai_files=build_view(root,original,pages,all_pages=idx.values(),mode='compact')
    sidefiles.update(ai_files)
    manifest['publication_view_schema']=ai_report['schema']
    if len(line(manifest).encode())>1024*1024 or len(payload.encode())>64*1024**2:
        raise ValueError('精简证据超过安全字节限制；可用显式 count 分批，不会静默截断')
    out=Path(out)
    with out.open('xb') as f:
        try:
            with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
                z.writestr('batch_manifest.json',line(manifest));z.writestr('pages.jsonl',payload);z.writestr('START_HERE.txt',Path(__file__).with_name('COMPACT_AI_PROMPT.txt').read_text(encoding='utf-8')+instructions+('\n若存在 glyph_review/groups.jsonl，仅作重复字形的视觉证据；成员保留各自语境，仍按原 row ID 明确返回每行裁决。不必提交额外字形核准，不得根据组自动替换或确认整行。\n' if glyph_groups else ''))
                for name,data in sidefiles.items():z.writestr(name,data)
                for p in original:z.write(root/p['image'],p['image'])
        except BaseException:
            f.close();out.unlink(missing_ok=True);raise
    return {'pages':len(pages),'rows':sum(len(p['rows']) for p in pages),'observations':sum(len(r['sources']) for p in pages for r in p['rows']+p['unassigned']),'compact_text_bytes':len(payload.encode()),'original_text_bytes':sum(len(line(p).encode()) for p in original),'ai_publication_view':{k:v for k,v in ai_report.items() if k!='files'},**({'glyph_review':manifest['glyph_review']} if glyph_groups else {})}

def fields(obj,allowed):
    if not isinstance(obj,dict) or set(obj)-set(allowed):raise ValueError('unknown compact decision fields')

def array(obj,key):
    a=obj.get(key,[])
    if not isinstance(a,list):raise ValueError('expected array: '+key)
    return a

def text_reason(a):
    s=a.get('reason')
    if not isinstance(s,str) or not s.strip():raise ValueError('explicit visual reason required')
    return s

def merge(p,prior,a,ticket):
    fields(a,('page','ticket','structure','rows','insertions','unassigned','groups','ruby_reviews'))
    if a.get('ticket')!=ticket or a.get('page')!=p['page']:raise ValueError('stale page ticket')
    rows,extras,groups=aliases(p)
    d=copy.deepcopy(prior) if prior else {k:p[k] for k in ('page','source_sha256','rows_sha256')}
    if 'structure' in a:
        if d.get('page_structure_review')=='confirmed' and a['structure']!='confirmed':raise ValueError('confirmed structure revision requires full protocol')
        d['page_structure_review']=a['structure']
    def apply_items(key,field,mapping,idkey,translate,uncertain_key):
        if key not in a:return
        old={v[idkey]:v for v in d.get(field,[])};seen=set()
        for item in array(a,key):
            if not isinstance(item,dict) or item.get('id') not in mapping or item['id'] in seen:raise ValueError('unknown or duplicate alias: '+key)
            seen.add(item['id']);source=mapping[item['id']];v=translate(source,item);ident=v[idkey]
            if ident in old and old[ident]!=v and old[ident].get(uncertain_key)!='uncertain':raise ValueError('confirmed decision revision requires full protocol')
            old[ident]=v
        d[field]=list(old.values())
    def row(r,x):
        fields(x,('id','action','after','reason','role'));action=x.get('action');role=x.get('role','body')
        if action in {'keep','uncertain'}:
            if 'after' in x and x['after']!=r['before']:raise ValueError('silent text change')
            after=r['before']
        elif action=='replace':after=x.get('after')
        else:raise ValueError('bad row action')
        reason=text_reason(x) if action!='keep' or role!='body' else x.get('reason','AI explicit keep; visual accuracy not machine certified')
        return {'row_id':r['row_id'],'before_sha256':r['before_sha256'],'action':action,'after':after,'reason':reason,**({'role':role} if role!='body' else {})}
    def extra(u,x):
        fields(x,('id','status','reason','insertion_id'))
        return {'review_id':u['review_id'],'status':x.get('status'),'reason':text_reason(x),**({'insertion_id':x['insertion_id']} if 'insertion_id' in x else {})}
    def group(g,x):
        fields(x,('id','action','after','reason'));action=x.get('action');after=x.get('after',g['before'])
        return {'group_id':g['group_id'],'before_sha256':g['before_sha256'],'action':action,'after':after,'reason':text_reason(x)}
    apply_items('rows','decisions',rows,'row_id',row,'action')
    if 'ruby_reviews' in a:
        old={v['reading_row_id']:v for v in d.get('ruby_reviews',[])};seen=set()
        for x in array(a,'ruby_reviews'):
            fields(x,('reading_id','base_id','action','base','offset','reading','reason'))
            rid=x.get('reading_id')
            if rid not in rows or rid in seen:raise ValueError('unknown or duplicate Ruby alias')
            seen.add(rid)
            v={'reading_row_id':rows[rid]['row_id'],'action':x.get('action'),'reason':text_reason(x)}
            if 'base_id' in x:
                if x['base_id'] not in rows:raise ValueError('unknown Ruby base alias')
                v['base_row_id']=rows[x['base_id']]['row_id']
            for k in ('base','offset','reading'):
                if k in x:v[k]=x[k]
            ident=v['reading_row_id']
            if ident in old and old[ident]!=v and old[ident]['action']!='uncertain':raise ValueError('confirmed Ruby revision requires full protocol')
            old[ident]=v
        d['ruby_reviews']=list(old.values())

    if 'insertions' in a:
        old={v['insertion_id']:v for v in d.get('insertions',[])};seen=set()
        for x in array(a,'insertions'):
            fields(x,('insertion_id','after_row_id','text','box_xyxy','reason','role'))
            iid=x.get('insertion_id');anchor=x.get('after_row_id')
            if not isinstance(iid,str) or not iid or iid in seen or iid in old or 'after_row_id' not in x or (anchor is not None and anchor not in rows):raise ValueError('invalid or duplicate insertion')
            seen.add(iid);old[iid]={**x,'after_row_id':rows[anchor]['row_id'] if anchor else None}
        d['insertions']=list(old.values())
    apply_items('unassigned','unassigned_decisions',extras,'review_id',extra,'status')
    apply_items('groups','fusion_group_decisions',groups,'group_id',group,'action')
    validate_snapshot(p,d)
    return d

def pending_items(p,d):
    """Explicit list of remaining visual-review items, never inference of correctness."""
    d=d or {};rows,extras,groups=aliases(p)
    rd={a['row_id']:a for a in d.get('decisions',[])}
    ud={a['review_id']:a for a in d.get('unassigned_decisions',[])}
    gd={a['group_id']:a for a in d.get('fusion_group_decisions',[])}
    ruby={a['reading_row_id']:a['action'] for a in d.get('ruby_reviews',[])}
    ruby_candidates={a['reading_row_id'] for a in p.get('publication_anchor_ruby_evidence',[])}
    return {'page':p['page'],'unreviewed_rows':[k for k,r in rows.items() if r['row_id'] not in rd and ruby.get(r['row_id'])!='bind'],
            'pending_ruby':[k for k,r in rows.items() if r['row_id'] in ruby_candidates and ruby.get(r['row_id']) in (None,'uncertain')],
            'uncertain_rows':[k for k,r in rows.items() if rd.get(r['row_id'],{}).get('action')=='uncertain'],
            'pending_unassigned':[k for k,u in extras.items() if ud.get(u['review_id'],{}).get('status') in (None,'uncertain')],
            'pending_groups':[k for k,g in groups.items() if gd.get(g['group_id'],{}).get('action') in (None,'uncertain')],
            'structure':d.get('page_structure_review','pending')}

def _verify_publication_view(z, batch_manifest, root, idx, packets, crop_cache):
    """Bind the actual AI-facing v2 files to independently reconstructed data."""
    from .publication_ai import build_view
    names = {n for n in z.namelist() if n.startswith('ai_review/')}
    declaration = batch_manifest.get('publication_view_schema')
    if not names and declaration is None:
        if any('manual_heading' in x for p in packets for x in p['unassigned']):
            raise ValueError('缺失必审章标题框原图证据')
        return 'legacy_no_view'  # pre-R12: canonical page / image checks still apply
    mf = 'ai_review/manifest.json'
    if mf not in names or z.getinfo(mf).file_size > 16 * 1024**2:
        raise ValueError('缺少或无法读取 AI 人读证据清单')
    stored = json.loads(z.read(mf))
    version = stored.get('schema')
    if declaration not in (None, version) or version != 'nf_publication_ai_view_v2':
        raise ValueError('不支持或不匹配的 AI 人读证据格式')
    expected, files = build_view(root, [idx[p['page']] for p in packets], packets,
                                 all_pages=idx.values(), mode='compact', _crop_cache=crop_cache)
    digests = stored.get('files')
    if (names != set(files) or not isinstance(digests, dict) or set(digests) != set(expected['files'])
            or {k:v for k,v in stored.items() if k!='files'} != {k:v for k,v in expected.items() if k!='files'}):
        raise ValueError('AI 人读证据目录与本地工作区不一致')
    for name, data in files.items():
        if name == mf:
            continue
        actual_size = z.getinfo(name).file_size
        image = name.startswith('ai_review/glyphs/') and name.endswith('.png')
        if actual_size != len(data) and not image:
            raise ValueError('AI 人读证据与本地工作区不一致: ' + name)
        # Different Pillow/zlib builds may legitimately encode identical pixels
        # differently. Enforce a read bound before decoding this optional case.
        if actual_size > max(1024**2, 2 * len(data) + 65536):
            raise ValueError('AI 人读证据大小异常: ' + name)
        raw = z.read(name)
        if sha(raw) != digests[name]:
            raise ValueError('AI 人读证据文件校验失败: ' + name)
        if raw == data:
            continue
        if image:
            from PIL import Image
            from io import BytesIO
            with Image.open(BytesIO(data)) as wanted, Image.open(BytesIO(raw)) as got:
                if (got.format == 'PNG' and got.size == wanted.size and
                        getattr(got, 'n_frames', 1) == 1 and
                        got.convert('RGBA').tobytes() == wanted.convert('RGBA').tobytes()):
                    continue
        raise ValueError('AI 人读证据与本地工作区不一致: ' + name)
    return 'verified_v2'


def convert(root,batch,answer,canonical,*,_workspace=None,_crop_cache=None):
    root,idx,digest=_workspace if _workspace is not None else load_workspace(root);ledger,latest=load_ledger(root/'ledger.json',root,idx,digest)
    if Path(answer).stat().st_size>64*1024**2:raise ValueError('AI answer exceeds size limit')
    ds=load_jsonl(answer)
    if not ds or any(not isinstance(d,dict) for d in ds) or len({d.get('page') for d in ds})!=len(ds):raise ValueError('empty, duplicate, or out-of-batch answer')
    submitted={d.get('page') for d in ds}
    histories={}
    for event in ledger['events']:
        for d in event['decisions']:histories.setdefault(d['page'],[]).append(d)
    with zipfile.ZipFile(batch) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate batch ZIP members')
        if z.getinfo('batch_manifest.json').file_size>1024*1024 or z.getinfo('pages.jsonl').file_size>64*1024**2:raise ValueError('compact batch exceeds size limit')
        m=json.loads(z.read('batch_manifest.json'));raw=z.read('pages.jsonl')
        if m.get('schema')!=SCHEMA or m.get('workspace_manifest_sha256')!=digest or m.get('compact_sha256')!=sha(raw) or m.get('reference_included') is not False:raise ValueError('wrong compact batch')
        packets=[json.loads(x) for x in raw.splitlines() if x.strip()];pages=m['pages']
        if not pages or len(pages)>len(idx) or not set(pages)<=set(idx) or len(set(pages))!=len(pages) or [p['page'] for p in packets]!=pages or set(m['tickets'])!=set(pages):raise ValueError('batch inventory mismatch')
        if not submitted<=set(pages):raise ValueError('empty, duplicate, or out-of-batch answer')
        for p in packets:
            page=p['page'];source=idx[page];check_page(root,source)
            # A batch may be delivered in multiple responses. Only pages being
            # submitted must match the latest snapshot. Other pages may match
            # any genuine historic snapshot, never an arbitrary edited packet.
            priors=[latest.get(page)] if page in submitted else [None,*histories.get(page,[])]
            valid=any(compact_page(source,prior,digest)==p for prior in priors)
            if not valid or m['tickets'][page]!=p['ticket'] or z.getinfo(source['image']).file_size!=(root/source['image']).stat().st_size or sha(z.read(source['image']))!=source['source_sha256']:raise ValueError('stale or modified compact evidence: '+page)
        publication_view = _verify_publication_view(z,m,root,idx,packets,_crop_cache)
        if 'glyph_review' in m:
            from .glyph_review_groups import native_sidecar
            expected,files=native_sidecar(root,[idx[p['page']] for p in packets],packets)
            names={n for n in z.namelist() if n.startswith('glyph_review/')}
            if m['glyph_review']!=expected or names!=set(files) or any(z.getinfo(n).file_size!=len(data) or z.read(n)!=data for n,data in files.items()):raise ValueError('modified glyph review evidence')
        elif any(n.startswith('glyph_review/') for n in z.namelist()):raise ValueError('unbound glyph review evidence')
    out=[];revisions={}
    for a in ds:
        page=a['page'];old=latest.get(page);new=merge(idx[page],old,a,m['tickets'][page]);out.append(new)
        if old and stable_sha(old)!=stable_sha(new):revisions[page]=stable_sha(old)
    dump_jsonl(canonical,out)
    newest={**latest,**{d['page']:d for d in out}}
    return revisions,{'publication_view_verification':publication_view,'batch_pages':len(pages),'returned_pages':len(ds),'omitted_pages':sorted(set(pages)-{d['page'] for d in ds}),'returned_complete_pages':sum(validate_snapshot(idx[d['page']],d)['review_complete'] for d in out),'pending_by_page':[pending_items(idx[page],newest.get(page)) for page in pages]}
