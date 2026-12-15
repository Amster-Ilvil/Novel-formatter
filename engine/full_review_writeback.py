"""R10: explicit, snapshot-bound review writeback. No fuzzy matching or live mutation.

A locally retained export is the trust anchor, not the returned ZIP's self hashes.
Row decisions select the complete physical-row text; uncertain/unbound rows never
rewrite a fused block. Exact segmentation only, except a unique one-row lineage.
"""
from __future__ import annotations
import collections, copy, json, math, re, tempfile, zipfile, posixpath
from pathlib import Path
from xml.etree import ElementTree as ET
from urllib.parse import unquote
from models.document import Block, BlockType, BoundingBox
from engine.full_review_tools.review_roundtrip import sha, stable_sha, check_page
from engine.full_review_tools import review_ledger
from engine.ruby_anchor_core import reanchor_unchanged_base_by_edit_span, migrate_base_by_edit_span

BODY={BlockType.PARAGRAPH,BlockType.DIALOGUE,BlockType.CHAPTER,BlockType.SECTION}

def target_digest(doc): return stable_sha(doc.to_dict())

def _rect(region,size):
    try:
        x,y,w,h=map(float,region['bbox']); W,H=size
        v=(x*W,y*H,(x+w)*W,(y+h)*H)
        if not all(math.isfinite(n) for n in v): return None
        if not (0<=v[0]<v[2]<=W+1e-5 and 0<=v[1]<v[3]<=H+1e-5):return None
        return [math.floor(v[0]+1e-7),math.floor(v[1]+1e-7),min(W,math.ceil(v[2]-1e-7)),min(H,math.ceil(v[3]-1e-7))]
    except (TypeError,ValueError,KeyError):return None

def _split_exact(text,rows):
    # A bounded dynamic search; only a unique set of physical boundaries wins.
    if len(rows)>64 or len(text)>12000:return None
    paths={0:[()]}
    for row in rows:
        choices={row['before']}
        for o in row['observations']:choices.update((o['document_text'],o['raw_text']))
        from engine.column_sentence_reflow import normalize_column_text
        choices.update(normalize_column_text(x) for x in tuple(choices))
        choices={x for x in choices if x}
        nxt={}
        for start,spans in paths.items():
            for s in choices:
                if not text.startswith(s,start):continue
                end=start+len(s); bucket=nxt.setdefault(end,[])
                for path in spans:
                    v=path+((start,end),)
                    if v not in bucket and len(bucket)<2:bucket.append(v)
        paths=nxt
        if not paths:return None
    found=paths.get(len(text),[])
    return list(found[0]) if len(found)==1 else None

def bind_pages(pages,doc):
    """Map complete physical columns to unique fused block spans using exact source IDs/geometry."""
    if str(doc.metadata.source_engine)!='multi_ocr_fusion':raise ValueError('须选择正式多模型融合快照，而非单模型或 Formatter 重排稿')
    bynum={int(p['page_number']):p for p in pages}; dp={int(p.page_no):p for p in doc.pages}
    if len(bynum)!=len(pages) or len(dp)!=len(doc.pages) or set(bynum)!=set(dp):raise ValueError('融合稿与证据工作区页清单不同')
    for n,p in bynum.items():
        if not dp[n].image_path or sha(Path(dp[n].image_path).read_bytes())!=p['source_sha256']:raise ValueError(f'融合稿原图身份不一致: {n}')
    if len({b.id for b in doc.blocks})!=len(doc.blocks) or any(not b.id for b in doc.blocks):raise ValueError('融合稿正文ID重复或缺失')
    source_index=collections.defaultdict(list); row_page={}; row_index={}; page_order={n:i for i,n in enumerate(sorted(bynum))}
    for p in pages:
        for row in p['rows']:
            rid=row['row_id'];row_page[rid]=p;row_index[rid]=row
            for o in row['observations']:
                if o['block_id']:source_index[o['block_id']].append((row,o))
    proposed={}; used=collections.Counter(); issues=[]
    def source_ids(block):
        m=block.metadata or {}
        if m.get('full_review_physical_lineage') and all(p.get('shared_column_geometry_review') for p in pages):
            from engine.shared_column_geometry import column_evidence_id
            lineage=m['full_review_physical_lineage']
            return [str(v.get('evidence_id') or '') for v in lineage if v.get('parent_block_id') in (m.get('multi_ocr_source_block_ids') or []) and v.get('evidence_id')==column_evidence_id(v.get('parent_block_id'),v.get('column_id'))]
        return m.get('multi_ocr_source_block_ids') or []
    # Include even invalid lineage in the collision inventory.
    for b in doc.blocks:
        if b.type not in BODY or (b.metadata or {}).get("consumed"):continue
        linked={r["row_id"] for sid in source_ids(b) for r,o in source_index.get(str(sid),[])}
        used.update(linked)
    for b in doc.blocks:
        if b.type not in BODY or (b.metadata or {}).get('consumed'):continue
        m=b.metadata or {}; ids=source_ids(b); regions=m.get('ocr_review_regions') or []
        if m.get('ocr_review_lineage_missing') or m.get('ocr_review_lineage_approximate') or not ids or len(ids)!=len(regions):
            issues.append({'block_id':b.id,'reason':'missing_or_approximate_lineage'});continue
        rows=[];valid=True
        for sid,reg in zip(ids,regions):
            hits=source_index.get(str(sid),[])
            if len(hits)!=1:valid=False;break
            row,o=hits[0];p=row_page[row['row_id']]
            if reg.get('page')!=p['page_number'] or not o.get('box_xyxy') or _rect(reg,p['size'])!=o['box_xyxy'] or (reg.get('column_id') and o.get('column_id')!=reg['column_id']):valid=False;break
            rows.append(row)
        if not valid or len({r['row_id'] for r in rows})!=len(rows):
            issues.append({'block_id':b.id,'reason':'source_id_geometry_not_unique'});continue
        # A page-spanning sentence is valid only at an exact page-end/page-start
        # transition in the complete locked inventory, with no intervening page.
        coords=[(row_page[r['row_id']]['page_number'],r['index']) for r in rows]
        def adjacent(a,c):
            if a[0]==c[0]:return c[1]==a[1]+1
            return page_order[c[0]]==page_order[a[0]]+1 and a[1]==len(bynum[a[0]]['rows'])-1 and c[1]==0
        if any(not adjacent(a,c) for a,c in zip(coords,coords[1:])):
            issues.append({'block_id':b.id,'reason':'nonconsecutive_columns'});continue
        proposed[b.id]=(b,rows)
    result={p['page']:{'rows':{},'unbound_rows':[],'groups':[]} for p in pages}
    for bid,(b,rows) in proposed.items():
        if any(used[r['row_id']]!=1 for r in rows):issues.append({'block_id':bid,'reason':'source_row_shared_by_blocks'});continue
        spans=_split_exact(b.text,rows)
        if spans is None:
            # Complete, uniquely sourced block, but the row boundaries cannot be
            # proven. Offer a separate whole-block decision ONLY on one page.
            rid=[r['row_id'] for r in rows];page_ids={row_page[x]['page'] for x in rid}
            issue={'block_id':bid,'reason':'ambiguous_text_segmentation','row_ids':rid,'target_text':b.text}
            if len(page_ids)==1:
                page=next(iter(page_ids));g={'block_id':bid,'row_ids':rid,'before':b.text,'before_sha256':sha(b.text.encode()),'reason':'whole_block_boundary_review'}
                g['group_id']=stable_sha({'page':page,'group':g});result[page]['groups'].append(g);issue['group_id']=g['group_id']
            issues.append(issue);continue
        for r,(start,end) in zip(rows,spans):
            result[row_page[r['row_id']]['page']]['rows'][r['row_id']]={'block_id':bid,'span':[start,end],'target_text':b.text[start:end],'block_text_sha256':sha(b.text.encode())}
    for p in pages:
        entry=result[p['page']];entry['unbound_rows']=[r['row_id'] for r in p['rows'] if r['row_id'] not in entry['rows']]
    return result,issues

def _ruby_sync(block,old,new):
    """Map original Ruby spans through edits; archive unresolved pairs, never invent readings."""
    m=block.metadata; original=copy.deepcopy(m.get('ruby_annotations') or [])
    marked=m.get('ruby_aozora') or ''
    if not original and marked:
        # Legacy markup has no reliable immutable offset evidence. Preserve for review.
        m['full_review_pending_ruby']=[{'legacy_markup':marked,'reason':'legacy_without_anchor'}]
        for k in ('ruby_aozora','ruby_annotations'):m.pop(k,None)
        m['ruby_preserved']=False;m['ruby_pair_count']=0
        return {'retained':0,'migrated':0,'pending':1}
    if not original:return {'retained':0,'migrated':0,'pending':0}
    used=[]; placements=[]; kept=[]; pending=[]; migrated=0
    for ann in original:
        mapped=reanchor_unchanged_base_by_edit_span(old,new,ann,used)
        if mapped is None:mapped=migrate_base_by_edit_span(old,new,ann,used,require_base_evidence=True)
        if mapped is None:
            pending.append({'annotation':ann,'reason':'unresolved_edit_span','before_text':old});continue
        a=copy.deepcopy(mapped['annotation']);pos=int(mapped['position']);base=a['base'];reading=a['reading'];end=pos+len(base)
        if new[pos:end]!=base or not reading or any(pos<e and s<end for s,e in used):
            pending.append({'annotation':ann,'reason':'invalid_or_overlapping_span','before_text':old});continue
        if base!=ann.get('base'):migrated+=1
        a.update(source_offset=pos,source_occurrence=new[:pos].count(base),left_context=new[max(0,pos-18):pos],right_context=new[end:end+18],anchor_version=max(4,int(a.get('anchor_version',1) or 1)))
        used.append((pos,end));placements.append((pos,end,f'｜{base}《{reading}》'));kept.append(a)
    rendered=new
    for s,e,v in sorted(placements,reverse=True):rendered=rendered[:s]+v+rendered[e:]
    m['full_review_ruby_source']=original;m['ruby_annotations']=kept;m['ruby_pair_count']=len(kept);m['ruby_preserved']=bool(kept)
    if kept:m['ruby_aozora']=rendered
    else:m.pop('ruby_aozora',None)
    if pending:m['full_review_pending_ruby']=pending
    return {'retained':len(kept),'migrated':migrated,'pending':len(pending)}

def _split_reviewed_heading(block, changes, row_bind, row_pages, confirmed_pages):
    """Only split a leading heading with complete exact same-page decisions.

    Refuse Ruby-bearing blocks and any incomplete/ambiguous lineage. Original
    first ID survives; new body ID is deterministic. Evidence remains in the
    locked source snapshot; each output block has its own precise source region.
    """
    changes=sorted(changes,key=lambda x:x[0]['span'][0])
    m=block.metadata or {}; ids=m.get('multi_ocr_source_block_ids') or []; regions=m.get('ocr_review_regions') or []
    if block.type!=BlockType.PARAGRAPH or block.image_path or block.image_anchor or any('ruby' in k.lower() and v for k,v in m.items()):return None
    if len(changes)<2 or len(ids)!=len(changes) or len(regions)!=len(changes):return None
    if changes[0][1].get('role')!='chapter_heading' or any(a.get('role')=='chapter_heading' for _,a in changes[1:]):return None
    if any(a.get('group_row_ids') or not a.get('after','').strip() for _,a in changes):return None
    spans=[v['span'] for v,a in changes];rids=[a['row_id'] for v,a in changes]
    if set(rids)!={rid for rid,v in row_bind.items() if v['block_id']==block.id}:return None
    pages={row_pages.get(rid) for rid in rids}
    if pages!={block.page} or block.page not in confirmed_pages or any(r.get('page')!=block.page for r in regions):return None
    if spans[0][0]!=0 or spans[-1][1]!=len(block.text) or any(a[1]!=b[0] for a,b in zip(spans,spans[1:])):return None
    result=[]
    for indices,kind in (([0],BlockType.CHAPTER),(list(range(1,len(changes))),BlockType.PARAGRAPH)):
        part=copy.deepcopy(block);part.type=kind;part.text=''.join(changes[i][1]['after'] for i in indices);part.ocr_raw=''.join(changes[i][0]['target_text'] for i in indices)
        if kind!=BlockType.CHAPTER:part.id='r12-'+stable_sha([block.id,[rids[i] for i in indices]])
        regs=[copy.deepcopy(regions[i]) for i in indices]; boxes=[r['bbox'] for r in regs];x=min(b[0] for b in boxes);y=min(b[1] for b in boxes);X=max(b[0]+b[2] for b in boxes);Y=max(b[1]+b[3] for b in boxes);part.bbox=BoundingBox(x,y,X-x,Y-y)
        cids=[r.get('column_id','') for r in regs];texts=[changes[i][1]['after'] for i in indices];part.modified_by='full_review_r12';part.chapter_index=0
        part.metadata={'full_review_split_from':block.id,'full_review_applied_rows':[rids[i] for i in indices],'multi_ocr_source_block_ids':[ids[i] for i in indices],'multi_ocr_column_ids':cids,'ocr_review_regions':regs,'ocr_review_layout':'column_sentence','ocr_review_column_count':len(regs),'column_count':len(regs),'source_pages':[block.page],'source_column_ids':cids,'source_column_texts':texts,'last_column_text':texts[-1],'sentence_terminal':bool(re.search(r'[。！？!?」』]$',part.text))}
        result.append(part)
    return result

def apply_bound(original_root,returned_root,target):
    """Validate returned ledger against separately retained original export and local target."""
    original_root=Path(original_root);returned_root=Path(returned_root)
    _,orig,digest=review_ledger.load_workspace(original_root)
    _,idx,ret_digest=review_ledger.load_workspace(returned_root)
    if digest!=ret_digest:raise ValueError('返回工作区不是原始锁定导出；禁止写回')
    manifest=json.loads((original_root/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('fusion_target_sha256')!=target_digest(target):raise ValueError('融合快照已变更或旧工作区未绑定；请重新导出')
    for p in orig.values():check_page(original_root,p)
    for p in idx.values():check_page(returned_root,p)
    bindings,issues=bind_pages(list(orig.values()),target)
    for page,p in orig.items():
        if p.get('fusion_binding')!=bindings[page]:raise ValueError('原始融合绑定不一致')
    _,latest=review_ledger.load_ledger(returned_root/'ledger.json',returned_root,idx,ret_digest)
    doc=target.snapshot_clone();doc.repo=None;doc.commit_id=None
    byid={b.id:b for b in doc.blocks}; resolved_groups=set(); group_applied_rows=set(); positions={b.id:i for i,b in enumerate(doc.blocks)}; row_bind={}; edits=collections.defaultdict(list); pending=[]; completed=0; total_rows=0; inserts=collections.defaultdict(list); inserted=[]
    for page,p in orig.items():
        d=latest.get(page,{k:p[k] for k in ('page','source_sha256','rows_sha256')});state=review_ledger.validate_snapshot(p,d)
        completed+=bool(state['review_complete']);total_rows+=len(p['rows'])
        row_bind.update(bindings[page]['rows']);rows={r['row_id']:r for r in p['rows']}
        groups={g['group_id']:g for g in bindings[page]['groups']}
        group_covered=set()
        for a in d.get('fusion_group_decisions',[]):
            if a['action']=='uncertain':continue
            g=groups[a['group_id']];resolved_groups.add(g['group_id']);group_covered.update(g['row_ids']);group_applied_rows.update(g['row_ids'])
            v={'block_id':g['block_id'],'span':[0,len(g['before'])],'target_text':g['before'],'block_text_sha256':g['before_sha256']}
            edits[g['block_id']].append((v,{**a,'row_id':g['group_id'],'group_row_ids':g['row_ids']}))
        for a in d.get('decisions',[]):
            if a['action']=='uncertain':continue
            rid=a['row_id'];
            if rid in group_covered:continue
            bound=bindings[page]['rows'].get(rid)
            if not bound:pending.append({'page':page,'row_id':rid,'reason':'unbound_decision','decision':a});continue
            edits[bound['block_id']].append((bound,a))
        for insertion in d.get('insertions',[]):
            # Insert only at a proven inter-block boundary. An insertion within a
            # merged sentence or at an unknown/unbound boundary stays pending.
            a=insertion['after_row_id']; order=[r['row_id'] for r in p['rows']]; n=0 if a is None else order.index(a)+1
            left=bindings[page]['rows'].get(order[n-1]) if n else None
            right=bindings[page]['rows'].get(order[n]) if n<len(order) else None
            ok=d.get('page_structure_review')=='confirmed' and bool(left or right)
            if n and left is None:ok=False
            if n<len(order) and right is None:ok=False
            if left and left['span'][1]!=len(byid[left['block_id']].text):ok=False
            if right and right['span'][0]!=0:ok=False
            if left and right and positions[left['block_id']]+1!=positions[right['block_id']]:ok=False
            pos=positions[right['block_id']] if right else positions[left['block_id']]+1 if left else -1
            # A page-edge insertion cannot cross an unbound same-page block.
            if n==0 and pos>0 and doc.blocks[pos-1].page==p['page_number']:ok=False
            if n==len(order) and 0<=pos<len(doc.blocks) and doc.blocks[pos].page==p['page_number']:ok=False
            def overlap(box):
                x,y,X,Y=insertion['box_xyxy'];l,t,r,b=box
                return max(0,min(X,r)-max(x,l))*max(0,min(Y,b)-max(y,t)) / max(1,(X-x)*(Y-y))
            if any(r.get('box_xyxy') and overlap(r['box_xyxy'])>.15 for r in p['rows']):ok=False
            if any(x['page']==page and overlap(x['insertion']['box_xyxy'])>.15 for x in inserted):ok=False
            if not ok:pending.append({'page':page,'reason':'insertion_needs_structure_review','insertion':insertion});continue
            iid='r10-'+stable_sha({'page':page,'source_sha256':p['source_sha256'],'insertion':insertion})
            if iid in byid or any(b.id==iid for b in inserts[pos]):raise ValueError('duplicate insertion identity')
            box=BoundingBox.from_pixels(*insertion['box_xyxy'],*p['size'])
            block=Block(BlockType.CHAPTER if insertion.get('role')=='chapter_heading' else BlockType.PARAGRAPH,text=insertion['text'],page=p['page_number'],bbox=box,id=iid,modified_by='full_review_r10',metadata={'full_review_insertion':insertion,'source_sha256':p['source_sha256']})
            inserts[pos].append(block);inserted.append({'block_id':iid,'page':page,'insertion':insertion})
    records=[]; applied=0; ruby=collections.Counter(); splits={}; row_pages={r['row_id']:p['page_number'] for p in orig.values() for r in p['rows']}; confirmed_pages={p['page_number'] for page,p in orig.items() if latest.get(page,{}).get('page_structure_review')=='confirmed'}
    for bid,changes in edits.items():
        b=byid[bid];old=b.text;new=old
        if any(sha(old.encode())!=v['block_text_sha256'] or old[slice(*v['span'])]!=v['target_text'] for v,a in changes):raise ValueError('融合区间过期')
        # Section conversion requires a single complete physical row, not one fragment of a sentence.
        heads=[(v,a) for v,a in changes if a.get('role')=='chapter_heading']
        if heads and (len(changes)!=1 or heads[0][0]['span']!=[0,len(old)]):
            parts=_split_reviewed_heading(b,changes,row_bind,row_pages,confirmed_pages)
            if parts is not None:
                if parts[1].id in byid or any(parts[1].id==x.id for pair in splits.values() for x in pair):raise ValueError('duplicate split identity')
                splits[bid]=parts;applied+=len(changes)
                records.append({'block_id':bid,'before':old,'after':''.join(x.text for x in parts),'decisions':[a for _,a in changes],'heading':True,'split_block_ids':[x.id for x in parts]});continue
            pending.extend({'block_id':bid,'row_id':a['row_id'],'reason':'heading_spans_merged_block','decision':a} for _,a in changes);continue
        for v,a in sorted(changes,key=lambda x:x[0]['span'][0],reverse=True):
            s,e=v['span'];new=new[:s]+a['after']+new[e:];applied+=len(a.get('group_row_ids') or [a['row_id']])
        if new!=old:
            if not b.ocr_raw:b.ocr_raw=old
            b.text=new;b.modified_by='full_review_r10'
            rr=_ruby_sync(b,old,new);ruby.update(rr)
            # A new authoritative text invalidates old per-sentence UI projection.
            # Retain prior evidence in an explicit audit, not as an active text source.
            md=b.metadata
            if 'ocr_review_sentence_groups' in md:md['full_review_previous_sentence_groups']=md.pop('ocr_review_sentence_groups')
            ids=md.get('source_column_ids') or []
            if ids:
                md['source_column_texts']=['']*(len(ids)-1)+[new];md['last_column_text']=new
                md['source_column_terminal_flags']=[False]*(len(ids)-1)+[bool(re.search(r'[。！？!?」』]$',new))]
            md['sentence_terminal']=bool(re.search(r'[。！？!?」』]$',new))
        if heads:b.type=BlockType.CHAPTER
        b.metadata['full_review_applied_rows']=[rid for _,a in changes for rid in a.get('group_row_ids',[a['row_id']])]
        records.append({'block_id':bid,'before':old,'after':new,'decisions':[a for _,a in changes],'heading':bool(heads)})
    if inserts or splits:
        doc.blocks=[b for i in range(len(doc.blocks)+1) for b in (inserts[i]+(splits.get(doc.blocks[i].id,[doc.blocks[i]]) if i<len(doc.blocks) else []))]
        # Ordering changes only after explicit recovered insertion.
        order_in_page=collections.Counter()
        for i,b in enumerate(doc.blocks):
            b.reading_order=i;b.order_in_page=order_in_page[b.page];order_in_page[b.page]+=1
    from engine.publication_ruby_review import validate_reviews,attach
    ruby_records=[]
    for page,p in orig.items():
        approvals,_=validate_reviews(p,latest.get(page,{}))
        for a in approvals:
            ruby_records.append(attach(doc,p,a,byid))
    total_bound=sum(len(x['rows']) for x in bindings.values())
    # Every unbound row and unsupported insertion remains a publication blocker.
    report={'schema':'nf_full_review_writeback_v1','target_sha256':target_digest(target),'workspace_sha256':digest,'pages':len(orig),'review_complete_pages':completed,'rows':total_rows,'bound_rows':total_bound,'resolved_group_rows':len(group_applied_rows),'resolved_groups':len(resolved_groups),'applied_decisions':applied,'changed_blocks':sum(x['before']!=x['after'] or bool(x.get('split_block_ids')) for x in records),'split_blocks':len(splits),'ruby':dict(ruby),'binding_issues':issues,'pending_writeback':pending,'records':records,'inserted_blocks':inserted,'ruby_bindings':ruby_records,'status':'REVIEW_DRAFT_NOT_PUBLICATION'}
    report['publication_blockers']={'unreviewed_pages':len(orig)-completed,'unbound_rows':total_rows-total_bound-len(group_applied_rows),'unbound_blocks':sum(i.get('group_id') not in resolved_groups for i in issues),'unapplied_decisions':len(pending),'unresolved_ruby':sum(len((b.metadata or {}).get('full_review_pending_ruby') or []) for b in doc.blocks),'ruby_visual_review_not_certified':int(bool(getattr(doc.metadata,'ruby_preservation_enabled',False))),'manual_publication_signoff_required':1}
    # No automatic claim that a reviewed book has been typeset or visually verified.
    doc.metadata.full_review_writeback={k:v for k,v in report.items() if k not in ('records','binding_issues','pending_writeback','inserted_blocks')}
    return doc,report

def _plain_spine(path):
    """Read actual spine text excluding rt/rp and non-spine navigation."""
    def local(tag):return tag.rsplit('}',1)[-1]
    def plain(node):
        if local(node.tag) in {'rt','rp'}:return ''
        return (node.text or '')+''.join(plain(c)+(c.tail or '') for c in node)
    with zipfile.ZipFile(path) as z:
        container=ET.fromstring(z.read('META-INF/container.xml'));opf=next(n.attrib['full-path'] for n in container.iter() if local(n.tag)=='rootfile')
        root=ET.fromstring(z.read(opf));items={n.attrib['id']:n for n in root.iter() if local(n.tag)=='item'};texts=[];ruby=[]
        for ref in (n for n in root.iter() if local(n.tag)=='itemref'):
            item=items[ref.attrib['idref']]
            if 'nav' in item.attrib.get('properties','').split():continue
            if item.attrib.get('media-type')!='application/xhtml+xml':continue
            name=posixpath.normpath(posixpath.join(posixpath.dirname(opf),unquote(item.attrib['href'])))
            tree=ET.fromstring(z.read(name));body=next((n for n in tree.iter() if local(n.tag)=='body'),None)
            if body is None:continue
            texts.append(plain(body))
            for n in body.iter():
                if local(n.tag)=='ruby':ruby.append((plain(n),''.join(''.join(c.itertext()) for c in n.iter() if local(c.tag)=='rt')))
    return ''.join(texts),ruby

def writeback_zip(original,returned,target,output,*,preview_epub=True):
    """New detached document + optional explicitly unfinished EPUB, never overwrite."""
    from engine.full_review_workspace import _unpack,_pack
    from builder.epub_builder import build_epub
    from utils.epub_quality_gate import validate_epub_quality
    from utils.epub_validator import validate_epub
    import unicodedata
    from dataclasses import asdict
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='nf-r10-') as t:
        t=Path(t);a=t/'original';b=t/'returned';out=t/'result';a.mkdir();b.mkdir();out.mkdir();_unpack(original,a);_unpack(returned,b)
        doc,report=apply_bound(a,b,target)
        if preview_epub:
            # Never mark a partial draft as an approved publication. Title visible in reader.
            preview=doc.snapshot_clone();preview.metadata.title='【未终审】'+(preview.metadata.title or '审校草稿')
            epub=out/'REVIEW_DRAFT_NOT_PUBLICATION.epub';vertical=str(preview.metadata.writing_direction)=='vertical-rl'
            build_epub(preview,str(epub),vertical=vertical,verbose=False)
            quality=validate_epub_quality(epub,expect_vertical=vertical);actual,pairs=_plain_spine(epub)
            expected=''.join(b.text for b in doc.blocks if b.type in BODY|{BlockType.RUBY,BlockType.FOOTNOTE,BlockType.TOC_ENTRY} and not (b.metadata or {}).get('consumed'))
            norm=lambda x:re.sub(r'\s+','',unicodedata.normalize('NFC',x))
            expected_pairs=[(a.get('base',''),a.get('reading','')) for b in doc.blocks if not (b.metadata or {}).get('consumed') for a in (b.metadata or {}).get('ruby_annotations',[])] if getattr(doc.metadata,'ruby_preservation_enabled',False) else []
            report['epub']={'built':True,'quality':quality.to_dict(),'body_text_equal_ignoring_layout_whitespace_nfc':norm(expected)==norm(actual),'expected_chars':len(norm(expected)),'actual_chars':len(norm(actual)),'expected_ruby_pairs':len(expected_pairs),'actual_ruby_pairs':len(pairs),'ruby_pairs_equal_in_order':expected_pairs==pairs,'official_epubcheck':asdict(validate_epub(str(epub),timeout=30))}
            report['publication_blockers']['official_epubcheck_not_passed']=int(report['epub']['official_epubcheck']['skipped'] or not report['epub']['official_epubcheck']['valid'])
            report['publication_blockers']['epub_integrity_failed']=int(not quality.valid or not report['epub']['body_text_equal_ignoring_layout_whitespace_nfc'] or expected_pairs!=pairs)
            (out/'epub_spine_body.txt').write_text(actual,encoding='utf-8')
        doc.metadata.full_review_writeback['publication_blockers']=report['publication_blockers']
        (out/'reviewed_fusion.json').write_text(doc.to_json(),encoding='utf-8')
        (out/'writeback_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        (out/'README.txt').write_text('独立融合审校副本。原文、未审内容、未绑定候选均不被自动批准。\nEPUB 为未终审预览，不能作为正式出版验收。请核对 writeback_audit.json。\nJSON 保留本地原图路径，仅在同一工作环境中使用；没有复制/执行裁决包中的程序。\n',encoding='utf-8')
        _pack(out,output)
    return report
