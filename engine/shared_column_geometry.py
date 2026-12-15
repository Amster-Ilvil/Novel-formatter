"""Recover page-model candidates from their original physical observations.

A sentence projection's terminal-column storage is not a physical observation.
Only unique, same-page geometry can replace that projected view. A horizontal
observation requires independent evidence of an isolated numeric section.
Original documents and native observations are immutable; no reference text used.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import replace
import math
import re
import unicodedata


def _box(value):
    try:
        if isinstance(value, dict): value = [value[k] for k in ('x','y','w','h')]
        x,y,w,h = map(float,value)
        if not all(math.isfinite(z) for z in (x,y,w,h)) or min(x,y)<0 or min(w,h)<=0 or max(x+w,y+h)>1.00001: return None
        return x,y,w,h
    except (TypeError,ValueError,KeyError,OverflowError): return None


def _page_paths(doc):
    return {int(p.page_no): str(p.image_path or '') for p in doc.pages}


def _digit_pair(text):
    # Do not NFKC circled numbers, superscripts, letters or ordinal prefixes.
    text = str(text or "").strip()
    return unicodedata.normalize("NFKC", text) if re.fullmatch(r"[0-9０-９]{2}", text) else ""


def _section_ink_region(block, region, cid, bounds):
    """A vertical full-page slot conveys no horizontal ownership by itself."""
    md = block.metadata or {}
    if (not md.get("section_marker_atomic") or md.get("source_column_ids") != [cid]
            or md.get("column_consensus_seeded") or any(md.get("source_column_consensus_seed_flags") or ())):
        return None
    label = _digit_pair(block.text)
    geo = region.get("column_geometry") or {}
    if not label or not isinstance(geo, dict) or not geo.get("full_height_slot"):
        return None
    audit = geo.get("short_recovery")
    if not isinstance(audit, dict) or audit.get("method") != "isolated_baseline_pair":
        return None
    try:
        [(a,b)] = geo["content_spans"]
        top, bottom, a, b = map(int, (geo["top"], geo["bottom"], a, b))
        width = int(geo["right"]) - int(geo["left"])
    except (TypeError, KeyError, ValueError, OverflowError):
        return None
    if not (top <= a < b <= bottom and .45*width <= b-a <= 1.2*width):
        return None
    x,y,w,h = bounds
    return label, (x, y+h*(a-top)/(bottom-top), w, h*(b-a)/(bottom-top))


def _matching_horizontal_section(obs, a, slots, sections):
    """Only match a complete, unique, independent two-digit label on the same baseline."""
    label = _digit_pair(obs.get("text"))
    if (not label or obs.get("type") not in ("paragraph", "section", "chapter")
            or obs.get("text_direction") != "horizontal"):
        return None
    x,y,w,h = a
    # Check geometry before text: equal-looking nearby numbers are not evidence.
    touched = [cid for cid, (X,Y,W,H) in slots
               if max(x,X) < min(x+w,X+W) and max(y,Y) < min(y+h,Y+H)]
    if len(touched) != 1 or touched[0] not in sections:
        return None
    cid = touched[0]
    expected, (X,Y,W,H) = sections[cid]
    if label != expected:
        return None
    ox,oy = min(x+w,X+W)-max(x,X), min(y+h,Y+H)-max(y,Y)
    if ox >= .80*max(w,W) and oy >= .78*max(h,H):
        return cid
    return None


def geometry_view(primary, projected, primary_records, old_records):
    """Return (column records, audit) or None for unsupported legacy input.

    All observations must refer to the exact same page identity. A raw image
    classification is not a textual observation. A missing or ambiguous column
    stays empty rather than borrowing neighbouring text.
    """
    meta=projected.metadata.__dict__
    raw=meta.get('native_page_evidence')
    if not meta.get('page_sentence_projection') or not isinstance(raw,list) or not raw: return None
    pp,sp=_page_paths(primary),_page_paths(projected)
    if not pp or not sp: return None
    regions={}; duplicates=set(); sections={}; restored_cells=set()
    for block in primary.blocks:
        for region in (block.metadata or {}).get('ocr_review_regions') or []:
            if not isinstance(region,dict): continue
            cid=str(region.get('column_id') or '')
            if not cid: continue
            try: page=int(region.get('page') or 0)
            except (ValueError,TypeError): continue
            b=_box(region.get('bbox'))
            if b is None or page<=0: continue
            if cid in regions and regions[cid]!=(page,b): duplicates.add(cid)
            geo = region.get("column_geometry")
            recovery = geo.get("short_recovery") if isinstance(geo, dict) else None
            if isinstance(recovery, dict) and recovery.get("method") == "same_page_glyph":
                restored_cells.add(cid)
            section = _section_ink_region(block, region, cid, b)
            if cid in regions and sections.get(cid) != section:
                duplicates.add(cid)
            if section:
                sections[cid] = section
            regions[cid]=(page,b)
    primary_ids={r.column_id for r in primary_records}
    if len(primary_ids.intersection(regions)-duplicates) < .80*len(primary_ids): return None
    page_regions=defaultdict(list)
    for cid in primary_ids-duplicates:
        if cid not in regions: continue
        page,b=regions[cid]
        if not pp.get(page) or pp.get(page)!=sp.get(page): continue
        # These are vertical slots. The special two-digit path below also
        # requires an independently established, short horizontal ink extent.
        if b[3]<2*b[2]: continue
        page_regions[page].append((cid,b))
    by_page=defaultdict(list)
    for i,b in enumerate(raw):
        if isinstance(b,dict):
            try: by_page[int(b.get('page') or 0)].append((i,b))
            except (ValueError,TypeError): pass
    covered_pages=set(page_regions).intersection(by_page)
    hits=defaultdict(list); unmatched=[]; mapped={}; sources={}
    for page in sorted(set(by_page)-covered_pages):
        for idx,obs in by_page[page]:
            if str(obs.get('text') or '').strip():
                unmatched.append({'page':page,'observation_index':idx,'id':str(obs.get('id') or ''),'reason':'page_identity_or_geometry_not_verified'})
    for page in sorted(covered_pages):
        for idx,obs in by_page[page]:
            text=str(obs.get('text') or '')
            if not text.strip():continue
            a=_box(obs.get('bbox')); cand=[]
            if a is not None and obs.get('type') not in ('ruby','header_footer','footnote') and str(obs.get('text_direction') or '').lower() in ('vertical','top_to_bottom'):
                x,y,w,h=a
                for cid,b in page_regions[page]:
                    X,Y,W,H=b
                    ox=max(0,min(x+w,X+W)-max(x,X)); oy=max(0,min(y+h,Y+H)-max(y,Y))
                    if not .55<=w/W<=1.8 or ox/min(w,W)<.70 or abs(x+w/2-X-W/2)>.45*W or oy/h<.88:continue
                    score=ox/max(w,W)-abs(x+w/2-X-W/2)/max(W,w)*.20
                    cand.append((score,cid))
            if a is not None and sections and obs.get("text_direction") == "horizontal":
                matched = _matching_horizontal_section(obs, a, page_regions[page], sections)
                if matched is not None:
                    cand.append((1.0, matched))
            cand.sort(reverse=True)
            if not cand or (len(cand)>1 and cand[0][0]-cand[1][0]<.18):
                unmatched.append({'page':page,'observation_index':idx,'id':str(obs.get('id') or ''),'reason':'unmapped_or_ambiguous'});continue
            hits[cand[0][1]].append((idx,obs))
    for cid,observations in hits.items():
        if len(observations)!=1:
            for idx,obs in observations:unmatched.append({'page':int(obs['page']),'observation_index':idx,'id':str(obs.get('id') or ''),'reason':'multiple_observations_one_column'})
            continue
        idx,obs=observations[0];mapped[cid]=str(obs['text']);sources[cid]={'page':int(obs['page']),'observation_index':idx,'id':str(obs.get('id') or '')}
        if obs.get("text_direction") == "horizontal":
            sources[cid]["binding"] = "isolated_numeric_section"
    # Once a real native snapshot and physical geometry exist, even zero safe
    # matches are an auditable result, never a reason to restore unsafe votes.
    old={r.column_id:r for r in old_records}; result={}
    for cid,r in old.items():
        loc=regions.get(cid)
        if loc and loc[0] in covered_pages:
            obs=raw[sources[cid]['observation_index']] if cid in sources else {}
            try: conf=float(obs.get('confidence') or 0)
            except (TypeError,ValueError):conf=0.
            result[cid]=replace(r,text=mapped.get(cid,''),page=loc[0],confidence=conf,terminal=False)
        else:
            # No verified geometry: the legacy projection is not eligible to
            # provide automatic page-model votes in this geometry view.
            result[cid]=replace(r,text='',confidence=0.,terminal=False)
    audit={'mode':'same_page_unique_column_geometry','mapped_columns':len(mapped),'covered_pages':len(covered_pages),'unmatched_observations':unmatched,'column_sources':sources,'source_observations':len(raw),'empty_columns':len(result)-len(mapped)}
    # Preserve disagreement at a restored cell boundary, even where two
    # engines share a common crop. This never edits a legitimate repetition.
    conflicts = {}
    if restored_cells:
        for lead, tail in zip(primary_records, primary_records[1:]):
            l, r = lead.column_id, tail.column_id
            if (r not in restored_cells or l not in mapped or r not in mapped
                    or lead.page != tail.page or lead.consensus_seeded or tail.consensus_seeded):
                continue
            if (mapped[r] == tail.text and mapped[l] and tail.text
                    and lead.text == mapped[l] + tail.text[:1]):
                conflicts[r] = l
    if conflicts:
        audit["recovered_boundary_conflicts"] = conflicts
    return result,audit


def guard_choice(row, labels, selected, excluded, review_indices):
    """Limit destructive provisional choices; an independent review is evidence,
    never an extra majority vote or an automatic approval.
    """
    import unicodedata
    from difflib import SequenceMatcher
    from engine.adaptive_ocr_ensemble import model_family
    def key(t):
        return ''.join(c for c in unicodedata.normalize('NFKC',str(t or '')) if not c.isspace())
    def clean(t):return bool(t) and not any(c in t for c in '□�')
    vals=[key(t) for t in row.texts]
    valid=[i for i,t in enumerate(vals) if i not in excluded and clean(t)]
    if not valid:return selected,''
    base=0 if 0 in valid else None
    if base is None and vals[0] and len(vals[0])>=12:
        comparable=[i for i in valid if len(vals[i])>=.78*len(vals[0]) and SequenceMatcher(None,vals[0],vals[i],autojunk=False).ratio()>=.62]
        if not comparable:return 0,'拒识范围保护：完整替代证据不足，保留原始占位与正文待审'
        valid=comparable
    if selected not in valid:
        # Recover a rejected primary from a real observation, even if only the
        # independent review engine saw the text. Remains a conflict.
        mains=[i for i in valid if i not in review_indices]
        return (mains[0] if mains else valid[0]),'拒识保护：保留实际独立候选，仍需看图确认'
    if base is None:return selected,''
    current=vals[selected]; anchor=vals[base]
    if selected!=base:
        ratio=min(len(current),len(anchor))/max(len(current),len(anchor),1)
        sim=SequenceMatcher(None,anchor,current,autojunk=False).ratio()
        # A different span is never made authoritative by text quality alone.
        if (len(anchor)-len(current)>=6 and ratio<.78) or (len(current)-len(anchor)>=8 and ratio<.78) or (max(len(anchor),len(current))>=12 and sim<.62):
            return base,'物理列范围保护：禁止短缺、串列或无关候选覆盖完整底稿'
    # Review candidates may be used as a provisional choice only when an
    # independent main model corroborates them. No copied consensus counted.
    for i in valid:
        if i not in review_indices or i==selected:continue
        if len(vals[i])<max(1,len(anchor)*.82) or len(vals[i])>len(anchor)*1.20+2:continue
        if SequenceMatcher(None,anchor,vals[i],autojunk=False).ratio()<.78:continue
        supports=[j for j in valid if j not in review_indices and j!=i and vals[j]==vals[i] and model_family(labels[j])!=model_family(labels[i])]
        if supports and vals[i]!=current:
            return supports[0],'独立复核与完整主候选吻合：仅作暂定，仍需裁决'
    return selected,''


def repair_projected_document(primary, projected):
    """Normalize new page-role runs before selective third-model scheduling."""
    import copy
    from engine.multi_ocr_compare import _extract_column_records, _metadata_list
    from engine.column_sentence_reflow import join_column_parts,has_sentence_terminal
    a,b=_extract_column_records(primary),_extract_column_records(projected)
    if a is None or b is None:return projected
    view=geometry_view(primary,projected,a.records,b.records)
    if view is None:return projected
    mapping,audit=view
    result=copy.copy(projected);result.blocks=[];result.metadata=copy.copy(projected.metadata)
    for block in projected.blocks:
        original=block.metadata or {}; ids=_metadata_list(original,'source_column_ids')
        if not ids:
            result.blocks.append(block);continue
        if any(cid not in mapping for cid in ids):
            raise ValueError('几何投影缺少已声明的物理列ID')
        new=copy.copy(block);new.metadata=dict(original)
        parts=[mapping[c].text for c in ids]
        new.metadata['legacy_page_projection_text']=str(block.text or '')
        new.metadata['source_column_primary_texts']=parts
        new.metadata['source_column_texts']=parts
        new.metadata['source_column_terminal_flags']=[has_sentence_terminal(t) for t in parts]
        new.metadata['page_sentence_geometry_verified']=True
        new.text=join_column_parts(parts);new.ocr_raw=new.text
        new.confidence=sum(mapping[c].confidence for c in ids)/len(ids)
        result.blocks.append(new)
    result.metadata.__dict__['shared_column_geometry_projection']={k:v for k,v in audit.items() if k not in ('column_sources','unmatched_observations')}
    return result


def column_evidence_id(parent,cid):
    import hashlib
    return 'physical:'+hashlib.sha256((str(parent)+'\0'+str(cid)).encode()).hexdigest()


def review_documents(documents):
    """Build review-only physical views for the formal shared-column workflow.

    Raw native-page observations remain complete, even if unassigned. Each
    physical crop records its original parent ID and copied-consensus flag.
    This function never edits the original document or fusion snapshot.
    """
    import copy
    from models.document import Block,BlockType,BoundingBox,UnifiedDocument
    from engine.multi_ocr_compare import _extract_column_records
    docs=list(documents)
    if len(docs)<2:return docs,False
    primary=_extract_column_records(docs[0])
    if primary is None:return docs,False
    views={}
    for mi,doc in enumerate(docs[1:],1):
        ext=_extract_column_records(doc)
        if ext is not None:
            v=geometry_view(docs[0],doc,primary.records,ext.records)
            if v is not None:views[mi]=v
    if not views:return docs,False
    out=[]
    for mi,doc in enumerate(docs):
        if mi in views:
            _,audit=views[mi]; raw=doc.metadata.__dict__['native_page_evidence']; ids={v['observation_index']:cid for cid,v in audit['column_sources'].items()}
            snapshot=UnifiedDocument.from_dict({'metadata':{},'pages':[],'blocks':raw})
            clone=copy.copy(doc);clone.blocks=snapshot.blocks
            for j,b in enumerate(clone.blocks):
                b.metadata=dict(b.metadata or {})
                b.metadata.pop('column_id',None)
                b.metadata['shared_column_native_observation_index']=j
                if j in ids:b.metadata['column_id']=ids[j]
            out.append(clone);continue
        ext=_extract_column_records(doc)
        if ext is None:
            out.append(doc);continue
        clone=copy.copy(doc);clone.blocks=[]
        for order,r in enumerate(ext.records):
            parent=doc.blocks[r.block_index];md=parent.metadata or {}
            matches=[v for v in md.get('ocr_review_regions') or [] if str(v.get('column_id') or '')==r.column_id]
            reg=matches[0] if len(matches)==1 else {}
            bbox=_box(reg.get('bbox'));page=int(reg.get('page') or r.page)
            # No geometry is better than guessed geometry. Missing rows stay
            # visible and unbound, not silently omitted.
            text=str(r.text or '')
            block=Block(type=parent.type,text=text,page=page,bbox=BoundingBox(*bbox) if bbox else None,reading_order=order,confidence=0. if not text or '□' in text or '�' in text else r.confidence,ocr_raw=text,id=column_evidence_id(parent.id,r.column_id),text_direction='vertical' if bbox and bbox[3]>=2*bbox[2] else parent.text_direction,metadata={'column_id':r.column_id,'column_consensus_seeded':r.consensus_seeded,'shared_column_parent_block_id':str(parent.id),'shared_column_physical_view':True})
            geom=reg.get('column_geometry')
            if isinstance(geom,dict):
                for key in ('full_height_slot','ruby_guard_boxes','supplemental_boxes','short_recovery','content_spans'):
                    if key in geom:
                        name='black_ink_content_spans' if key=='content_spans' else 'column_'+key
                        block.metadata[name]=copy.deepcopy(geom[key])
            if not text or '□' in text or '�' in text:block.metadata['recognition_error']='missing_or_rejected_physical_column'
            if md.get('sentence_context_reocr_applied') or md.get('sentence_context_reocr_accepted'):
                block.metadata['shared_column_parent_context_candidate']=str(parent.text or '')
            clone.blocks.append(block)
        out.append(clone)
    return out,True
