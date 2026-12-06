"""Read-only evidence routing; never changes OCR text, observations or approvals."""
import argparse,json,re,collections,hashlib
from pathlib import Path

def classify(p):
    rows=p['rows']; wide=0; valid=0
    for r in rows:
        b=r.get('box_xyxy')
        if not b or len(b)!=4 or b[2]<=b[0] or b[3]<=b[1]:continue
        valid+=1;wide+= (b[2]-b[0])>=2.5*(b[3]-b[1])
    geometry_horizontal=valid>=3 and wide/valid>=.8
    pixel_horizontal=bool(p.get('pixel_layout',{}).get('horizontal_candidate'))
    omitted_text_page=not rows and any(t in {'afterword','colophon','appendix','index_page','toc_page'} for t in (p.get('page_types') or {}).values())
    horizontal=geometry_horizontal or pixel_horizontal or omitted_text_page
    suspect=[]
    for r in rows:
        # Punctuation runs may be genuine. Flag only when another observation
        # contains text in place of part of a run, not just a different dot encoding.
        t=r['before']; run=bool(re.search(r'[.…‥・]{4,}',t))
        others=[a['raw_text'] for a in r.get('observations',[]) if a.get('engine')!='ndlocr_lite']
        strip=lambda s: re.sub(r'[.…‥・\s]','',s)
        if run and any(len(strip(x))-len(strip(t))>=2 for x in others):suspect.append(r['row_id'])
    disagreements=[r['row_id'] for r in rows if len({o.get('raw_text','') for o in r.get('observations',[])})>1]
    uncertain_geometry=[r['row_id'] for r in rows if r.get('box_xyxy') is None]
    seeded=[r['row_id'] for r in rows if any(o.get('seeded_reuse') for o in r.get('observations',[]))]
    risk_rows={flag:[r['row_id'] for r in rows if flag in r.get('risk_flags',[])] for flag in ('ruby_geometry_review','numeric_heading_preserve','rejected_or_placeholder_review','missing_or_ambiguous_model_match','ascii_width_check','terminal_digit_punctuation_visual_review','numeric_span_visual_review')}
    reasons=[flag for flag,ids in risk_rows.items() if ids]
    if geometry_horizontal or pixel_horizontal:reasons.append('horizontal_layout_candidate')
    if omitted_text_page:reasons.append('classified_text_page_not_ocr_recognized')
    if pixel_horizontal:reasons.append('original_pixel_horizontal_projection')
    if suspect:reasons.append('punctuation_run_possible_text_loss')
    if p['unassigned']:reasons.append('unassigned_observations')
    if p.get('publication_edge_evidence'):reasons.append('short_vertical_page_start_unassigned')
    if p.get('publication_anchor_ruby_evidence'):reasons.append('narrow_primary_kana_ruby_review')
    if (p.get('publication_ink_coverage') or {}).get('regions'):reasons.append('uncovered_original_ink_review')
    if disagreements:reasons.append('raw_text_disagreement')
    if uncertain_geometry:reasons.append('missing_geometry')
    if seeded:reasons.append('seeded_reuse_not_independent')
    if p.get('missing_source_slots'):reasons.append('missing_source_page')
    advice=p.get('findtext_crop_advice') or {}
    if advice.get('risk_rows') or advice.get('invalid_glyphs') or advice.get('unowned_glyphs'):
        reasons.append('findtext_glyph_geometry_review')
    if not reasons:reasons=['ordinary_page_review']
    return {'page':p['page'],'image':p['image'],'source_sha256':p['source_sha256'],'route':'full_page_layout_review' if horizontal else 'vertical_review','reasons':reasons,'horizontal_boxes':wide,'valid_boxes':valid,'pixel_layout':p.get('pixel_layout'),'suspect_row_ids':suspect,'disagreement_row_ids':disagreements,'missing_geometry_row_ids':uncertain_geometry,'seeded_row_ids':seeded,'unassigned_ids':[u['review_id'] for u in p['unassigned']],'risk_row_ids':risk_rows,'auto_replace':False,'auto_approve':False}

def build(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pages=[json.loads(x) for x in (root/'pages.jsonl').read_text(encoding='utf-8').splitlines()];items=[classify(p) for p in pages]
    for p,item in zip(pages,items):
        if hashlib.sha256((root/p['image']).read_bytes()).hexdigest()!=p['source_sha256']:raise ValueError('source hash changed')
        if len(item['unassigned_ids'])!=len(p['unassigned']):raise ValueError('observation inventory mismatch')
    (out/'queue.jsonl').write_text(''.join(json.dumps(i,ensure_ascii=False)+'\n' for i in items),encoding='utf-8')
    summary={'pages':len(items),'layout_pages':[i['page'] for i in items if i['route']=='full_page_layout_review'],'layout_observations':sum(len(i['unassigned_ids']) for i in items if i['route']=='full_page_layout_review'),'all_observations':sum(len(i['unassigned_ids']) for i in items),'possible_text_loss_rows':sum(len(i['suspect_row_ids']) for i in items),'no_mutation':True}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace');p.add_argument('output');a=p.parse_args();print(json.dumps(build(a.workspace,a.output),ensure_ascii=False,indent=2))
