"""Experimental model-specific review inputs; not an automatic OCR scheduler.

No pixels are erased, moved relative to each other, or resampled. Original
independent model results are the authoritative baseline; a candidate is a new
observation requiring review. A detector's glyph classification is not truth.
"""
from __future__ import annotations
import hashlib, io, math
from statistics import median
from PIL import Image
from core.ocr_engine_profiles import get_ocr_engine_profile

ENGINES=('manga_48px','hayai_ocr','ndlocr_lite')

def plan(line, glyphs):
    box=line.get('context_body_crop')
    ids=line.get('body_glyphs') or []
    if not box or not ids or not (line.get('row') or line.get('candidate_row')) or line.get('orientation')!='vertical':
        return {}
    w,h=box[2]-box[0],box[3]-box[1]
    ref=round(median(float(glyphs[j]['w']) for j in ids))
    if w<=0 or h<=0 or ref<=0:return {}
    plans={}
    for engine in ENGINES:
        p=get_ocr_engine_profile(engine)
        if engine=='manga_48px':
            # Narrow transverse margin, more longitudinal end context. Keep the
            # recognizer's own rotation and 48px resampling unchanged.
            px=max(1,round(w*.045));py=max(12,round(w*.55))
            width=w+2*px;height=h+2*py
        else:
            px=max(p.min_pad_x,round(ref*p.pad_x_ratio));py=max(p.min_pad_y,round(ref*p.pad_y_ratio))
            width=max(w+2*px,round(ref*p.min_canvas_width_ratio));height=max(h+2*py,round(ref*p.min_canvas_height_ratio))
        # Only vertical strips. Do not silently route a very short/wide crop to
        # the wrong recognizer orientation.
        if engine=='manga_48px' and height<=width*1.20:continue
        record={'source_box':list(box),'canvas_size':[width,height], 'paste_offset':[(width-w)//2,(height-h)//2],
                'glyph_count_estimate':len(ids),'engine':engine,'auto_apply':False,'requires_visual_review':True,
                'mode':'independent_auxiliary_candidate','pad_method':'blank_paper_only'}
        if engine=='ndlocr_lite':
            n=len(ids);record['parseq_bucket']=30 if n<=24 else 50 if n<=45 else 100
            record['role']='single_line_rescue_only'
            if n>90: record['long_line_risk']=True
        plans[engine]=record
    return plans

def render_candidate(page, native_index, engine, original_bytes):
    """Recompute the conservative geometry, verify original, produce PIL RGB.

    Do not trust a caller-supplied crop/plan from an AI-returned manifest.
    """
    if hashlib.sha256(original_bytes).hexdigest()!=page['source_sha256']:
        raise ValueError('original image hash mismatch')
    from engine.findtext_crop_advice import build
    advice=build(page)
    line=next((x for x in advice.get('lines',[]) if x['native_index']==native_index),None)
    if line is None:raise ValueError('missing native line')
    p=plan(line,page['findtext_geometry']['glyphs']).get(engine)
    if p is None:raise ValueError('unsafe or unsupported candidate')
    with Image.open(io.BytesIO(original_bytes)) as im:
        if list(im.size)!=page['size']:raise ValueError('original image dimensions mismatch')
        with im.convert('RGB') as rgb, rgb.crop(p['source_box']) as body:
            out=Image.new('RGB',tuple(p['canvas_size']),'white');out.paste(body,tuple(p['paste_offset']))
            return out,p
