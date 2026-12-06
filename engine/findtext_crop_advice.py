"""Read-only native glyph geometry advice. Never changes crops or OCR votes.

All coordinates refer to the original page. A model label is not ground truth.
Row and extra aliases are the existing page-local compact protocol IDs.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from statistics import median


def _box(g, size):
    try:
        x,y,w,h=(float(g[k]) for k in ('cx','cy','w','h'))
    except (KeyError,TypeError,ValueError,OverflowError):return None
    if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:return None
    # Do not clip questionable glyph evidence into an apparently valid box.
    if not (0<=x-w/2<x+w/2<=size[0] and 0<=y-h/2<y+h/2<=size[1]):return None
    return [math.floor(x-w/2),math.floor(y-h/2),math.ceil(x+w/2),math.ceil(y+h/2)]


def _valid(b,size):
    return isinstance(b,(tuple,list)) and len(b)==4 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in b) and 0<=b[0]<b[2]<=size[0] and 0<=b[1]<b[3]<=size[1]


def _overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def _area(a):return (a[2]-a[0])*(a[3]-a[1])


def _center_in(a,b):
    return b[0]<=(a[0]+a[2])/2<b[2] and b[1]<=(a[1]+a[3])/2<b[3]


def _envelope(boxes):
    return [min(x[0] for x in boxes),min(x[1] for x in boxes),max(x[2] for x in boxes),max(x[3] for x in boxes)] if boxes else None


def _key(g):return (g.get('blockidx'),g.get('lineidx'))


def build(page):
    geom=page.get('findtext_geometry') or {};size=page['size']
    if geom.get('status')!='recognized':return {'status':'not_scanned_or_failed','auto_apply':False,'requires_visual_review':True}
    if geom.get('source_sha256')!=page['source_sha256']:raise ValueError('findtext geometry image identity mismatch')
    lines=geom['native_lines'];glyphs=geom['glyphs'];keys=Counter(_key(l) for l in lines)
    owners=defaultdict(list);boxes={};invalid=[];orphan=[];ruby=set();base=set()
    for i,g in enumerate(glyphs):
        b=_box(g,size)
        if b is None:invalid.append(i);continue
        boxes[i]=b
        if g.get('ruby') and not g.get('rubybase'):ruby.add(i)
        if g.get('rubybase'):base.add(i)
        if keys[_key(g)]!=1:orphan.append(i);continue
        owners[_key(g)].append(i)
    rows=page['rows'];rowboxes={i:r['box_xyxy'] for i,r in enumerate(rows) if _valid(r.get('box_xyxy'),size)}
    matched={};extras={}
    for i,r in enumerate(rows):
        for o in r['observations']:
            if o['engine']=='findtext_centernet':matched[o['index']]=i
    for i,u in enumerate(page['unassigned']):
        for o in u['observations']:
            if o['engine']=='findtext_centernet':extras[o['index']]=i
    # Find geometry-only candidate links for SHORT unmatched lines; never turn into votes.
    line_body={i:[j for j in owners[_key(l)] if j not in ruby] if keys[_key(l)]==1 else [] for i,l in enumerate(lines)}
    all_candidates={}
    for i,l in enumerate(lines):
        ids=line_body[i]
        if i not in extras or not 1<=len(ids)<=4:continue
        all_candidates[i]=[ri for ri,b in rowboxes.items() if ri not in matched.values() and all(_center_in(boxes[j],b) and _overlap(boxes[j],b)/_area(boxes[j])>=.65 for j in ids)]
    reverse=Counter(ri for v in all_candidates.values() for ri in v)
    advice=[];risk_rows=set();counts=Counter()
    for i,l in enumerate(lines):
        ids=line_body[i];readings=[j for j in owners[_key(l)] if j in ruby] if keys[_key(l)]==1 else []
        b=_envelope([boxes[j] for j in ids]);flags=[];candidate=None
        ri=matched.get(i)
        candidates=all_candidates.get(i,[])
        if ri is None and len(candidates)==1 and reverse[candidates[0]]==1:
            candidate=candidates[0];flags.append('short_native_line_candidate');counts['short_links']+=1
        elif i in extras:flags.append('unassigned_native_line')
        if not ids:flags.append('no_valid_body_glyphs')
        orientations={glyphs[j].get('vertical') for j in ids}
        direction='vertical' if orientations=={1} else 'horizontal' if orientations=={0} else 'unknown_or_mixed'
        if direction!='vertical':flags.append('non_vertical_or_unknown_native_line')
        proposal=None;contamination=[];body_outside=[];rubies_inside=[]
        if b:
            # Tiny padding, never mask/erase any pixels. Check against every other valid glyph.
            dx=max(1,round(median(boxes[j][2]-boxes[j][0] for j in ids)*.10))
            dy=max(1,round(median(boxes[j][3]-boxes[j][1] for j in ids)*.10))
            padded=[max(0,b[0]-dx),max(0,b[1]-dy),min(size[0],b[2]+dx),min(size[1],b[3]+dy)]
            own=set(ids)
            contamination=[j for j,v in boxes.items() if j not in own and _overlap(padded,v)>0]
            if contamination:flags.append('body_crop_overlaps_other_glyphs')
            # Even an uncontaminated box only has model-predicted separation.
            if direction=='vertical' and not contamination and not invalid and not orphan:
                proposal=padded;counts['separated_crop_candidates']+=1
        owner=ri if ri is not None else candidate
        checks=[];context=None
        if proposal is not None and owner in rowboxes:
            # Preserve existing longitudinal whitespace; use native boxes only
            # for the cross-column extent. The tight crop is useful evidence
            # but may harm AR recognition when its boundary margin is too small.
            anchor_box=rowboxes[owner]
            ext=[proposal[0],min(proposal[1],anchor_box[1]),proposal[2],max(proposal[3],anchor_box[3])]
            if not any(_overlap(ext,v)>0 for j,v in boxes.items() if j not in set(ids)):
                context=ext;counts['context_crop_candidates']+=1
        if owner is not None:
            for o in rows[owner]['observations']:
                if o['engine']=='findtext_centernet':continue
                ob=o.get('box_xyxy')
                if not _valid(ob,size):continue
                outside=[j for j in ids if not _center_in(boxes[j],ob)]
                inside=[j for j in ruby if _center_in(boxes[j],ob)]
                if outside or inside:
                    checks.append({'engine':o['engine'],'observation_index':o['index'],'body_centers_outside':outside,'ruby_centers_inside':sorted(inside)})
                    body_outside.extend(outside);rubies_inside.extend(inside)
            if body_outside:flags.append('body_centers_outside_source_box');counts['body_extent_risk_lines']+=1
            if rubies_inside:flags.append('ruby_centers_inside_source_box');counts['ruby_overlap_risk_lines']+=1
            if flags:risk_rows.add(f'r{owner+1}')
        if readings:counts['lines_with_ruby']+=1
        advice.append({'native_index':i,'row':f'r{ri+1}' if ri is not None else None,'unassigned':f'u{extras[i]+1}' if i in extras else None,
                       'candidate_row':f'r{candidate+1}' if candidate is not None else None,'candidate_rows':[f'r{r+1}' for r in candidates],
                       'orientation':direction,'body_box':b,'body_glyphs':ids,'ruby_glyphs':readings,'ruby_base_glyphs':[j for j in ids if j in base],
                       'proposed_body_crop':proposal,'context_body_crop':context,'overlapping_other_glyphs':contamination,'source_box_checks':checks,'flags':flags})
    from engine.findtext_model_input import plan as model_input_plan
    for item in advice:
        item['model_input_candidates']=model_input_plan(item,glyphs)
    return {'status':'recognized','method':'native_glyph_crop_advice_v2','source_sha256':page['source_sha256'],
            'auto_apply':False,'requires_visual_review':True,'lines':advice,'invalid_glyphs':invalid,'unowned_glyphs':orphan,
            'risk_rows':sorted(risk_rows),'counts':dict(counts)}
