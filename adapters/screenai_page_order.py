"""ScreenAI-only dense Japanese vertical-page ordering.

Native line boxes, not OCR text or reference edition, establish the order.
No inferred full-height ink, no synthetic physical-column IDs, no mutation of
other engines. High-evidence Ruby candidates retain their original native
records in a separate advisory sidecar, not as published annotation.
"""
from __future__ import annotations
from collections import defaultdict
from statistics import median
import math


def _geometry(block):
    b = block.bbox
    if b is None: return None
    x,y,w,h = b.x,b.y,b.w,b.h
    if not all(math.isfinite(v) for v in (x,y,w,h)) or min(w,h)<=0: return None
    return x,y,w,h


def _dense_layout(rows):
    # Widths and heights are normalized to different dimensions; native image
    # size is required to compare physical distances without aspect distortion.
    if len(rows)<8: return None
    sizes={tuple((b.metadata or {}).get('screenai_input_size') or ()) for b,g in rows}
    if len(sizes)!=1: return None
    size=next(iter(sizes))
    if len(size)!=2 or min(size)<=0: return None
    W,H=size
    long=[(b,g) for b,g in rows if g[3]*H>=12*g[2]*W and len(b.text or '')>=12]
    if len(long)<5:return None
    width=median(g[2] for _,g in long)
    centers=sorted(g[0]+g[2]/2 for _,g in long)
    gaps=[b-a for a,b in zip(centers,centers[1:]) if width*.95<=b-a<=width*2.6]
    if len(gaps)<3:return None
    pitch=median(gaps)
    # Require a regular single band; sparse pages and multi-band layouts stay native.
    origin=centers[0]
    if sum(abs((x-origin)/pitch-round((x-origin)/pitch))<=.24 for x in centers)<len(centers)*.85:return None
    top=median(sorted(g[1] for _,g in long)[:max(3,len(long)//2)])
    bottom=median(sorted(g[1]+g[3] for _,g in long)[-max(3,len(long)//2):])
    if sum(abs(g[1]+g[3]-bottom)<=width*W/H*2 for _,g in long)<4:return None
    return width,pitch,origin,top,bottom,W,H


def prepare_native_vertical_pages(doc):
    """Reorder dense native ScreenAI pages before reflow. Advisory geometry only.

    Native candidate lines remain in prose or in an advisory sidecar. Existing shared physical-column
    metadata is not touched. Returns a map of independently justified native
    paragraph starts by block ID, used only in ScreenAI reflow.
    """
    from models.document import BlockType
    if str(getattr(doc.metadata,'source_engine','') or '').lower()!='screen_ai':return {}
    if str(getattr(doc.metadata,'writing_direction','') or '')!='vertical-rl':return {}
    body={BlockType.PARAGRAPH,BlockType.DIALOGUE,BlockType.RUBY}
    pages=defaultdict(list)
    for pos,b in enumerate(doc.blocks):pages[b.page].append((pos,b))
    hints={};changed=0; accepted=0; detached=set()
    for page, group in pages.items():
        # Runtime-normalized whole pages have already been ordered and Ruby
        # evidence separated before document publication. Never sort twice.
        if group and all((b.metadata or {}).get('screenai_runtime_order_version') for _,b in group):
            for (_,a),(_,b) in zip(group,group[1:]):
                hint=(b.metadata or {}).get('screenai_runtime_break_before')
                if (hint and hint.get('previous_block_id')==(a.metadata or {}).get('screenai_runtime_line_id')
                        and hint.get('next_block_id')==(b.metadata or {}).get('screenai_runtime_line_id')):
                    hints[b.id]={**hint,'previous_block_id':a.id,'next_block_id':b.id}
            continue
        # Titles, images, shared column input and mixed layouts are excluded.
        if any(b.type not in body or not (b.metadata or {}).get('screenai_native') or (b.metadata or {}).get('column_id') for _,b in group):continue
        rows=[(b,_geometry(b)) for _,b in group]
        if any(g is None for b,g in rows):continue
        layout=_dense_layout(rows)
        if layout is None:continue
        width,pitch,origin,top,bottom,W,H=layout
        # Do not promote a native Ruby line to body text. Only a uniquely
        # matched existing Ruby geometry candidate, strongly off the body grid,
        # qualifies. Preserve its entire native block in the parent sidecar.
        # No dictionary/readings are generated; uncertain fragments stay visible.
        from adapters.screenai_ruby_geometry import _box, _compact
        by_native_box=defaultdict(list)
        for b,g in rows:
            native=(b.metadata or {}).get('screenai_native') or {}
            box=_box(native)
            if box is not None:by_native_box[tuple(box)].append((b,g))
        pairs=defaultdict(list)
        for parent,pg in rows:
            for ev in (parent.metadata or {}).get('screenai_ruby_geometry_evidence') or []:
                matches=by_native_box.get(tuple(ev.get('ruby_box_native') or ()),[])
                if len(matches)!=1:continue
                r,rg=matches[0]
                if r is parent or _compact(r.text)!=ev.get('reading_candidate'):continue
                if not (.65*width<=pg[2]<=1.5*width and 0<rg[2]<=.68*width):continue
                if rg[3]*H>8*width*W:continue
                rc=rg[0]+rg[2]/2;pc=pg[0]+pg[2]/2
                offset=(rc-origin)/pitch
                if abs(offset-round(offset))<.27 or not .25*pitch<=rc-pc<=.8*pitch:continue
                if not (pg[1]-width*W/H*.35<=rg[1] and rg[1]+rg[3]<=pg[1]+pg[3]+width*W/H*.35):continue
                pairs[r.id].append((parent,r,ev))
        for rid,choices in pairs.items():
            if len(choices)!=1:continue
            parent,r,ev=choices[0]
            parent.metadata={**(parent.metadata or {})}
            parent.metadata.setdefault('screenai_detached_ruby_evidence',[]).append({
                'source_block_id':r.id,'text':r.text,'native':(r.metadata or {}).get('screenai_native'),
                'normalized_bbox':[r.bbox.x,r.bbox.y,r.bbox.w,r.bbox.h],
                'geometry_evidence':ev,'status':'review_only_not_body'})
            detached.add(rid)
        # A small Ruby side line must not dictate the column order. Sort by
        # native center, with only near-coincident centers treated as one slot.
        ordered=sorted(rows,key=lambda bg:(-round((bg[1][0]+bg[1][2]/2-origin)/pitch,1),bg[1][1]))
        if [id(b) for b,g in ordered]!=[id(b) for b,g in rows]:changed+=1
        accepted+=1
        for index,((pos,_),(b,g)) in enumerate(zip(group,ordered)):
            doc.blocks[pos]=b
            b.order_in_page=index
            b.metadata={**(b.metadata or {}),'screenai_native_page_order':'dense_vertical_grid_v1'}
        # Native geometry is distinct from physical ink evidence. Require
        # adjacent main-sized lines at regular pitch and an early tail.
        body_ordered=[(b,g) for b,g in ordered if b.id not in detached]
        for (a,ga),(b,gb) in zip(body_ordered,body_ordered[1:]):
            if not (.65*width<=ga[2]<=1.5*width and .65*width<=gb[2]<=1.5*width):continue
            delta=ga[0]+ga[2]/2-gb[0]-gb[2]/2
            if not .65*pitch<=delta<=1.35*pitch:continue
            cell=width*W/H
            if bottom-(ga[1]+ga[3])<3*cell or not top-cell<=gb[1]<=top+2*cell:continue
            if not (str(b.text).lstrip().startswith(('「','『')) or gb[1]-top>=.65*cell):continue
            hints[b.id]={'method':'screenai_native_line_box_break_v1','previous_block_id':a.id,'next_block_id':b.id,'body_top':top,'body_bottom':bottom,'previous_bottom':ga[1]+ga[3],'next_top':gb[1]}
    if accepted:
        doc.blocks=[b for b in doc.blocks if b.id not in detached]
        for i,b in enumerate(doc.blocks): b.reading_order=i
        doc.add_log('screenai_native_page_order',f'ScreenAI 整页几何排序：{accepted} 页通过单栏验证，{changed} 页重排；隔离 {len(detached)} 条高证据 Ruby（完整保留原生证据）',changed)
    return hints
