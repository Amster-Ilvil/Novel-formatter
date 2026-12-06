"""PublicationEvidence R4: reference-free review suggestions, never approvals."""
from engine.publication_evidence_reconcile import norm, proposals
from engine.publication_span_review import propose_window
from hashlib import sha256

def row_evidence(base, observations, page_sha256):
    # R2 offsets operate in NFC compact text. Do not advertise them as raw
    # writeback offsets if normalization changes text.
    if not base or base!=norm(base):
        return {"state":"pending","reason":"normalized_offset_unsafe","edits":[],"approved":False}
    sources={}
    duplicates=set()
    for o in observations:
        family=str(o.get("engine") or "").strip().lower()
        if not family or o.get("seeded_reuse") or o.get("recognition_status")!="recognized":continue
        if family in sources:duplicates.add(family)
        text=o.get("raw_text","")
        if text and not any(c in text for c in "□�"):sources[family]=text
    for family in duplicates:sources.pop(family,None)
    draft,audit=proposals(base,sources,page_sha256=page_sha256,source_sha256=page_sha256)
    audit["provisional_text"]=draft
    audit["state"]="pending"
    return audit

def boundary_evidence(left,right,left_sources,right_sources,left_hash,right_hash):
    # R3 proposals only on same two pages, no automatic cross-page edit.
    # Source streams must cover both sides; callers supply only full matched rows.
    base=norm(left)+norm(right)
    cut=len(norm(left))
    sources={k:norm(left_sources[k])+norm(right_sources[k]) for k in left_sources.keys() & right_sources.keys()}
    if len(sources)<3 or not left_hash or not right_hash or not cut or cut==len(base):return []
    return [{**r,"left_page_sha256":left_hash,"right_page_sha256":right_hash,
             "requires_visual_review":True} for r in propose_window(base,sources,cut) if r["crosses_boundary"] or abs(r["start"]-cut)<=8]


def page_start_edge_evidence(page):
    """Short unowned right/top observations on mainly vertical pages.
    No inferred text, no automatic insertion; preserve the exact review IDs.
    """
    from statistics import median
    rows=page.get("rows",[])
    def valid(box):
        return isinstance(box,(list,tuple)) and len(box)==4 and box[2]>box[0] and box[3]>box[1]
    boxes=[r["box_xyxy"] for r in rows if valid(r.get("box_xyxy"))]
    vertical=[b for b in boxes if (b[3]-b[1])>=3*(b[2]-b[0])]
    if len(vertical)<3 or len(vertical)<.65*len(boxes):return []
    w,h=page.get("size",[0,0])
    if not w or not h:return []
    width=median(b[2]-b[0] for b in vertical)
    right=max(b[2] for b in boxes)
    result=[]
    for u in page.get("unassigned",[]):
        b=u.get("crop_box_xyxy")
        if not valid(b) or not(0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h):continue
        if not(b[0]>=right+.25*width and b[1]<=.25*h and b[3]-b[1]<=4*width and b[2]-b[0]<=2*width):continue
        if not any(o.get("recognition_status")=="recognized" and o.get("raw_text") and not o.get("seeded_reuse") for o in u.get("observations",[])):continue
        result.append({"review_id":u["review_id"],"box_xyxy":b,"reason":"short_vertical_page_start_unassigned",
                       "requires_visual_review":True,"approved":False})
    return result


def page_ink_coverage_evidence(image,page):
    """Independent original-pixel coverage check on predominantly vertical pages.
    Return evidence only; an uncovered component is not necessarily text.
    No OCR candidate, page edit, approval, or inferred character is generated.
    """
    import numpy as np
    from statistics import median
    def valid(b):
        return isinstance(b,(tuple,list)) and len(b)==4 and all(isinstance(x,(int,float)) for x in b) and b[2]>b[0] and b[3]>b[1]
    boxes=[r["box_xyxy"] for r in page.get("rows",[]) if valid(r.get("box_xyxy"))]
    w,h=image.size
    vertical=[b for b in boxes if (b[3]-b[1])>=3*(b[2]-b[0])]
    if len(vertical)<3 or len(vertical)<.65*len(boxes):
        return {"method":"uncovered_ink_v1","status":"not_vertical","regions":[],"approved":False}
    cw=float(median(b[2]-b[0] for b in vertical))
    if not 8<=cw<=w/8:
        return {"method":"uncovered_ink_v1","status":"unsupported_scale","regions":[],"approved":False}
    try: import cv2
    except ImportError:
        return {"method":"uncovered_ink_v1","status":"opencv_unavailable","regions":[],"approved":False}
    gray=np.asarray(image.convert("L"))
    # Scope to the text band plus a bounded margin beyond body columns.
    # Margin exclusions prevent page borders from masquerading as text.
    x0=max(round(w*.035),int(min(b[0] for b in boxes)-4.5*cw))
    x1=min(round(w*.965),int(max(b[2] for b in boxes)+4.5*cw))
    y0=max(round(h*.035),int(min(b[1] for b in boxes)-1.7*cw))
    y1=min(round(h*.965),int(max(b[3] for b in boxes)+1.7*cw))
    mask=np.zeros((h,w),np.uint8)
    mask[y0:y1,x0:x1]=(gray[y0:y1,x0:x1]<155).astype(np.uint8)
    pad=max(1,round(cw*.08))
    for b in boxes:
        l,t,r,d=map(int,b)
        mask[max(0,t-pad):min(h,d+pad),max(0,l-pad):min(w,r+pad)]=0
    # Close nearby ink strokes within a glyph, not a whole column.
    k=max(3,round(cw*.18));k+=1-k%2
    closed=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    n,_,stats,_=cv2.connectedComponentsWithStats(closed,8)
    regions=[]
    for x,y,bw,bh,area in stats[1:]:
        x,y,bw,bh,area=map(int,(x,y,bw,bh,area))
        if not (.50*cw<=bw<=1.55*cw and .18*cw<=bh<=5*cw and area>=.055*cw*cw):continue
        if area/max(1,bw*bh)<.10:continue
        b=[x,y,x+bw,y+bh]
        related=[]
        for u in page.get("unassigned",[]):
            q=u.get("crop_box_xyxy")
            if not valid(q):continue
            ox=max(0,min(b[2],q[2])-max(b[0],q[0]))
            oy=max(0,min(b[3],q[3])-max(b[1],q[1]))
            if ox*oy>=.20*bw*bh:related.append(u["review_id"])
        # No Ruby suppression based on OCR alone. Narrow ink is excluded by
        # width threshold; body-sized marks remain ambiguous until visual check.
        pos="page_start" if x>=max(b[2] for b in boxes)-.12*cw else "page_end" if x+bw<=min(b[0] for b in boxes)+.12*cw else "within_body_band"
        regions.append({"box_xyxy":b,"related_review_ids":sorted(related),"position":pos,
                        "ink_pixels":int(mask[y:y+bh,x:x+bw].sum()),
                        "requires_visual_review":True,"approved":False})
    regions.sort(key=lambda b:(-b["box_xyxy"][0],b["box_xyxy"][1]))
    return {"method":"uncovered_ink_v1","status":"pending" if regions else "no_candidate",
            "body_column_width":round(cw,2),"regions":regions,"approved":False}


def anchor_ruby_geometry_evidence(page):
    """Review a narrow kana-only primary column immediately right of a body column.
    Keep both rows and readings intact; no inferred base string, removal, or approval.
    """
    import re
    from statistics import median
    rows=page.get("rows",[])
    def valid(b):return isinstance(b,(list,tuple)) and len(b)==4 and b[2]>b[0] and b[3]>b[1]
    items=[(r,r["box_xyxy"]) for r in rows if valid(r.get("box_xyxy"))]
    vert=[(r,b) for r,b in items if b[3]-b[1]>=3*(b[2]-b[0])]
    if len(vert)<3 or len(vert)<.6*len(items):return []
    width=median(b[2]-b[0] for r,b in vert)
    if width<8:return []
    result=[]
    for r,b in items:
        reading=norm(r.get("before",""))
        if not re.fullmatch(r"[ぁ-ゖァ-ヺー]{2,24}",reading):continue
        if not (.18*width<=b[2]-b[0]<=.55*width and b[3]-b[1]>=2*(b[2]-b[0])):continue
        nearby=[]
        for body,q in vert:
            if body is r or not (.78*width<=q[2]-q[0]<=1.4*width):continue
            gap=b[0]-q[2]
            overlap=max(0,min(b[3],q[3])-max(b[1],q[1]))
            if not (-.1*width<=gap<=.8*width and overlap>=.8*(b[3]-b[1])):continue
            if not re.search(r"[一-龯]",body.get("before","")):continue
            nearby.append(body)
        if len(nearby)!=1:continue
        result.append({"reading_row_id":r["row_id"],"candidate_base_row_id":nearby[0]["row_id"],
                       "reading":reading,"box_xyxy":list(b),"reason":"narrow_primary_kana_ruby_review",
                       "requires_visual_review":True,"approved":False})
    return result
