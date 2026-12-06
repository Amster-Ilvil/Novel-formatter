"""Explicit primary-column Ruby review, bound to locked original geometry.
Never guess readings, delete an unbound source, or merge ambiguous spans.
"""
from __future__ import annotations
import copy
import hashlib
def sha(data):return hashlib.sha256(data).hexdigest()

def validate_reviews(page, decision):
    evidence={v["reading_row_id"]:v for v in page.get("publication_anchor_ruby_evidence",[])}
    bindings=(page.get("fusion_binding") or {}).get("rows",{})
    reviews=decision.get("ruby_reviews",[])
    if not isinstance(reviews,list):raise ValueError("Ruby reviews must be an array")
    seen=set();used=set();approved=[]
    row_edits={r["row_id"]:r for r in decision.get("decisions",[])}
    group_rows={rid for g in (page.get("fusion_binding") or {}).get("groups",[]) for rid in g["row_ids"]}
    for a in reviews:
        if not isinstance(a,dict) or set(a)-{"reading_row_id","action","base_row_id","base","offset","reading","reason"}:raise ValueError("invalid Ruby review fields")
        rid=a.get("reading_row_id");action=a.get("action")
        if rid not in evidence or rid in seen or action not in {"bind","dismiss","uncertain"} or not isinstance(a.get("reason"),str) or not a["reason"].strip():raise ValueError("unknown/duplicate Ruby evidence or missing reason")
        seen.add(rid)
        if action!="bind":
            if set(a)-{"reading_row_id","action","reason"}:raise ValueError("non-binding Ruby review has binding fields")
            continue
        e=evidence[rid];bid=a.get("base_row_id")
        if (bid!=e["candidate_base_row_id"] or bid==rid or {rid,bid}&(used|group_rows) or rid in row_edits or (bid in row_edits and (row_edits[bid].get("action")!="keep" or row_edits[bid].get("role","body")!="body"))):raise ValueError("ambiguous/conflicting Ruby rows")
        v=bindings.get(rid);b=bindings.get(bid)
        if not v or not b or v["block_id"]==b["block_id"]:raise ValueError("Ruby requires separate exact bound rows")
        if sum(x["block_id"]==v["block_id"] for x in bindings.values())!=1 or sum(x["block_id"]==b["block_id"] for x in bindings.values())!=1:raise ValueError("Ruby requires independent physical blocks")
        base=a.get("base");pos=a.get("offset");reading=a.get("reading")
        if not isinstance(base,str) or not base or type(pos) is not int or pos<0 or not isinstance(reading,str) or reading!=e["reading"]:raise ValueError("Ruby reading or base span invalid")
        if v["target_text"]!=reading or b["target_text"][pos:pos+len(base)]!=base:raise ValueError("Ruby snapshot does not match reading/base")
        if b["span"]!=[0,len(b["target_text"])] or v["span"]!=[0,len(reading)]:raise ValueError("Ruby cannot consume partial blocks")
        used.update((rid,bid));approved.append(a)
    return approved,len(evidence)-len(seen)+sum(a["action"]=="uncertain" for a in reviews)

def attach(doc,page,a,byid):
    from models.document import BlockType
    from engine.full_review_writeback import _ruby_sync
    bindings=page["fusion_binding"]["rows"]
    v=bindings[a["reading_row_id"]];b=bindings[a["base_row_id"]]
    reading=byid[v["block_id"]];body=byid[b["block_id"]]
    if reading.type!=BlockType.PARAGRAPH or body.type not in {BlockType.PARAGRAPH,BlockType.DIALOGUE} or reading.page!=body.page or reading.page!=page["page_number"]:raise ValueError("Ruby block type or page mismatch")
    if reading.metadata.get("consumed") or body.metadata.get("consumed") or reading.image_path or reading.image_anchor or any("ruby" in k.lower() and val for k,val in reading.metadata.items()):raise ValueError("Ruby reading block is not a clean standalone source")
    if sha(reading.text.encode())!=v["block_text_sha256"] or sha(body.text.encode())!=b["block_text_sha256"]:raise ValueError("Ruby target changed")
    if body.metadata.get("ruby_aozora") and not body.metadata.get("ruby_annotations"):raise ValueError("legacy Ruby anchors require separate review")
    pos=a["offset"];base=a["base"];end=pos+len(base)
    annotations=copy.deepcopy(body.metadata.get("ruby_annotations") or [])
    for ann in annotations:
        s=ann.get("source_offset")
        if type(s) is not int or pos<s+len(ann.get("base","")) and s<end:raise ValueError("Ruby span conflicts with existing annotation")
    ann={"base":base,"reading":a["reading"],"source_offset":pos,"source_occurrence":body.text[:pos].count(base),
         "left_context":body.text[max(0,pos-18):pos],"right_context":body.text[end:end+18],"anchor_version":4,
         "source_page":page["page_number"],"source_sha256":page["source_sha256"],
         "review_source_row_id":a["reading_row_id"],"review_base_row_id":a["base_row_id"],"review_reason":a["reason"],"review_status":"explicit_visual_decision"}
    annotations.append(ann);annotations.sort(key=lambda x:x["source_offset"])
    body.metadata["ruby_annotations"]=annotations
    result=_ruby_sync(body,body.text,body.text)
    if result["pending"] or result["retained"]!=len(annotations):raise ValueError("Ruby render validation failed")
    reading.metadata.update(consumed=True,full_review_ruby_binding=copy.deepcopy(ann))
    doc.metadata.ruby_preservation_enabled=True
    return {"reading_block_id":reading.id,"base_block_id":body.id,"annotation":ann}
