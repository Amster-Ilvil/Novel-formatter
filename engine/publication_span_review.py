"""Advisory span review and immutable draft replay.

No automatic acceptance or native GUI writeback. No electronic reference input.
"""
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

def digest(data):
    return sha256(data).hexdigest()

def propose_window(base, sources, cut, *, radius=36, max_span=16, min_support=3):
    if not (0 <= cut <= len(base)) or min_support < 1:
        raise ValueError("invalid window or support")
    votes = defaultdict(set)
    for family, text in sources.items():
        if not text or SequenceMatcher(None, base, text, autojunk=False).ratio() < .85:
            continue
        for op,i,j,k,l in SequenceMatcher(None,base,text,autojunk=False).get_opcodes():
            if op == "equal" or i > cut + radius or j < cut - radius:
                continue
            old,new = base[i:j],text[k:l]
            if max(len(old),len(new)) > max_span or any(c.isdecimal() for c in old+new):
                continue
            if i<8 or j+8>len(base):
                continue
            left,right = base[i-8:i],base[j:j+8]
            if base.count(left+old+right)!=1 or text.count(left+new+right)!=1:
                continue
            votes[(i,j,new)].add(family)
    return [dict(start=i,end=j,old=base[i:j],new=new,families=sorted(fs),
                 state="pending",approved=False,base_sha256=digest(base.encode()),
                 crosses_boundary=(i<cut<j),left_anchor=base[i-8:i],right_anchor=base[j:j+8])
            for (i,j,new),fs in sorted(votes.items()) if len(fs)>=min_support]

def apply_reviewed_spans(base, decisions, page_bytes):
    """Replay explicit experimental reviewer decisions; never mutate input.

    All pages and offsets validated before any edit is applied. Digits, Ruby
    and structure require actual visual confirmation. Native app target binding
    is deliberately not implemented here.
    """
    accepted={"visual_confirmed_in_experiment",
              "reference_located_visual_confirmed","reference_located_context"}
    group=defaultdict(list)
    for d in decisions:
        page=d["page"]
        if page not in base or page not in page_bytes:raise ValueError("missing page")
        text=base[page]
        if d.get("state") not in accepted or not d.get("reason"):
            raise ValueError("explicit review evidence required")
        if d["base_sha256"]!=digest(text.encode()) or d["page_sha256"]!=digest(page_bytes[page]):
            raise ValueError("stale snapshot or source page")
        i,j=d["start"],d["end"]
        if type(i) is not int or type(j) is not int or not (0<=i<=j<=len(text)) or text[i:j]!=d["old"]:
            raise ValueError("invalid edit span")
        if d["state"]=="reference_located_context" and any(c.isdecimal() for c in d["old"]+d["new"]):
            raise ValueError("numeric edit needs visual evidence")
        group[page].append(d)
    for page,rows in group.items():
        prev=None
        for d in sorted(rows,key=lambda x:(x["start"],x["end"])):
            if prev is not None and (d["start"] < prev["end"] or
                 (d["start"]==prev["end"] and (d["start"]==d["end"] or prev["start"]==prev["end"]))):
                raise ValueError("overlapping or ambiguous spans")
            prev=d
    result=dict(base)
    for page,rows in group.items():
        for d in sorted(rows,key=lambda x:x["start"],reverse=True):
            result[page]=result[page][:d["start"]]+d["new"]+result[page][d["end"]:]
    return result
