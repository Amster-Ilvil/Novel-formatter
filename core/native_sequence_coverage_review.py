"""Review-only length repair based on independently recovered physical slots."""
from rapidfuzz.distance import Levenshtein as L

def review(base, options, predicted):
    if not predicted or '□' in predicted or not base or len(base)==len(predicted): return None
    choices=[]
    for alt in dict.fromkeys(options):
        if len(alt)!=len(predicted) or alt==base: continue
        ops=L.opcodes(base,alt)
        if any(o.tag not in ('equal','insert','delete') for o in ops): continue
        if any(o.tag=='insert' for o in ops) and any(o.tag=='delete' for o in ops): continue
        matches={i for o in L.opcodes(alt,predicted) if o.tag=='equal' and o.src_start==o.dest_start for i in range(o.src_start,o.src_end)}
        if len(matches)/len(alt)<.90: continue
        valid=True
        for o in ops:
            if o.tag=='equal': continue
            a,b=o.dest_start,o.dest_end
            if o.tag=='insert' and not all(i in matches for i in range(a,b)): valid=False;break
            anchors=list(range(max(0,a-3),a))+list(range(b,min(len(alt),b+3)))
            if len(anchors)<3 or not all(i in matches for i in anchors):valid=False;break
        if not valid:continue
        gain=L.distance(base,predicted)-L.distance(alt,predicted)
        if gain<abs(len(alt)-len(base)):continue
        choices.append((gain,alt))
    if len(choices)!=1:return None
    return {'text':choices[0][1],'gain':choices[0][0],'review_only':True,'auto_propagate':False}

# Explicit evaluation policy, not a text transformation for publication.
VARIANTS={'嘘':'噓','呑':'吞','頬':'頰','繋':'繫','蝋':'蠟','剥':'剝','祷':'禱','唖':'啞','噛':'嚙'}
def translation_eval_view(s):return s.translate(str.maketrans(VARIANTS))
