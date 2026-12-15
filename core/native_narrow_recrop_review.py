"""Conservative, read-only review of a narrow production column against independent NDL geometry.
Never replaces a detector box, OCR text or Ruby annotations. A crop that intersects its
own Ruby evidence is marked explicitly; neighboring tracks and their evidence veto it.
"""
from math import isfinite


def _box(v):
    try:
        b=tuple(float(x) for x in v)
        if len(b)!=4 or not all(isfinite(x) for x in b) or not (b[0]<b[2] and b[1]<b[3]):return None
        return b
    except (TypeError,ValueError):return None


def _quad(v):
    try:
        if len(v)!=4 or any(len(p)!=2 for p in v):return None
        return _box((min(p[0] for p in v),min(p[1] for p in v),max(p[0] for p in v),max(p[1] for p in v)))
    except (TypeError,ValueError,IndexError):return None


def _overlap(a,b,axis):
    return max(0,min(a[axis+2],b[axis+2])-max(a[axis],b[axis]))


def _intersects(a,b):return _overlap(a,b,0)>0 and _overlap(a,b,1)>0


def proposals(columns,blocks,*,image_size,halo=2):
    """Columns are production DetectedColumn objects; blocks are NDL worker records.
    Source coordinates only, unique matching both ways, with bounds and neighbor guards.
    """
    from math import floor,ceil
    w,h=image_size
    if not 0<=halo<=4 or w<=0 or h<=0:raise ValueError('invalid crop settings')
    boxes=[_box((c.left,c.top,c.right,c.bottom)) for c in columns]
    def valid(b):return b is not None and 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h
    if not all(valid(b) for b in boxes):raise ValueError('invalid source column geometry')
    ndl=[]
    for j,b in enumerate(blocks):
        q=_quad(b.get('box')); text=str(b.get('text') or '').strip()
        try:conf=float(b.get('confidence') or 0)
        except (ValueError,TypeError):continue
        if (b.get('direction')=='vertical' and valid(q) and isfinite(conf) and .8<=conf<=1 and any(ch.isalnum() for ch in text) and not any(ch in text for ch in '□�')):
            ndl.append((j,q,b))
    def plausible(a,q):
        ah=a[3]-a[1];qh=q[3]-q[1];aw=a[2]-a[0];qw=q[2]-q[0]
        return (_overlap(a,q,0)>=.7*min(aw,qw) and _overlap(a,q,1)>=.8*max(ah,qh))
    matches={i:[j for j,q,_ in ndl if plausible(a,q)] for i,a in enumerate(boxes)}
    def guards(c):
        return [q for v in (*c.ruby_guard_boxes,*c.ruby_candidate_boxes,*c.excluded_boxes) if (q:=_box(v)) is not None]
    out=[]
    for i,a in enumerate(boxes):
        if len(matches[i])!=1:continue
        j=matches[i][0]
        if sum(j in m for m in matches.values())!=1:continue
        _,q,b=next(v for v in ndl if v[0]==j)
        aw=a[2]-a[0];qw=q[2]-q[0]
        if not 1.3<=qw/aw<=3 or q[3]-q[1]<2*qw:continue
        r=(max(0,floor(q[0])-halo),max(0,floor(q[1])-halo),min(w,ceil(q[2])+halo),min(h,ceil(q[3])+halo))
        if not (columns[i].hard_left<=r[0] and r[2]<=columns[i].hard_right):continue
        if any(_intersects(r,other) or any(_intersects(r,g) for g in guards(columns[k])) for k,other in enumerate(boxes) if k!=i):continue
        own=sorted(set(g for g in guards(columns[i]) if _intersects(r,g)))
        out.append({'column':i+1,'ndl_index':j,'original_box':list(map(int,a)), 'ndl_box':list(map(int,q)), 'crop_box':list(r),'own_guard_overlap_count':len(own),'own_guard_overlap_boxes':[list(g) for g in own], 'ndl_text':b['text'],'ndl_confidence':b['confidence'],'review_only':True,'auto_propagate':False})
    return out
