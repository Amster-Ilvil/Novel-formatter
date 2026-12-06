"""Conservative three-engine, source-geometry constrained review proposals.

This is a read-only evidence path. It never writes OCR text or marks agreement
as adjudicated. An unmatched or ambiguous physical column produces no vote.
Coordinates must be original-page pixel xyxy, with a verified common source.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
import math
import unicodedata
from engine.column_sentence_reflow import normalize_column_text

@dataclass(frozen=True)
class Observation:
    text: str
    box: tuple[float, float, float, float]
    source_id: str


def _valid_box(box):
    return len(box)==4 and all(isinstance(v,(float,int)) and math.isfinite(v) for v in box) and box[2]>box[0] and box[3]>box[1]


def _belongs(a, b):
    # Require the native-line center inside the authoritative comparison slot,
    # strong horizontal containment, and strong vertical overlap on both sides.
    if not (_valid_box(a) and _valid_box(b)):
        return False
    ax,ay,ar,ab=a; bx,by,br,bb=b
    ox=max(0,min(ar,br)-max(ax,bx)); oy=max(0,min(ab,bb)-max(ay,by))
    return bx <= (ax+ar)/2 <= br and ox >= .65*(ar-ax) and oy >= .70*max(ab-ay,bb-by)


def unique_geometry_matches(native, observations):
    """Reject ambiguous or shared ownership in both directions."""
    forward={i:[j for j,o in enumerate(observations) if n.source_id and n.source_id==o.source_id and _belongs(n.box,o.box)] for i,n in enumerate(native)}
    reverse={j:sum(j in js for js in forward.values()) for j in range(len(observations))}
    return {i:js[0] for i,js in forward.items() if len(js)==1 and reverse[js[0]]==1}


def _clean(text):
    return re.sub(r'\s+','',unicodedata.normalize('NFC',normalize_column_text(text)))


def _jp_letter(ch):
    return bool(re.fullmatch(r'[\u3041-\u3096\u30a1-\u30fa\u3400-\u9fff々]',ch))


def substitution_review(native, hayai, manga):
    """Equal-length local substitutions supported by two independent engines.

    Return only proposals; they are lexical majority, never verified decisions.
    A caller must keep native text unchanged until independent visual review.
    """
    n,h,m=map(_clean,(native,hayai,manga))
    if len(n)<5 or len(n)!=len(h) or len(n)!=len(m):
        return []
    # Reject large differences and possible equal-length alignment shifts.
    if sum(a!=b for a,b in zip(n,h))>max(2,len(n)*.15) or sum(a!=b for a,b in zip(n,m))>max(2,len(n)*.15):
        return []
    out=[]
    for i,(a,b,c) in enumerate(zip(n,h,m)):
        if a==b or b!=c or not (_jp_letter(a) and _jp_letter(b)):
            continue
        # Need two unchanged flanking glyphs on both sides; no boundary edits.
        if i<2 or i+2>=len(n):
            continue
        if not (n[i-2:i]==h[i-2:i]==m[i-2:i] and n[i+1:i+3]==h[i+1:i+3]==m[i+1:i+3]):
            continue
        out.append({'offset':i,'offset_basis':'normalized_column_without_whitespace','original':a,'candidate':b,'evidence':'lexical_majority','requires_review':True,'support':['hayai_ocr','manga_48px']})
    return out


def collect_page_review(native, hayai, manga, *, extended_edits=False, grouped_edits=False):
    h=unique_geometry_matches(native,hayai); m=unique_geometry_matches(native,manga)
    proposals=[]
    for i in sorted(h.keys() & m.keys()):
        rows=substitution_review(native[i].text,hayai[h[i]].text,manga[m[i]].text)
        if extended_edits:
            rows+=extended_edit_review(native[i].text,hayai[h[i]].text,manga[m[i]].text)
        if extended_edits and grouped_edits:
            rows+=grouped_edit_review(native[i].text,hayai[h[i]].text,manga[m[i]].text)
        for row in rows:
            proposals.append({'native_index':i,'hayai_index':h[i],'manga_index':m[i],**row})
    return {'native_count':len(native),'hayai_matched':len(h),'manga_matched':len(m),'triple_matched':len(h.keys() & m.keys()),'proposals':proposals}

# R3: require every optimal alignment to traverse the same edit and its
# neighboring exact-match edges. This rejects repeated-character ambiguity.
_JP_PUNCT = frozenset('、。！？「」『』（）【】〈〉《》…‥・ー―')


def _forced_edges(a, b):
    """Return mandatory edges of all minimum Levenshtein paths (unit costs).

    Each edge is (source start, target start, source end, target end).
    Counting optimal paths with Python integers avoids arbitrary tie breaking.
    """
    n,m=len(a),len(b)
    if max(n,m)>256: return set()
    d=[[0]*(m+1) for _ in range(n+1)]; f=[[0]*(m+1) for _ in range(n+1)]
    f[0][0]=1
    def incoming(i,j):
        if i: yield i-1,j,1
        if j: yield i,j-1,1
        if i and j: yield i-1,j-1,int(a[i-1]!=b[j-1])
    for i in range(n+1):
        for j in range(m+1):
            if i==j==0: continue
            edges=list(incoming(i,j)); best=min(d[x][y]+w for x,y,w in edges)
            d[i][j]=best; f[i][j]=sum(f[x][y] for x,y,w in edges if d[x][y]+w==best)
    if d[n][m]>max(2,int(n*.15)): return set()
    g=[[0]*(m+1) for _ in range(n+1)];g[n][m]=1;forced=set();total=f[n][m]
    for i in range(n,-1,-1):
        for j in range(m,-1,-1):
            if not g[i][j]:continue
            for x,y,w in incoming(i,j):
                if d[x][y]+w!=d[i][j]:continue
                g[x][y]+=g[i][j]
                if f[x][y]*g[i][j]==total:forced.add((x,y,i,j))
    return forced


def _anchored_edits(a,b):
    if min(len(a),len(b))<5 or a==b or abs(len(a)-len(b))>2:return set()
    edges=_forced_edges(a,b);out=set()
    for i,j,k,l in edges:
        old,new=a[i:k],b[j:l]
        if old==new or not all(_jp_letter(c) or c in _JP_PUNCT for c in old+new):continue
        left=right=0
        while i-left-1>=0 and j-left-1>=0 and (i-left-1,j-left-1,i-left,j-left) in edges and a[i-left-1]==b[j-left-1]:left+=1
        while k+right<len(a) and l+right<len(b) and (k+right,l+right,k+right+1,l+right+1) in edges and a[k+right]==b[l+right]:right+=1
        # Boundary changes only for punctuation, with a long exact one-sided anchor.
        # Both engines must agree on the exact same source-relative edit.
        internal=left>=2 and right>=2
        boundary=(all(c in _JP_PUNCT for c in old+new) and ((i==j==0 and right>=5) or (k==len(a) and l==len(b) and left>=5)))
        if internal or boundary:out.add((i,k,old,new))
    return out


def extended_edit_review(native, hayai, manga):
    """Additional review-only insertions/deletions/punctuation and aligned substitutions.

    No electronic reference or language-model guess participates. Source offsets
    refer to the normalized original column, never a progressively edited string.
    """
    n,h,m=map(_clean,(native,hayai,manga))
    if n==h or n==m:return []
    common=_anchored_edits(n,h)&_anchored_edits(n,m)
    old_proposals=substitution_review(native,hayai,manga)
    reserved=[(p['offset'],p['offset']+len(p['original'])) for p in old_proposals]
    def touching(a,b,c,d):return max(a,c)<=min(b,d)
    result=[]
    for i,k,old,new in sorted(common):
        if any(touching(i,k,s,e) for s,e in reserved):continue
        if any((i,k,old,new)!=q and touching(i,k,q[0],q[1]) for q in common):continue
        result.append({'offset':i,'end_offset':k,'offset_basis':'normalized_column_without_whitespace','original':old,'candidate':new,'operation':'insert' if not old else 'delete' if not new else 'replace','evidence':'lexical_majority_forced_alignment','requires_review':True,'support':['hayai_ocr','manga_48px']})
    return result


def _anchored_groups(a,b):
    """Unique bounded phrase, without claiming unique per-glyph alignment.

    Repeated glyphs or adjacent edits may admit multiple minimum paths *inside*
    a bounded span. Only suggest the entire span when both borders are mandatory
    exact-match edges and both independent models agree on the complete span.
    """
    if min(len(a),len(b))<7 or a==b or abs(len(a)-len(b))>3:return set()
    edges=_forced_edges(a,b)
    matches=sorted((i,j,k,l) for i,j,k,l in edges if k==i+1 and l==j+1 and a[i]==b[j])
    result=set()
    for left,right in zip(matches,matches[1:]):
        _,_,i,j=left;k,l,_,_=right
        old,new=a[i:k],b[j:l]
        if old==new or not (2<=max(len(old),len(new))<=4):continue
        if not all(_jp_letter(c) or c in _JP_PUNCT for c in old+new):continue
        lc=rc=0
        while i-lc-1>=0 and j-lc-1>=0 and (i-lc-1,j-lc-1,i-lc,j-lc) in edges and a[i-lc-1]==b[j-lc-1]:lc+=1
        while k+rc<len(a) and l+rc<len(b) and (k+rc,l+rc,k+rc+1,l+rc+1) in edges and a[k+rc]==b[l+rc]:rc+=1
        if lc>=3 and rc>=3:result.add((i,k,old,new))
    return result


def grouped_edit_review(native,hayai,manga):
    """Review-only bounded phrase alternatives. Never infer which repeated glyph was wrong."""
    n,h,m=map(_clean,(native,hayai,manga))
    if n==h or n==m:return []
    common=_anchored_groups(n,h)&_anchored_groups(n,m)
    prior=substitution_review(native,hayai,manga)+extended_edit_review(native,hayai,manga)
    reserved=[(p['offset'],p['offset']+len(p['original'])) for p in prior]
    result=[]
    for i,k,old,new in sorted(common):
        if any(max(i,s)<=min(k,e) for s,e in reserved):continue
        if any((i,k,old,new)!=q and max(i,q[0])<=min(k,q[1]) for q in common):continue
        result.append({'offset':i,'end_offset':k,'offset_basis':'normalized_column_without_whitespace','original':old,'candidate':new,'operation':'group_replace','evidence':'lexical_majority_bounded_span','requires_review':True,'support':['hayai_ocr','manga_48px'],'glyph_alignment':'not_asserted'})
    return result
