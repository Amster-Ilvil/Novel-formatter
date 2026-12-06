"""Read-only ScreenAI Ruby span evidence, using actual symbol Y positions.

Geometric parent-boundary idea inspired by ayati/jisui2epub v2.6.0
(https://github.com/ayati/jisui2epub/blob/main/jisui2epub.py#L3786, MIT).
Independent implementation for native ScreenAI coordinates; never edits text,
creates authoritative Ruby, or makes a new OCR vote.  The old findtext/StepMap
workflow remains unchanged. ScreenAI has no native Ruby classification.
"""
from __future__ import annotations
from bisect import bisect_right
from statistics import median
import math
import re
import unicodedata

_BASE = re.compile(r'[一-鿿々〆〇ヶァ-ヶー]')


def _box(item):
    b = item.get('bounding_box') or {}
    try:
        x,y,w,h=(float(b.get(k,0)) for k in ('x','y','width','height'))
        if not all(map(math.isfinite,(x,y,w,h))) or min(w,h)<=0:
            return None
        return (x,y,x+w,y+h)
    except (TypeError, ValueError, OverflowError):
        return None


def _symbols(line):
    return [s for w in line.get('words',[]) for s in w.get('symbols',[]) if str(s.get('utf8_string','')).strip()]


def _compact(s):
    return ''.join(c for c in str(s or '') if not c.isspace())


def _size(line):
    boxes=[b for s in _symbols(line) if (b:=_box(s)) is not None]
    return median(max(b[2]-b[0],b[3]-b[1]) for b in boxes) if boxes else 0


def _kana(s):
    return bool(s and any('\u3040'<=c<='\u30ff' for c in s) and all('\u3040'<=c<='\u30ff' or c in 'ー･・゛゜' or unicodedata.category(c).startswith(('P','M')) for c in s))


def map_parent_span(parent,ruby):
    """Known candidate parent: compare actual symbol positions; no reading lookup.

    Return a half-open index in compact native text, not authoritative edited
    text. Refuse unreliable symbols, horizontal/unordered lines, and clipped runs.
    """
    r,p=_box(ruby),_box(parent)
    if r is None or p is None or p[3]-p[1] <= p[2]-p[0]:return None
    symbols=_symbols(parent);chars=[str(s.get('utf8_string','')) for s in symbols];boxes=[_box(s) for s in symbols]
    if len(chars)<2 or any(b is None for b in boxes) or any(len(c)!=1 for c in chars) or ''.join(chars)!=_compact(parent.get('utf8_string')):return None
    starts=[b[1] for b in boxes]
    if any(a>=b for a,b in zip(starts,starts[1:])):return None
    pitch=median(b-a for a,b in zip(starts,starts[1:]))
    if pitch<=0 or r[3]<p[1] or r[1]>p[3]:return None
    a=max(0,min(len(chars)-1,bisect_right(starts,r[1]+pitch*.15)-1))
    b=max(a,min(len(chars)-1,bisect_right(starts,r[3]-pitch*.15)-1))
    while a<=b and not _BASE.match(chars[a]):a+=1
    while a<=b and not _BASE.match(chars[b]):b-=1
    if a>b:return None
    return {'base_candidate':''.join(chars[a:b+1]),'base_start_compact':a,'base_end_compact':b+1,'base_symbol_boxes_native':[list(x) for x in boxes[a:b+1]],'reading_candidate':_compact(ruby.get('utf8_string')),'ruby_box_native':list(r),'parent_box_native':list(p),'status':'review_only','method':'screenai_symbol_y_start_v1'}


def page_ruby_evidence(lines):
    """Find small kana side lines via geometry; all output advisory only.

    Match prior ScreenAI experiment's candidate association, with additional
    vertical/right-side guard and fail-closed boundary mapping. Never remove
    the suspected Ruby from native OCR text. Ambiguous parents are refused.
    """
    sizes=[_size(l) for l in lines];nonzero=[s for s in sizes if s>0]
    if not nonzero:return {}
    typical=median(nonzero);result={}
    for i,line in enumerate(lines):
        s=sizes[i];text=str(line.get('utf8_string',''));a=_box(line)
        if not a or not _kana(text) or len(text)<2 or not 0<s<=typical*.76:continue
        ranked=[]
        for j,parent in enumerate(lines):
            b=_box(parent)
            if i==j or not b or sizes[j]<s*1.30 or b[3]-b[1]<=b[2]-b[0]:continue
            # Ruby on the right of vertical body text. No artificial span for left or horizontal text.
            dx=(a[0]+a[2]-b[0]-b[2])/2
            overlap=max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min(a[3]-a[1],b[3]-b[1]))
            if 0<dx<=max(45,1.65*max(a[2]-a[0],b[2]-b[0])) and overlap>=.24:
                ranked.append((dx+(1-overlap)*40,j))
        ranked.sort()
        if not ranked or (len(ranked)>1 and ranked[1][0]-ranked[0][0]<max(2,s*.1)):continue
        _,j=ranked[0];span=map_parent_span(lines[j],line)
        if span:
            span.update(native_ruby_line_index=i,native_parent_line_index=j,native_ruby_field=False)
            result.setdefault(j,[]).append(span)
    return result
