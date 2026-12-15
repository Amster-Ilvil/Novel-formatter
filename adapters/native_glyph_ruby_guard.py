"""Native grayscale Ruby isolation. No OCR labels needed for side-run geometry.
Only unknown intervals are eligible; exact existing glyphs and all original
pixels within newly accepted glyph boxes are immutable. Ambiguous ink retained.
"""
from .ruby_edge_geometry import compact_ruby_runs
import numpy as np
import cv2


def isolate_column(page, left, right, top, bottom, groups, scan):
    original=page[top:bottom,left:right]
    clean=original.copy()
    before={tuple(g) for g in groups if g[4] is not None}
    unknown=[g for g in groups if g[4] is None]
    if not unknown:
        return clean,groups,[]
    records=[]
    # Work on original page pixels, not a cropped/previously cleaned glyph.
    for side in ('right','left'):
        edge=right if side=='right' else left
        candidates=[g for g in unknown if (g[2]==right if side=='right' else g[0]==left)]
        if not candidates:continue
        lo,hi=(edge-7,edge+24) if side=='right' else (edge-24,edge+7)
        if lo<0 or hi>page.shape[1]:continue
        strip=page[top:bottom,lo:hi]
        _,lab,stats,_=cv2.connectedComponentsWithStats((strip<255).astype(np.uint8), connectivity=8)
        cut=edge-lo
        inside=lab[:,:cut] if side=='right' else lab[:,cut:]
        xoff=lo if side=='right' else edge
        # Include outward portion of crossing components in the side-run evidence.
        boxes=[]
        for x,y,w,h,area in stats[1:]:
            x,y,w,h,area=map(int,(x,y,w,h,area))
            if w>22 or h>24 or area<5 or x==0 or x+w==strip.shape[1]:continue
            a,b=(max(x,cut),x+w) if side=='right' else (x,min(x+w,cut))
            if a<b:boxes.append((lo+a,top+y,lo+b,top+y+h))
        runs=compact_ruby_runs(boxes,side=side,body_left=left,body_right=right,body_width=right-left,row_sequence_gap=max(7,round((right-left)*.35)))
        for g in candidates:
            ids=set(inside[g[1]-top:g[3]-top].ravel())-{0}
            mask=np.zeros_like(clean,dtype=bool); parts=[]
            for k in ids:
                x,y,w,h,area=map(int,stats[k]);part=inside==k;count=int(part.sum())
                depth=(cut-x) if side=='right' else (x+w-cut)
                if not (0<depth<=4 and x<cut<x+w and x>0 and x+w<strip.shape[1] and y>0 and y+h<strip.shape[0] and w<=22 and h<=24 and area>=15 and count/area<=.15):continue
                yy,xx=np.where(part)
                if not (g[1]-top<=yy.min() and yy.max()<g[3]-top):continue
                ax=xx+xoff-left
                if ax.min()<0 or ax.max()>=clean.shape[1]:continue
                if any(b[0]<=left+ax.max() and b[2]>left+ax.min() and b[1]<=top+yy.max() and b[3]>top+yy.min() for b in before):continue
                supported=any(t-17<=top+y+h/2<=b+17 and any(abs((q[1]+q[3])/2-(top+y+h/2))<=35 for q in bb) for t,b,bb in runs)
                mask[yy,ax]=True
                parts.append(dict(box=[lo+x,top+y,lo+x+w,top+y+h],pixels=count,area=area,side=side,run_supported=supported))
            if not parts:continue
            trial=clean.copy();trial[mask]=255
            after=scan(trial,left,top); known={tuple(v) for v in after if v[4] is not None}
            if not before<=known:continue
            # A newly accepted glyph must match the unchanged source crop byte-for-byte.
            if any(np.any(trial[b[1]-top:b[3]-top,b[0]-left:b[2]-left]!=original[b[1]-top:b[3]-top,b[0]-left:b[2]-left]) for b in known):continue
            target=[v for v in after if v[1]<g[3] and v[3]>g[1]]
            other_unknown=[v for v in groups if v[4] is None and v!=g]
            if any(v not in after for v in other_unknown):continue
            # Either exact restoration of all remaining target ink, or a tiny,
            # complete standalone fragment with strong sequential side-run support.
            restored=bool(target) and all(v[4] is not None for v in target)
            standalone=not target and all(p['run_supported'] for p in parts) and int(mask.sum())<=12
            if not (restored or standalone):continue
            if any(v not in groups and v not in target for v in after):continue
            records.append(dict(old=g,parts=parts,removed=int(np.count_nonzero(clean!=trial)),new=target,mode='exact_restoration' if restored else 'side_run_fragment'))
            clean,groups=trial,after;before=known
            unknown=[v for v in groups if v[4] is None]
    return clean,groups,records
