"""Additive, OCR-free recovery of whole connected strokes around rejected slots.

Only proposes geometries. No label, text length, or reference is used. Never
moves existing cells, and never cuts a connected component to obtain a match.
"""
from __future__ import annotations
import numpy as np


def recover_whole_slots(gray, mask, lab, stats, cols, grids, cell_map, zone_map, roi):
    h,w=gray.shape; out=[]
    # Avoid reusing any existing ink, including a cell rejected at a later stage.
    occupied=cell_map!=0
    for row in grids:
        g=row['profile']
        if not g:continue
        i=row['column']; l,t,r,b=cols[i-1];p=float(g['pitch']); width=r-l
        if not .65*width<=p<=1.8*width:continue
        # No neighboring column may be invaded. Leave enough room for scan
        # jitter, but not a full ruby track or adjacent text column.
        pad=max(1,round(width*.17)); x0=max(roi[0],l-pad);x1=min(roi[2],r+pad)
        for j,c in enumerate(cols,1):
            if i==j or min(b,c[3])<=max(t,c[1]):continue
            if c[2]<=l:x0=max(x0,c[2])
            elif c[0]>=r:x1=min(x1,c[0])
            elif c[0]<r and c[2]>l:x0=l;x1=r
        for u,v in zip(g['edges'],g['edges'][1:]):
            if v-u<max(3,p*.40) or v-u>p*1.5:continue
            q=mask[u:v,l:r].astype(bool)
            if not q.any() or np.any(occupied[u:v,l:r]&q):continue
            # A complete component may extend beyond the original slot.
            ids=np.unique(lab[u:v,l:r]);ids=ids[ids>0]
            if not len(ids):continue
            a=stats[ids]; xx=int(a[:,0].min());yy=int(a[:,1].min());zz=int((a[:,0]+a[:,2]).max());bb=int((a[:,1]+a[:,3]).max())
            # Very large / multi-character connected ink is a review task.
            if xx<x0 or zz>x1 or yy<max(roi[1],t,u-round(p*.24)) or bb>min(roi[3],b,v+round(p*.24)):continue
            if zz-xx>width*1.23 or bb-yy>p*1.08:continue
            # The crop retains the nominal slot wherever possible. A boundary
            # can move inward if the strip is occupied by a neighboring cell.
            x,y,z,qb=min(l,xx),min(u,yy),max(r,zz),max(v,bb)
            if qb-y>p*1.35: y,qb=yy,bb
            # Try the nominal crop then the tight component union. No resizing.
            for box in ((x,y,z,qb),(xx,yy,zz,bb)):
                X,Y,Z,B=box
                if X<roi[0] or Y<roi[1] or Z>roi[2] or B>roi[3]:continue
                ink=mask[Y:B,X:Z].astype(bool)
                if not ink.any() or ink.mean()>.58 or np.any((occupied[Y:B,X:Z]|(zone_map[Y:B,X:Z]!=0))&ink):continue
                actual=np.unique(lab[Y:B,X:Z]);actual=actual[actual>0]
                # All components contained, and no neighboring unassigned mark
                # newly absorbed by extension. Preserve punctuation too.
                if not np.array_equal(actual,ids):continue
                s=stats[actual]
                if np.any((s[:,0]<X)|(s[:,1]<Y)|(s[:,0]+s[:,2]>Z)|(s[:,1]+s[:,3]>B)):continue
                out.append({'box':list(box),'column':i,'component_ids':ids.tolist(),'method':'whole_component_slot_recovery','ink':int(ink.sum())})
                occupied[Y:B,X:Z]|=ink
                break
    return out


def group_proposals(proposals, lab, unresolved):
    """One review task per connected set of overlapping detector evidence.

    Keep original detector boxes, never silently union them into an OCR crop.
    Each unresolved component occurs in at most one task. Proposals with no
    unresolved source component are discarded as stale.
    """
    groups=[]; index={}
    for q in proposals:
        l,t,r,b=q['box'];ids=np.unique(lab[t:b,l:r]);ids=[int(k) for k in ids if unresolved[k]]
        if not ids:continue
        hits=sorted({index[k] for k in ids if k in index})
        if hits:
            root=hits[0]; g=groups[root];g['ids'].update(ids);g['evidence'].append(q)
            for old in hits[1:]:
                g['ids'].update(groups[old]['ids']);g['evidence'].extend(groups[old]['evidence']);groups[old]=None
        else:
            root=len(groups);g={'ids':set(ids),'evidence':[q]};groups.append(g)
        for k in g['ids']:index[k]=root
    result=[]
    for g in groups:
        if g is None:continue
        boxes=[q['box'] for q in g['evidence']];result.append({'box':[min(x[0] for x in boxes),min(x[1] for x in boxes),max(x[2] for x in boxes),max(x[3] for x in boxes)],'component_ids':sorted(g['ids']),'evidence':g['evidence'],'status':'review_only'})
    return result
