"""Conservative image-only first-pass vertical geometry repair.
No recognition, text, reference EPUB, or cross-book state. The caller keeps
original geometry if evidence is insufficient. Do not use for illustrations.
"""
import numpy as np
from .native_sparse_recovery import runs


def _ink_count(ink,box):
    x,y,r,b=box
    return int(ink[y:b,x:r].sum())


def _supported_empty_slot(center, anchors, width):
    """Find a locally repeated pitch without requiring occupied adjacent slots."""
    bands=sorted({(l+r)*.5 for l,_,r,_ in anchors},key=lambda x:abs(x-center))[:8]
    if len(bands)<3:
        return False
    # An observed gap may span several empty slots. A pitch cannot be
    # smaller than the type or so large that a Ruby-run alone fits it.
    for i,a in enumerate(bands):
        for b in bands[i+1:]:
            for slots in range(1,5):
                step=abs(a-b)/slots
                if not 1.18*width<=step<=2.25*width:
                    continue
                if not .84*step<=abs(bands[0]-center)<=1.16*step:
                    continue
                support=[]
                for x in bands:
                    k=round((x-center)/step)
                    if 1<=abs(k)<=5 and abs(x-center-k*step)<=.16*step:
                        support.append(k)
                seen=set(support)
                # One actually occupied neighbour anchors the run. The next
                # observations can sit beyond gaps or on the same side.
                if len(seen)>=3 and any(abs(k)==1 for k in seen) and len(seen)==len(support):
                    return True
    return False


def _body_rows(ink, box, width):
    """Require dispersed, character-sized strokes, not a scan edge or note."""
    x,y,r,b=box
    if b-y<5.5*width:
        return False
    import cv2
    small=ink[y:b,x:r].astype(np.uint8)
    _,_,stats,centers=cv2.connectedComponentsWithStats(small,8)
    heights=stats[:,3]; widths=stats[:,2]; areas=stats[:,4]
    active=(heights>=.24*width)&(heights<=1.65*width)&(widths>=.23*width)&(areas>=.023*width**2)
    active[0]=False
    yy=sorted(float(c) for c in centers[active,1])
    accepted=[]
    for v in yy:
        if not accepted or v-accepted[-1]>=.53*width:
            accepted.append(v)
    return len(accepted)>=6 and len({min(2,int(v*3/(b-y))) for v in accepted})==3


def _native_edge_slack(box, width, gray, boxes):
    """Only for new slots: retain a glyph edge within a tiny free side margin."""
    x,y,r,b=box
    pad=max(1,min(3,round(.05*width)))
    left=max([x-pad,0]+[rr for l,t,rr,bb in boxes if rr<=x and t<b and bb>y])
    right=min([r+pad,gray.shape[1]]+[l for l,t,rr,bb in boxes if l>=r and t<b and bb>y])
    # Do not reveal an empty lane, nor grow the y interval of a proposed slot.
    return (left if (gray[y:b,left:x]<130).any() else x,y,
            right if (gray[y:b,r:right]<130).any() else r,b)


def repair(gray, boxes, *, max_columns=80):
    """Return (replacement indices, native rectangles, diagnostic reason).

    A sparse-page replacement requires a coherent vertical track set covering
    most dark ink. Dense-page additions require a locally supported pitch and
    a track aligned with the existing vertical grid. Clipped narrow tracks may be replaced only with ink-ownership evidence.
    """
    a=np.asarray(gray); ink=a<128; h,w=ink.shape
    total=int(ink.sum())
    if not total or ink.mean()>.095 or w>1.15*h or w<.20*h:
        return (),(), 'outside_scope'
    # Wide artwork is not a vertical track. The width estimate is based on
    # tall, substantial dark-ink strips, not page-height harmonics on sparse pages.
    widths=[]
    for x,r in runs(ink.sum(0)>=3):
        n=r-x
        if not max(8,h*.006)<=n<=h*.036:continue
        yy=np.flatnonzero(ink[:,x:r].any(1))
        if len(yy) and yy[-1]-yy[0]>=3*n and ink[:,x:r].sum()>=.12*n*(yy[-1]-yy[0]):widths.append(n)
    if len(widths)<2:return (),(), 'insufficient_tracks'
    # Require repeated widths. Select by frequency, then larger body-scale mode.
    v=np.asarray(widths,float)
    k=max(range(len(v)),key=lambda i:(int((abs(v-v[i])<=.18*v[i]).sum()),v[i]))
    group=v[abs(v-v[k])<=.18*v[k]]
    if len(group)<2:return (),(), 'unstable_width'
    pitch=float(np.median(group))*1.06
    if not 8<=pitch<=min(h,w)/3:return (),(), 'invalid_pitch'
    # Isolated bottom page number / running footer is not body. Its ink
    # remains on original page and in post-OCR audit; never erase from source.
    footer=np.zeros_like(ink)
    bands=runs(ink.sum(1)>=3)
    for j,(y,b) in enumerate(bands):
        if y>.90*h and b-y<=1.25*pitch and j and y-bands[j-1][1]>=1.5*pitch:
            footer[y:b]=ink[y:b]
    body=ink&~footer
    body_total=int(body.sum())
    tracks=[]
    for x,r in runs(body.sum(0)>=3):
        if not .76*pitch<=r-x<=1.20*pitch:continue
        ys=runs(body[:,x:r].any(1));groups=[]
        for y,b in ys:
            if groups and y-groups[-1][1]<=1.55*pitch:
                groups[-1][1]=b;groups[-1][2]+=1
            else:groups.append([y,b,1])
        for y,b,k in groups:
            if b-y>=2.4*pitch and k>=3 and b-y<h*.97 and body[y:b,x:r].sum()>=.09*pitch*(b-y):
                tracks.append((int(x),int(y),int(r),int(b)))
    # Require a body-scale width and reject edge / rule-like boxes.
    tracks=[b for b in tracks if .76*pitch<=b[2]-b[0]<=1.20*pitch and b[0]>.025*w and b[2]<.975*w and b[1]>.018*h and b[3]<.965*h]
    if len(tracks)<2:return (),(), 'insufficient_body_tracks'
    cover=np.zeros_like(ink)
    for x,y,r,b in boxes:cover[y:b,x:r]=True
    prior=int((ink&cover).sum())
    centers=np.array([(b[0]+b[2])/2 for b in tracks]); gaps=np.abs(centers[:,None]-centers[None,:])
    # One or more other body tracks at plausible column pitch. A gap of two
    # columns is allowed on sparse dialogue pages. No requirement of fixed y pitch.
    aligned=((gaps>=1.16*pitch)&(gaps<=2.10*pitch))|((gaps>=2.40*pitch)&(gaps<=3.95*pitch))
    tracks=[b for i,b in enumerate(tracks) if aligned[i].any()]
    if len(tracks)<2:return (),(), 'isolated_strips'
    mass=sum(_ink_count(ink,b) for b in tracks)
    if ink.mean()<.018 and mass>=.76*body_total and mass>=.58*total and prior<.45*mass and len(tracks)<=12:
        return tuple(range(len(boxes))),tuple(tracks),'sparse_replace'
    # Whole-page coverage does not gate additive rescue of an empty slot.
    # Replacing a pre-existing crop still needs the original conservative proof.
    if len(boxes)<4:return (),(), 'uncertain_page'
    good=[b for b in boxes if .65*pitch<=b[2]-b[0]<=1.65*pitch and b[3]-b[1]>=4*pitch]
    if len(good)<3:return (),(), 'insufficient_existing_body'
    body_width=float(np.median([r-l for l,_,r,_ in good]))
    added=[]; removed=[]
    for x,y,r,b in tracks:
        hits=[i for i,(xx,yy,rr,bb) in enumerate(boxes) if x<rr and r>xx and y<bb and b>yy]
        if hits:
            if len(hits)!=1 or prior<.65*total:continue
            i=hits[0];xx,yy,rr,bb=boxes[i]
            if i in removed or rr-xx>=.68*pitch:continue
            # A clipped narrow column may be replaced only when essentially
            # all its non-footer ink belongs to the wider independent track.
            overlap=int(body[max(y,yy):min(b,bb),max(x,xx):min(r,rr)].sum())
            old=int(body[yy:bb,xx:rr].sum());new=int(body[y:b,x:r].sum())
            if not old or overlap<.985*old or new<1.55*old:continue
            if not any(j!=i and 1.16*pitch<=abs((x+r-q[0]-q[2])/2)<=2.10*pitch for j,q in enumerate(boxes) if q in good):continue
            removed.append(i);added.append((x,y,r,b));continue
        candidate=(x,y,r,b)
        if not _supported_empty_slot((x+r)/2,good,body_width):continue
        if not _body_rows(body,candidate,body_width):continue
        added.append(_native_edge_slack(candidate,body_width,a,boxes))
    if added and len(boxes)-len(removed)+len(added)<=max_columns and len(added)<=4:return tuple(removed),tuple(added),'missing_tracks'
    return (),(), 'no_safe_change'
