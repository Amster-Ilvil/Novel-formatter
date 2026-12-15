"""Native page column envelope audit (V56). No OCR strings, resizing or prior removal masks.
Fresh layout centres seed a shared pitch grid, not the previous rectangle edges.
Derived images are previews; uncertain component ownership is never certified text.
"""
import numpy as np
import cv2


def background_path(free, target):
    """4-connected background path; horizontal travel only along a free run.
    Returns one x per row, with any horizontal segment on the current row.
    """
    h,w=free.shape
    straight=np.flatnonzero(free.all(0))
    if len(straight):return np.full(h,int(min(straight,key=lambda x:abs(x-target))),np.int32)
    if not free.any(1).all():return None
    # At each row, a connected free run is reachable iff it overlaps a
    # reachable run above. Store predecessor x for backtracking.
    reach=np.zeros_like(free);reach[0]=free[0]
    prev=np.full((h,w),-1,np.int16 if w<32767 else np.int32)
    for y in range(1,h):
        runs=np.flatnonzero(np.diff(np.r_[False,free[y],False]))
        for l,r in zip(runs[::2],runs[1::2]):
            common=np.flatnonzero(reach[y-1,l:r])+l
            if not len(common):continue
            reach[y,l:r]=True
            xs=np.arange(l,r);idx=np.searchsorted(common,xs);a=common[np.maximum(0,idx-1)];b=common[np.minimum(len(common)-1,idx)]
            prev[y,l:r]=np.where(abs(a-xs)<=abs(b-xs),a,b)
        if not reach[y].any():return None
    x=int(min(np.flatnonzero(reach[-1]),key=lambda x:abs(x-target)));p=np.zeros(h,np.int32);p[-1]=x
    for y in range(h-1,0,-1):p[y-1]=prev[y,p[y]]
    # Horizontal transition runs along current row, from p[y-1] to p[y].
    return p


def page_grid(columns):
    centers=np.array([(c.left+c.right-1)/2 for c in columns],float)
    widths=np.array([c.right-c.left for c in columns],float)
    distances=abs(np.diff(centers));distances=distances[distances>max(8,np.median(widths)*1.2)]
    if len(distances)<3:return None
    p=float(np.median(distances));valid=distances[(distances>.75*p)&(distances<1.25*p)]
    if len(valid)<3:return None
    p=float(np.median(valid));k=np.round((centers-centers[0])/p)
    if len(set(k))!=len(k):return None
    # Robust linear fit, excludes atypical title/outlier centres.
    for _ in range(2):
        phase=float(np.median(centers-k*p));good=abs(centers-(phase+k*p))<.16*p
        if good.sum()<4:return None
        p,phase=np.polyfit(k[good],centers[good],1)
    if p<=0:return None
    return centers,phase+k*p,float(p),good


def refine_page(page,columns,threshold=220,body_x_bounds=None):
    """One full page, freshly detected columns. Output independent previews and
    conservative native rectangle expansions. A curved separator is not a rectangle.
    """
    grid=page_grid(columns)
    if grid is None:return [dict(accepted=False,reason='no_regular_grid') for c in columns]
    centers,fitted,pitch,good=grid
    # Learn the full-size body band from the page, not a fixed 30 px ceiling.
    # Median detector width is a scale prior only; pitch caps neighbour access.
    width=float(np.median([c.right-c.left for c,g in zip(columns,good) if g]));half=max(width*.48,pitch*.275)
    H,W=page.shape;out=[]
    xmin,xmax=body_x_bounds or (0,W)
    _,full_labels,full_stats,_=cv2.connectedComponentsWithStats((page<threshold).astype(np.uint8),8)
    for i,c in enumerate(columns):
        center=float(fitted[i]);t,b=int(c.top),int(c.bottom)
        if not good[i] or c.width>pitch*.85 or b<=t:
            out.append(dict(accepted=False,reason='nonregular_column'));continue
        # Midpoints are safe for neighbour isolation; use fresh page grid even
        # if a neighbouring short column was not detected.
        a=max(xmin,int(round(center-pitch/2)));z=min(xmax,int(round(center+pitch/2)))
        if z-a<3:
            out.append(dict(accepted=False,reason='invalid_slot'));continue
        raw=page[t:b,a:z];ink=raw<threshold;h,w=ink.shape;mid=center-a;xx=np.arange(w)[None,:]
        n,lab,st,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
        owner=np.zeros(n,np.int8);owner[0]=9
        # Components whose centres lie in the common body cell are preserved
        # whole, including disconnected radical strokes. Exterior small marks
        # are candidates for annotation, not a claim of verified Ruby labels.
        for j,(x,y,ww,hh,area) in enumerate(st[1:],1):
            cx=x+(ww-1)/2;end=x+ww-1
            if (mid-pitch*.36<=cx<=mid+half) or (x<=mid+half*.72 and end>=mid-half*.72):owner[j]=0
            elif end<mid:owner[j]=-1
            else:owner[j]=1
        body=ink&(owner[lab]==0);left=ink&(owner[lab]==-1);right=ink&(owner[lab]==1)
        if not body.any():out.append(dict(accepted=False,reason='no_body'));continue
        body_full_ids=np.unique(full_labels[t:b,a:z][body]);full_boxes=full_stats[body_full_ids]
        if ((full_boxes[:,0]<a)|(full_boxes[:,0]+full_boxes[:,2]>z)).any():
            out.append(dict(accepted=False,reason='page_component_crosses_slot',center=center,roi=[a,t,z,b]));continue
        ly=np.min(np.where(body,xx,w),axis=1);ry=np.max(np.where(body,xx,-1),axis=1)
        ll=np.max(np.where(left,xx,-1),axis=1);rr=np.min(np.where(right,xx,w),axis=1)
        # Keep each side outside the complete owned body and inside the adjacent
        # annotation. No fixed +/-5 window and no restriction on horizontal
        # travel through a single connected background row.
        lp=background_path((~ink)&(xx>ll[:,None])&(xx<ly[:,None])&(xx<mid),mid-pitch*.36-1)
        rp=background_path((~ink)&(xx>ry[:,None])&(xx<rr[:,None])&(xx>mid),mid+half+1)
        if lp is None or rp is None or (lp>=rp).any():
            out.append(dict(accepted=False,reason='ownership_gap',center=center,roi=[a,t,z,b]));continue
        mask=(xx<lp[:,None])|(xx>rp[:,None]);removed=ink&mask
        ids=set(np.unique(lab[removed]))-{0};remaining=set(np.unique(lab[ink&~removed]))-{0}
        if ids&remaining or (removed&body).any() or (ink&~body&~removed).any():
            out.append(dict(accepted=False,reason='component_guard',center=center,roi=[a,t,z,b]));continue
        clean=raw.copy();clean[mask]=255
        by,bx=np.where(clean<240);L=int(bx.min());R=int(bx.max())
        # Rectangular outside envelope, including one pixel of paper on each side.
        # Its contents must be the cleaned raster, never the original unmasked ROI.
        if L==0 or R==w-1:
            out.append(dict(accepted=False,reason='no_outer_margin',center=center,roi=[a,t,z,b]));continue
        rect=[a+L-1,t,a+R+2,b]
        _,stronglab,_,_=cv2.connectedComponentsWithStats((raw<240).astype(np.uint8),8)
        removed240=(raw<240)&mask; retained240=(raw<240)&~mask
        bridge240=(set(np.unique(stronglab[removed240]))&set(np.unique(stronglab[retained240])))-{0}
        out.append(dict(accepted=True,reason='preview',threshold=threshold,bridge240=len(bridge240),
                        needs_review=bool(bridge240 or rect[2]-rect[0]>.76*pitch),center=center,pitch=pitch,roi=[a,t,z,b],bounds=rect,raw=raw,clean=clean,left=lp,right=rp,body=body,removed=removed,removed_ink=int(removed.sum()),old_cut_ink=int((body&((xx<c.left-a)|(xx>=c.right-a))).sum()),old_edge_ink=int((body&((xx==c.left-a)|(xx==c.right-a-1))).sum())))
    return out


def detect_native_page(image, *, fixed_region_rect=None):
    """Explicit alternative full-page detector for review/derived columns.
    Does not modify canonical geometry caches or the original image.
    """
    from PIL import Image
    from adapters.column_ocr_adapter import detect_vertical_columns
    if isinstance(image,Image.Image):
        rgb=image.convert('RGB')
    else:
        with Image.open(image) as src:rgb=src.convert('RGB')
    try:
        cols=detect_vertical_columns(rgb,fixed_region_rect=fixed_region_rect)
        bounds=None if fixed_region_rect is None else (int(np.floor(fixed_region_rect[0]*rgb.width)),int(np.ceil(fixed_region_rect[2]*rgb.width)))
        return cols,refine_page(np.asarray(rgb.convert('L')),cols,body_x_bounds=bounds)
    finally:rgb.close()
