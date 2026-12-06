"""Conservative, unlabeled mixed-page proposal for vertically typeset images.
Never applies a crop automatically. Uncertain cases remain manual review.
"""
import numpy as np
from PIL import Image


def _runs(flags):
    return [(int(a), int(b)) for a,b in np.flatnonzero(np.diff(np.r_[False,flags,False])).reshape(-1,2)]


def suggest_mixed_page(image):
    """Return source-coordinate split proposal or None. Assumes vertical text.
    Text side evidence is an isolated, narrow, vertically fragmented ink strip;
    the artwork seed must be a broad continuous high-occupancy area.
    """
    a=np.asarray(image.convert('L') if isinstance(image,Image.Image) else image)
    if a.ndim!=2: raise ValueError('Expected grayscale or PIL image')
    h,w=a.shape
    if min(h,w)<100:return None
    top=int(h*.04); end=int(h*.97)
    body=a[top:end]
    # Broad-art seed only; narrow text columns cannot create this run.
    coarse=np.asarray(Image.fromarray((body<230).astype(np.uint8)*255).resize((100,100),Image.Resampling.BOX))/255.
    dense=_runs(coarse.mean(0)>.17)
    if not dense or max(r-l for l,r in dense)<20:return None
    ink=body<210
    counts=ink.sum(0)
    runs=_runs(counts>=max(3,round(h*.0018)))
    broad=[(l,r) for l,r in runs if r-l>=.35*w]
    if not broad:return None
    l,r=max(broad,key=lambda x:x[1]-x[0])
    # Verify repeated short row runs in isolated side strips, not just stray ink.
    def side_evidence(strips):
        result=[]
        for x0,x1 in strips:
            if not .010*w<=x1-x0<=.085*w:continue
            yr=_runs(ink[:,x0:x1].any(1))
            plausible=sum(1 for y0,y1 in yr if 2<=y1-y0<=.045*h)
            if plausible>=4 and sum(y1-y0 for y0,y1 in yr)>=.035*h:
                result.append((x0,x1))
        return result
    left=side_evidence([(x,y) for x,y in runs if y<=l]);right=side_evidence([(x,y) for x,y in runs if x>=r])
    if not(left or right):return None
    # Keep all side ink, including tiny adjacent rubies/punctuation. Boundaries
    # lie in a real gutter if available; adjacent runs trigger review warning.
    lg= l-max((y for x,y in runs if y<=l),default=0)
    rg= min((x for x,y in runs if x>=r),default=w)-r
    lc=l-lg//2 if left else 0
    rc=r+rg//2 if right else w
    # For suggestions, exclude likely running header from body, but use a
    # conservative start above the measured body; never truncate lower text.
    # Header removal is NOT automatic: the dialog defaults to full height.
    warnings=[]
    if left and lg<max(4,round(w*.004)):warnings.append('左侧图文间隔过窄，请核对边界')
    if right and rg<max(4,round(w*.004)):warnings.append('右侧图文间隔过窄，请核对边界')
    # A tall artwork band separated from the short header can be cropped
    # vertically without imposing the same bounds on side text.
    row_runs=_runs((a[:,l:r]<245).sum(1)>=max(4,round((r-l)*.015)))
    tall=[(y0,y1) for y0,y1 in row_runs if y1-y0>=.45*h]
    at,ab=0,h
    if tall:
        y0,y1=max(tall,key=lambda v:v[1]-v[0]);at=max(0,y0-2);ab=min(h,y1+2)
    else:warnings.append('插图上下边界不明确，请手工确认')
    # Strip the running header only if there is a short, isolated top
    # band above the artwork and a completely blank gap across the sides.
    text_top=0
    headers=[(y0,y1) for y0,y1 in row_runs if y1<at and y1-y0<=.025*h and y1<=.035*h]
    if headers:
        side=np.concatenate(([a[:,:lc]] if left else [])+([a[:,rc:]] if right else []),axis=1)
        end_header=max(y1 for _,y1 in headers)
        cut=(end_header+at)//2
        if cut>end_header and not (side[end_header:cut]<210).any():text_top=cut
    return dict(art_left=int(lc),art_right=int(rc),top=text_top,bottom=h,art_top=at,art_bottom=ab,left_text=bool(left),right_text=bool(right),warnings=warnings,art_seed=[l,r],left_strips=left,right_strips=right,review_required=True)


def independent_body_strips(image):
    """Conservative evidence of two independent body tracks in a narrow crop.

    No fixed pitch or OCR labels. Require repeated vertical ink, comparable
    width and a real gutter; reject small ruby and continuous frame rules.
    Returns native x intervals, not final character/column segmentation.
    """
    a=np.asarray(image.convert('L') if isinstance(image,Image.Image) else image)
    h,w=a.shape
    body=a[round(h*.04):round(h*.98)]<210
    runs=_runs(body.sum(0)>=max(3,round(h*.0018)))
    candidates=[]
    for l,r in runs:
        width=r-l
        if width<max(5,round(h*.008)):continue
        ys=_runs(body[:,l:r].any(1))
        if sum(2<=b-a<=.06*h for a,b in ys)<4:continue
        if sum(b-a for a,b in ys)<.035*h:continue
        candidates.append((l,r))
    for i,(l,r) in enumerate(candidates):
        for x,y in candidates[i+1:]:
            big=max(r-l,y-x);small=min(r-l,y-x)
            if small>=.65*big and x-r>=.5*big:
                return [(l,r),(x,y)]
    return []


def scan_mixed_pages(paths):
    """Read-only suggestions, including already-labelled illustration pages."""
    found=[];errors=[]
    for i,path in enumerate(paths,1):
        try:
            with Image.open(path) as im:proposal=suggest_mixed_page(im)
            if proposal:found.append((i,proposal))
        except (OSError,ValueError) as exc:errors.append((i,str(exc)))
    return found,errors
