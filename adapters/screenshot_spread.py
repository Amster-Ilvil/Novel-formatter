"""Conservative, lossless page splitting for digital book screenshots.

A central white corridor plus two text-like halves is required in auto mode.
A user-confirmed spread can additionally retain an empty half as a blank page.
No overlap, interpolation, thresholding of output, or implicit page deletion.
"""
from __future__ import annotations
from dataclasses import dataclass
from PIL import Image, ImageOps

@dataclass(frozen=True)
class SpreadDecision:
    split: bool
    reason: str
    gutter_x: int | None = None
    blank_left: bool = False
    blank_right: bool = False


def _half_stats(gray: Image.Image, x0: int, x1: int) -> tuple[float, int, float, bool]:
    w,h=gray.size
    # Use inner rows to exclude running heads/page numbers in text-likeness.
    with gray.crop((x0,max(0,int(h*.035)),x1,min(h,int(h*.965)))) as half:
        hist=half.histogram(); total=half.width*half.height
        ink=sum(hist[:220])/max(1,total)
        with half.point(lambda v:255 if v<220 else 0) as mask:
            with mask.resize((mask.width,1),Image.Resampling.BOX) as profile:
                values=list(profile.getdata())
        active=[v>=7 for v in values]
        runs=sum(v and (i==0 or not active[i-1]) for i,v in enumerate(active))
        maxrun=cur=0
        for v in active:
            cur=cur+1 if v else 0; maxrun=max(maxrun,cur)
        width_share=maxrun/max(1,len(values))
    # Only an entirely near-white half is eligible for a blank classification;
    # tiny titles, marks, page numbers and marginalia must stay visible to OCR.
    with gray.crop((x0,0,x1,h)) as full:
        blank=full.getextrema()[0]>=240 and sum(full.histogram()[:250])<=max(1,full.width*4)
    return ink,runs,width_share,blank


def detect_screenshot_spread(image: Image.Image, *, include_blank_half: bool=False) -> SpreadDecision:
    w,h=image.size
    if w<640 or h<320 or not 1.20<=w/h<=2.25:
        return SpreadDecision(False,'not_landscape_spread')
    # Transparent screenshot pixels are ambiguous; don't treat them as white.
    if 'A' in image.getbands() and image.getchannel('A').getextrema()!=(255,255):
        return SpreadDecision(False,'nonopaque_source')
    with ImageOps.grayscale(image) as gray:
        seam=w//2; margin=max(6,round(w*.008))
        # Digital captures use exact viewport midpoint. Refuse if the full-height
        # corridor contains any visible stroke; do not search for a nearby gap
        # inside a paragraph and accidentally split a single page.
        with gray.crop((seam-margin,0,seam+margin,h)) as strip:
            # Up to 2 edge rows can contain a near-white viewport border.
            with strip.crop((0,2,strip.width,h-2)) as inner:
                clear=inner.getextrema()[0]>=245 and strip.getextrema()[0]>=240
            if not clear:
                return SpreadDecision(False,'center_not_clear')
        left=_half_stats(gray,0,seam); right=_half_stats(gray,seam,w)
        def textlike(s):
            ink,runs,maxrun,_=s
            return .0015<=ink<=.22 and runs>=3 and maxrun<=.15
        lt,rt=textlike(left),textlike(right)
        if lt and rt:
            return SpreadDecision(True,'two_text_halves',seam)
        # A known spread can finish with a single narrow column on one page.
        def sparse(s):
            ink,runs,maxrun,_=s
            return .0015<=ink<=.12 and runs>=1 and maxrun<=.035
        if include_blank_half and ((lt and sparse(right)) or (rt and sparse(left))):
            return SpreadDecision(True,'confirmed_sparse_half',seam)
        if (lt and right[3]) or (rt and left[3]):
            return SpreadDecision(include_blank_half,'confirmed_blank_half' if include_blank_half else 'single_sided_review',seam,left[3],right[3])
        return SpreadDecision(False,'insufficient_text_or_artwork')


def split_screenshot(image: Image.Image, *, include_blank_half: bool=False, order: str='right_to_left'):
    """Return decision and owned images with half-open boxes in source pixels."""
    d=detect_screenshot_spread(image,include_blank_half=include_blank_half)
    w,h=image.size
    if not d.split:
        return d,[('single',image.copy(),(0,0,w,h),False)]
    x=d.gutter_x
    specs=[('left',(0,0,x,h),d.blank_left),('right',(x,0,w,h),d.blank_right)]
    if order!='left_to_right': specs.reverse()
    return d,[(part,image.crop(box),box,blank) for part,box,blank in specs]
