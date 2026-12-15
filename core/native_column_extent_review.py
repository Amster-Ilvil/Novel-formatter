"""Review-only union of old and recovered column extents. No erasure or text writeback."""
from math import floor, ceil
import numpy as np
from .native_narrow_recrop_review import _box, _intersects


def extent_candidate(image, columns, candidate):
    i = candidate['column'] - 1
    l,t,r,b = candidate['crop_box']
    a = candidate['original_box']
    union = (min(l, floor(a[0])), min(t, floor(a[1])), max(r, ceil(a[2])), max(b, ceil(a[3])))
    result = dict(box=list(union), status='unchanged', review_only=True, auto_propagate=False)
    if union == (l,t,r,b): return result
    w,h = image.size
    if not (0<=union[0]<union[2]<=w and 0<=union[1]<union[3]<=h and columns[i].hard_left<=union[0] and union[2]<=columns[i].hard_right):
        result['status']='hard_slot_veto';return result
    for j,c in enumerate(columns):
        if j==i:continue
        boxes=[(c.left,c.top,c.right,c.bottom),*c.ruby_guard_boxes,*c.ruby_candidate_boxes,*c.excluded_boxes]
        if any(_intersects(union,q) for v in boxes if (q:=_box(v)) is not None):
            result.update(status='neighbor_veto',neighbor_column=j+1);return result
    ul,ut,ur,ub=union
    with image.crop(union).convert('L') as gray:
        ink=np.asarray(gray)<220
    added=ink.copy();added[t-ut:b-ut,l-ul:r-ul]=False
    result['added_ink_pixels']=int(added.sum())
    result['added_top_ink_pixels']=int(added[:t-ut,:].sum())
    result['added_bottom_ink_pixels']=int(added[b-ut:,:].sum())
    result['added_side_ink_pixels']=result['added_ink_pixels']-result['added_top_ink_pixels']-result['added_bottom_ink_pixels']
    result['status']='ink_extension_review' if result['added_ink_pixels'] else 'blank_extension_review'
    return result
