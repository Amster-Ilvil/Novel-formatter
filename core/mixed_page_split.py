"""Explicit manual split of a vertical-Japanese illustration page; no inference.
The source file stays immutable. Original pixel coordinates and hash are retained.
"""
from pathlib import Path
from hashlib import sha256
from PIL import Image


def split_mixed_page(source, output_dir, *, art_left, art_right, top=0, bottom=None,
                     left_text=True, right_text=False, art_top=None, art_bottom=None):
    source=Path(source); output_dir=Path(output_dir)
    with Image.open(source) as im:
        w,h=im.size; l,r,t,b=map(int,(art_left,art_right,top,h if bottom is None else bottom))
        at=t if art_top is None else int(art_top); ab=b if art_bottom is None else int(art_bottom)
        if not (0<=l<r<=w and 0<=t<b<=h and 0<=at<ab<=h):
            raise ValueError('插图边界超出原图或为空')
        if not (left_text or right_text):
            raise ValueError('请至少标记一侧正文；纯插图不需要拆分')
        if (left_text and l<1) or (right_text and r>=w):
            raise ValueError('标记的正文区域为空')
        # Order is the source's right-to-left reading order, never file name order.
        parts=[]
        if right_text:parts.append(('right','paragraph',(r,t,w,b)))
        parts.append(('art','illustration',(l,at,r,ab)))
        if left_text:parts.append(('left','paragraph',(0,t,l,b)))
        digest=sha256(source.read_bytes()).hexdigest()
        output_dir.mkdir(parents=True,exist_ok=True); result=[]
        for part,kind,box in parts:
            path=output_dir/f'{source.stem}_{part}.png'
            if path.exists():raise FileExistsError(str(path))
            im.crop(box).save(path,format='PNG')
            result.append(dict(part=part,page_type=kind,source_box=list(box),path=str(path),source_sha256=digest))
    return result
