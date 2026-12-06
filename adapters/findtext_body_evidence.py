"""Independent full-page findtext body source, never a local automatic voter."""
from __future__ import annotations
import copy, hashlib, math
from pathlib import Path
from PIL import Image
from models.document import UnifiedDocument, Block, BlockType, BoundingBox
from adapters.ruby_result_cache import file_sha256

ENGINE = 'findtext_centernet'
FIELD = 'findtext_full_page_evidence'


def _body_box(line, glyphs, w, h):
    # Use non-reading glyph geometry. Ruby overhang must not shift a column
    # centre into its neighbour. Retain the upstream line box separately.
    coords = []
    for g in glyphs:
        if g.get('ruby') and not g.get('rubybase'):
            continue
        try:
            x,y,gw,gh = (float(g[k]) for k in ('cx','cy','w','h'))
        except (KeyError, ValueError, TypeError):
            continue
        if all(math.isfinite(v) for v in (x,y,gw,gh)) and gw>0 and gh>0:
            coords.append((x-gw/2,y-gh/2,x+gw/2,y+gh/2))
    if coords:
        x1,y1,x2,y2 = (min(x[0] for x in coords), min(x[1] for x in coords),max(x[2] for x in coords),max(x[3] for x in coords))
    else:
        # No body glyph evidence: do not manufacture column geometry from Ruby.
        return None
    x1,y1,x2,y2 = max(0,x1),max(0,y1),min(w,x2),min(h,y2)
    if x2<=x1 or y2<=y1:return None
    return BoundingBox.from_pixels(x1,y1,x2,y2,w,h)


def collect_fourth_source(documents):
    """Restore a fourth document without affecting comparison or fusion.

    Unmatched native lines survive as unassigned observations. Missing pages
    remain missing, not empty successful votes. All source glyphs are retained.
    """
    records = [(d,getattr(d.metadata,FIELD,None)) for d in documents if getattr(d.metadata,FIELD,None) is not None]
    if not records:return None,{}
    if len(records)!=1:raise ValueError('findtextCenterNet 整页证据重复')
    source, data=records[0]
    if data.get('schema')!=1:raise ValueError('未知 findtextCenterNet 证据版本')
    doc=UnifiedDocument();doc.metadata.source_engine=ENGINE
    geometry={}
    lookup={str(p.page_no):p for p in source.pages}
    for key, record in data.get('pages',{}).items():
        if key not in lookup:raise ValueError('findtextCenterNet 证据缺少原始页面')
        page=lookup[key]; path=Path(page.image_path)
        if file_sha256(path)!=record['source_sha256']:raise ValueError('findtextCenterNet 原图哈希不同，拒绝误配')
        with Image.open(path) as im:w,h=im.size
        payload=record['payload'];doc.pages.append(copy.deepcopy(page));n=int(page.page_no)
        groups={}
        for g in payload['box']:
            if isinstance(g,dict):groups.setdefault((g.get('blockidx'),g.get('lineidx')),[]).append(g)
        # Preserve full upstream glyph records including those not owned by a line.
        geometry[n]={'source_sha256':record['source_sha256'],'status':'recognized','line_count':len(payload['line']),
                     'noruby':payload.get('noruby',''),'aozora':payload.get('aozora',''),
                     'native_lines':payload['line'],'glyphs':payload['box'], 'requires_visual_review':True}
        for i,line in enumerate(payload['line']):
            if not isinstance(line,dict):raise ValueError('findtextCenterNet 原生行结构异常')
            text=line.get('noruby')
            if not isinstance(text,str):raise ValueError('findtextCenterNet 缺少独立正文 noruby 字段')
            bbox=_body_box(line,groups.get((line.get('blockidx'),line.get('lineidx')),[]),w,h)
            block_id=hashlib.sha256(f'{record["source_sha256"]}:{n}:{i}:findtext'.encode()).hexdigest()
            doc.blocks.append(Block(BlockType.PARAGRAPH,text=text,ocr_raw=text,page=n,bbox=bbox,reading_order=i,id=block_id,metadata={'findtext_native_line':i}))
    return doc,geometry
