"""ScreenAI-only native page normalization and guarded clean-page transport."""
from __future__ import annotations
from PIL import Image, ImageChops
from statistics import median
import math
VERSION='screenai_runtime_page_v4'


def clean_body_page(image):
    from adapters.column_ocr_adapter import detect_vertical_columns, _masked_column_image
    source=image.convert('RGB')
    try:
        cols=sorted(detect_vertical_columns(source,capture_ruby_candidates=True),key=lambda c:c.left,reverse=True)
    except BaseException:
        source.close();raise
    if len(cols)<5 or any(b.right>a.left for a,b in zip(cols,cols[1:])):
        return source, [], 'unverified_layout_native_input'
    canvas=Image.new('RGB',source.size,'white')
    try:
        for c in cols:
            single=_masked_column_image(source,c,background=(255,255,255),preserve_body_pixels=False)
            nxt=ImageChops.darker(canvas,single);canvas.close();single.close();canvas=nxt
        return canvas,[(c.left,c.top,c.right,c.bottom) for c in cols], 'isolated_columns_candidate'
    except BaseException:
        canvas.close();raise
    finally:
        source.close()


def _order_physical_slots(items, columns):
    """Retain validated slots even if a stray line has no confident owner.

    Unassigned boxes get a fractional *ordering* position, never a fabricated
    column identity. Coordinates remain untouched. Only validated right-to-left
    column grids are used; unsupported layouts preserve the incoming order.
    """
    if not columns or not items:
        return items
    centers=[(l+r)/2 for l,t,r,b in columns]
    if not all(math.isfinite(x) for x in centers) or any(a<=b for a,b in zip(centers,centers[1:])):
        return items
    pitch=median(a-b for a,b in zip(centers,centers[1:])) if len(centers)>1 else max(1,columns[0][2]-columns[0][0])
    def position(x):
        if x>=centers[0]:return (centers[0]-x)/pitch
        for i,(a,b) in enumerate(zip(centers,centers[1:])):
            if a>=x>=b:return i+(a-x)/(a-b)
        return len(centers)-1+(centers[-1]-x)/pitch
    def key(it):
        xs,ys=zip(*it['box'])
        idx=it.get('screenai_runtime_column_index')
        return (idx if idx is not None else position((min(xs)+max(xs))/2),min(ys))
    try:
        return sorted(items,key=key)
    except (TypeError,ValueError,KeyError,ZeroDivisionError):
        return items



def _physical_slot_tail_breaks(items, columns):
    """Add conservative paragraph hints from independently detected ink slots.

    No OCR character edits. Only adjacent matched columns on a validated dense
    single-band page are eligible. Existing native hints retain priority.
    The reflow stage still checks adjacency and quotative continuation.
    """
    if len(columns)<5 or not items:
        return
    try:
        widths=[r-l for l,t,r,b in columns]
        w=median(widths)
        centers=[(l+r)/2 for l,t,r,b in columns]
        if w<=0 or any(v<=0 for v in widths) or any(a<=b for a,b in zip(centers,centers[1:])):
            return
        pitch=median(a-b for a,b in zip(centers,centers[1:]))
        long=[c for c in columns if c[3]-c[1]>=12*w]
        if len(long)<5 or not 1.1*w<=pitch<=3*w:
            return
        top=median(c[1] for c in long)
        bottom=median(sorted(c[3] for c in long)[-max(3,len(long)//2):])
        if sum(abs(c[3]-bottom)<=2*w for c in long)<4:
            return
        for a,b in zip(items,items[1:]):
            i=a.get('screenai_runtime_column_index'); j=b.get('screenai_runtime_column_index')
            if i is None or j!=i+1 or not 0<=i<j<len(columns):
                continue
            al,at,ar,ab=columns[i]; bl,bt,br,bb=columns[j]
            _,ays=zip(*a['box']); _,bys=zip(*b['box'])
            if not (.7*w<=ar-al<=1.4*w and .7*w<=br-bl<=1.4*w):
                continue
            if not .65*pitch<=centers[i]-centers[j]<=1.35*pitch:
                continue
            if bottom-ab<3*w or not top-w*1.6<=bt<=top+1.5*w:
                continue
            if abs(max(ays)-ab)>w*1.2 or abs(min(bys)-bt)>w*1.2:
                continue
            if b.get('screenai_runtime_break_before'):
                continue
            b['screenai_runtime_break_before']={
                'method':'screenai_physical_slot_tail_v3',
                'previous_block_id':a['screenai_runtime_line_id'],
                'next_block_id':b['screenai_runtime_line_id'],
                'body_top':top,'body_bottom':bottom,'previous_bottom':ab,'next_top':bt,
                'coordinate_space':'input_pixels',
                'previous_physical_slot':i,'next_physical_slot':j,
            }
    except (TypeError,ValueError,KeyError,IndexError,ZeroDivisionError):
        # Bad or incomplete geometry must never create a speculative break.
        return


def normalize_page_blocks(blocks, *, physical_columns=(), input_status='native_input', page_key='native'):
    """Order native lines before publishing OCR. Never alter single-column calls."""
    from models.document import UnifiedDocument, Metadata, Block, BlockType, BoundingBox
    from adapters.screenai_page_order import prepare_native_vertical_pages
    if not blocks:return blocks
    doc=UnifiedDocument();doc.metadata=Metadata(source_engine='screen_ai');doc.metadata.writing_direction='vertical-rl'
    by_id={}
    for i,item in enumerate(blocks):
        try:
            w,h=item['screenai_input_size'];xs,ys=zip(*item['box']);bbox=BoundingBox.from_pixels(min(xs),min(ys),max(xs),max(ys),w,h)
        except (KeyError,ValueError,TypeError,ZeroDivisionError):return blocks
        b=Block(type=BlockType.PARAGRAPH,text=item['text'],page=1,order_in_page=i,reading_order=i,bbox=bbox,metadata=dict(item),id=f'{page_key}-{i}')
        doc.blocks.append(b);by_id[b.id]=item
    hints=prepare_native_vertical_pages(doc)
    ordered=[]
    for b in doc.blocks:
        item=dict(by_id[b.id]); md=b.metadata
        for key in ('screenai_native_page_order','screenai_detached_ruby_evidence'):
            if key in md:item[key]=md[key]
        item['screenai_runtime_input_status']=input_status
        item['screenai_runtime_order_version']=VERSION
        # Store predecessor's original native index; later reflow validates adjacency.
        item['screenai_runtime_line_id']=b.id
        if b.id in hints:item['screenai_runtime_break_before']={**hints[b.id]}
        if physical_columns:
            x0,x1=min(p[0] for p in item['box']),max(p[0] for p in item['box'])
            scores=[max(0,min(x1,r)-max(x0,l))/max(1,x1-x0) for l,t,r,d in physical_columns]
            ranks=sorted(range(len(scores)),key=lambda i:scores[i],reverse=True)
            if ranks and scores[ranks[0]]>=.55 and (len(ranks)==1 or scores[ranks[0]]-scores[ranks[1]]>=.25):
                item['screenai_runtime_column_index']=ranks[0]
        ordered.append(item)
    if physical_columns:
        ordered=_order_physical_slots(ordered,physical_columns)
    for i,it in enumerate(ordered):
        hint=it.get('screenai_runtime_break_before')
        if hint and (i==0 or ordered[i-1]['screenai_runtime_line_id']!=hint['previous_block_id']):it.pop('screenai_runtime_break_before')
    if ordered and physical_columns:
        _physical_slot_tail_breaks(ordered,physical_columns)
        matched={it['screenai_runtime_column_index'] for it in ordered if 'screenai_runtime_column_index' in it}
        ordered[0]['screenai_runtime_page_audit']={
            'physical_columns_right_to_left':[list(c) for c in physical_columns],
            'unmatched_column_indices':sorted(set(range(len(physical_columns)))-matched),
            'unmatched_line_count':sum('screenai_runtime_column_index' not in it for it in ordered),
            'physical_order_complete':all('screenai_runtime_column_index' in it for it in ordered),
            'ruby_free_status':'isolated_columns_candidate_unverified',
        }
    return ordered


def _box_bounds(item):
    xs,ys=zip(*item['box']);return min(xs),min(ys),max(xs),max(ys)


def _slot_already_has_text(items, rect):
    l,t,r,b=rect
    for it in items:
        x0,y0,x1,y1=_box_bounds(it)
        if (max(0,min(r,x1)-max(l,x0))/max(1,min(r-l,x1-x0))>.5
                and max(0,min(b,y1)-max(t,y0))/max(1,min(b-t,y1-y0))>.5):
            return True
    return False


def _retry_candidate_reason(text, items, rect):
    import unicodedata
    norm=lambda s: ''.join(c for c in unicodedata.normalize('NFC',s) if not c.isspace() and c not in '\u200b\ufeff\u00ad')
    t=norm(text)
    if len(t)<8:return 'short_or_empty'
    jp=sum('\u3040'<=c<='\u30ff' or '\u3400'<=c<='\u9fff' for c in t)
    if jp/len(t)<.65:return 'non_japanese_noise'
    if t in ''.join(norm(x['text']) for x in items):return 'possible_duplicate'
    if _slot_already_has_text(items,rect):return 'overlapping_existing_line'
    return 'eligible_geometry_candidate'


def _project_retry_quad(q, offset, page_size):
    if q is None:return None
    dx,dy=offset;w,h=page_size
    return [[max(0,min(w,x+dx)),max(0,min(h,y+dy))] for x,y in q]


def _evaluate_retry_candidate(ev, items, columns, page_size):
    i=ev['slot'];l,t,r,b=columns[i];width=max(1,r-l)
    reason=_retry_candidate_reason(ev['text'],items,columns[i]);mapped=[]
    for item in ev['lines']:
        q=_project_retry_quad(item['box'],ev['page_offset'],page_size);xs,ys=zip(*q)
        x0,x1,y0,y1=min(xs),max(xs),min(ys),max(ys)
        # Native boxes may extend to adjacent antialias/padding pixels. Require
        # center in the physical column and substantial overlap; no forced slot.
        if (not l<=((x0+x1)/2)<=r or not t-width*.5<=y0<y1<=b+width*.5
                or max(0,min(r,x1)-max(l,x0))/max(1,x1-x0)<.5):
            if reason=='eligible_geometry_candidate':reason='candidate_outside_slot'
        mapped.append(q)
    return reason,mapped


def apply_retry_candidates(ordered, columns, page_key, page_size, *, promote=False):
    """Evaluate stored original retry evidence using the same production policy.

    Evidence-only is lossless. Experimental promotion adds only independently
    mapped missing slots; raw crop-local evidence and transformation stay stored.
    """
    import copy
    if not ordered:return ordered
    audit=ordered[0].get('screenai_runtime_page_audit',{})
    retry=audit.get('local_retry')
    if not retry:return ordered
    missing=list(audit.get('unmatched_column_indices',[]));promoted=[]
    retry['mode']='promote_experimental' if promote else 'evidence_only'
    for ev in retry['candidates']:
        i=ev['slot'];ev['promoted']=False
        if i not in missing or not 0<=i<len(columns):
            ev['reason']='slot_not_missing';continue
        reason,mapped=_evaluate_retry_candidate(ev,ordered+promoted,columns,page_size)
        ev['reason']=reason;ev['page_boxes']=mapped
        if not promote or reason!='eligible_geometry_candidate' or not ev['lines']:continue
        for n,(item,q) in enumerate(zip(ev['lines'],mapped)):
            it=copy.deepcopy(item);it['box']=q;it['screenai_input_size']=list(page_size)
            # Raw native rectangles stay crop-local with explicit source frame;
            # input_box fields are transformed back to full-page coordinates.
            native=it.get('screenai_native',{})
            native['retry_coordinate_frame']={'space':'crop_processed_pixels','crop_input_size':ev['crop_size'],
                'crop_processed_size':item.get('screenai_processed_size'),'page_offset':ev['page_offset']}
            for word in native.get('words',[]):
                word['input_box']=_project_retry_quad(word.get('input_box'),ev['page_offset'],page_size)
                for symbol in word.get('symbols',[]):
                    symbol['input_box']=_project_retry_quad(symbol.get('input_box'),ev['page_offset'],page_size)
            # The crop-local raw evidence is accessible via the audit, not
            # misrepresented as full-page ruby evidence.
            it.pop('screenai_ruby_geometry_evidence',None)
            it.update(screenai_runtime_input_status='missing_slot_local_retry',screenai_runtime_order_version=VERSION,
                screenai_runtime_line_id=f'{page_key}-retry-{i}-{n}',screenai_runtime_column_index=i)
            promoted.append(it)
        ev['promoted']=True
    if not promoted:return ordered
    ordered[0].pop('screenai_runtime_page_audit',None)
    result=_order_physical_slots(ordered+promoted,columns)
    for i,it in enumerate(result):
        hint=it.get('screenai_runtime_break_before')
        if hint and (i==0 or result[i-1]['screenai_runtime_line_id']!=hint['previous_block_id']):it.pop('screenai_runtime_break_before')
    _physical_slot_tail_breaks(result,columns)
    audit['unmatched_column_indices_before_retry']=missing
    matched={it['screenai_runtime_column_index'] for it in result if 'screenai_runtime_column_index' in it}
    audit['unmatched_column_indices']=sorted(set(range(len(columns)))-matched)
    audit['unmatched_line_count']=sum('screenai_runtime_column_index' not in it for it in result)
    audit['physical_order_complete']=not audit['unmatched_line_count']
    result[0]['screenai_runtime_page_audit']=audit
    return result


def _retry_missing_columns(session,path,ordered,columns,page_key,*,promote=False):
    """Run only unassigned physical slots. Preserve local OCR and coordinate transform.

    Evidence mode is deliberately separate from text promotion. No reference or
    other OCR outputs are consulted. A short/overlapping candidate stays evidence.
    """
    from adapters.column_ocr_adapter import detect_vertical_columns,_masked_column_image
    from PIL import ImageOps
    import tempfile,hashlib,time
    from pathlib import Path
    if not ordered or not columns:return ordered
    audit=ordered[0].get('screenai_runtime_page_audit',{})
    missing=list(audit.get('unmatched_column_indices',[]))
    if not missing:return ordered
    start=time.perf_counter();evidence=[]
    with Image.open(path) as im:
        source=im.convert('RGB')
    try:
        det=sorted(detect_vertical_columns(source,capture_ruby_candidates=True),key=lambda c:c.left,reverse=True)
        if [(c.left,c.top,c.right,c.bottom) for c in det]!=[tuple(c) for c in columns]:
            audit['local_retry_status']='physical_grid_changed';return ordered
        with tempfile.TemporaryDirectory(prefix='screenai-retry-') as tmp:
            for i in missing:
                if getattr(session,'cancel_check',None) and session.cancel_check():return None
                c=det[i];l,t,r,b=columns[i];rect=(max(0,l-3),max(0,t-3),min(source.width,r+3),min(source.height,b+3))
                full=_masked_column_image(source,c,background=(255,255,255),preserve_body_pixels=False)
                try:
                    crop=ImageOps.expand(full.crop(rect),border=16,fill='white')
                finally:full.close()
                target=Path(tmp)/f'{i}.png';crop.save(target,compress_level=1);size=crop.size;crop.close()
                tic=time.perf_counter();result=next(session.iter_recognize([str(target)]),None)
                if result is None:return None
                _,raw,error=result
                if error or raw is None:raise RuntimeError(error or 'ScreenAI local retry failed')
                raw=sorted(raw,key=lambda x:_box_bounds(x)[1]);text=''.join(x['text'] for x in raw)
                dx=rect[0]-16;dy=rect[1]-16
                ev={'slot':i,'slot_box':list(columns[i]),'crop_rect':list(rect),'crop_size':list(size),'page_offset':[dx,dy],
                    'input_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'text':text,'lines':raw,
                    'seconds':time.perf_counter()-tic,'promoted':False}
                evidence.append(ev)
    finally:source.close()
    audit['local_retry']={'mode':'evidence_only','candidates':evidence,'seconds':time.perf_counter()-start}
    return apply_retry_candidates(ordered,columns,page_key,source.size,promote=promote)


def recognize_runtime_page(session,path,*,clean=False,retry_mode="off"):
    """Execute inside the existing persistent worker dispatch, never touch source."""
    import tempfile,hashlib
    from pathlib import Path
    cols=[];status='native_input';input_sha=None
    source_sha=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    page_key=f'{Path(path).stem}:{source_sha[:16]}'
    if clean:
        with tempfile.TemporaryDirectory(prefix='screenai-clean-') as tmp:
            with Image.open(path) as image:
                try: canvas,cols,status=clean_body_page(image)
                except Exception as exc:
                    # No silent data loss: native input and explicit status.
                    canvas=image.convert('RGB');status='native_input_detector_error:'+str(exc)
            try:
                target=Path(tmp)/'input.png';canvas.save(target,compress_level=1)
            finally:canvas.close()
            input_sha=hashlib.sha256(target.read_bytes()).hexdigest()
            result=next(session.iter_recognize([str(target)]),None)
    else:
        result=next(session.iter_recognize([path]),None)
    if result is None:return None
    _,blocks,error=result
    if error or blocks is None:return str(path),blocks,error
    if cols and not blocks:
        # A real physical page must not silently become blank after masking.
        result=next(session.iter_recognize([path]),None)
        if result is None:return None
        _,blocks,error=result
        if error or not blocks:return str(path),None,error or 'ScreenAI 有正文物理列但两次识别均为空'
        cols=[];status='clean_empty_native_retry';input_sha=source_sha
    ordered=normalize_page_blocks(blocks,physical_columns=cols,input_status=status,page_key=page_key)
    if ordered:
        audit=ordered[0].setdefault('screenai_runtime_page_audit',{})
        audit.update(source_sha256=source_sha,actual_input_sha256=input_sha or source_sha,input_status=status)
    if retry_mode in ('evidence','promote') and cols and ordered:
        ordered=_retry_missing_columns(session,path,ordered,cols,page_key,promote=retry_mode=='promote')
        if ordered is None:return None
    return str(path),ordered,None
