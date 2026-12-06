"""Independent sparse vertical tracks and isolated horizontal heading review.
Image-only geometry, no labels or reference text. Never writes back OCR text.
"""
import numpy as np
from .native_local_reocr import recognize

def runs(v):
    e=np.flatnonzero(np.diff(np.r_[False,np.asarray(v,bool),False]));return list(zip(e[::2],e[1::2]))

def proposals(gray,pitch,boxes=()):
    a=np.asarray(gray); h,w=a.shape; ink=a<128
    if not 8<=pitch<=min(h,w)/3:raise ValueError('invalid pitch')
    cover=np.zeros_like(ink)
    for x,y,r,b in boxes:
        if 0<=x<r<=w and 0<=y<b<=h:cover[y:b,x:r]=True
    out=[]
    def add(box,kind):
        x,y,r,b=map(int,box); m=ink[y:b,x:r]; n=int(m.sum())
        if not n:return
        missing=float((m&~cover[y:b,x:r]).sum()/n)
        if missing>=.8:out.append(dict(box=[x,y,r,b],kind=kind,ink=n,uncovered=missing,review_only=True,auto_propagate=False))
    # A divider separates chapter number and title; each group needs its
    # own crop so a missing chapter number is not concealed by title coverage.
    # This remains review-only and preserves the existing fallback when OpenCV
    # is unavailable. It never silently changes the source page classification.
    from .native_heading_review import heading_boxes
    try:
        heading=heading_boxes(a)
    except ImportError:
        heading=[]
    if heading:
        for box in heading:add(box,'horizontal_heading_review')
        return out
    # A sparse horizontal heading is a separate orientation, not a vertical slot.
    rr=runs(ink.sum(1)>=3)
    substantial=[(y,b) for y,b in rr if b-y>=.25*pitch and ink[y:b].sum()>=2*pitch*pitch]
    if len(substantial)==1:
        y,b=substantial[0]; xs=np.flatnonzero(ink[y:b].any(0));
        if len(xs) and b-y<=1.6*pitch and xs[-1]-xs[0]>=4*pitch and ink[y:b].sum()>=.8*ink.sum():
            add((xs[0],y,xs[-1]+1,b),'horizontal_heading_review');return out
    # Independent x strips, not dominant projection peaks. Retain short tracks.
    for x,r in runs(ink.sum(0)>=3):
        if not .52*pitch<=r-x<=1.28*pitch or x<.15*pitch or r>w-.15*pitch:continue
        ys=runs(ink[:,x:r].any(1)); groups=[]
        for y,b in ys:
            if groups and y-groups[-1][1]<=1.25*pitch:groups[-1][1]=b;groups[-1][2]+=1
            else:groups.append([y,b,1])
        for y,b,k in groups:
            if b-y<2.4*pitch or k<3 or (b-y)>h*.97:continue
            if ink[y:b,x:r].sum()<.10*pitch*(b-y):continue
            add((x,y,r,b),'sparse_vertical_review')
    return sorted(out,key=lambda q:(-q['box'][0],q['box'][1]))

def readings(gray,item):
    x,y,r,b=item['box'];tile=np.ascontiguousarray(gray[y:b,x:r]); horizontal=item['kind']=='horizontal_heading_review'
    return [recognize(tile,scale=s,horizontal=horizontal) for s in (1,2)]

def review_document(doc,load_image,*,page_numbers=None,pitch_by_shape=None):
    """Audit current fused-document coverage, not individual model coverage.
    load_image(page) must validate page identity. Never treats a covered box as correct text.
    """
    from collections import defaultdict,Counter
    from .native_elastic_book_profile import measure,calibrate
    pages=[p for p in doc.get('pages',[]) if p.get('page_type') in ('paragraph','chapter','section')]
    coords=defaultdict(set); rejected=Counter(); errors=[];items=[]
    for block in doc.get('blocks',[]):
        if block.get('metadata',{}).get('consumed') or block.get('type')=='image_ref':continue
        txt=block.get('text',''); no=block.get('page')
        if '□' in txt:rejected[no]+=txt.count('□')
        if not txt.strip('□ \t\r\n'):continue
        for reg in block.get('metadata',{}).get('ocr_review_regions',[]):
            g=reg.get('column_geometry',{})
            if all(k in g for k in ('left','top','right','bottom')):
                coords[reg.get('page')].add(tuple(g[k] for k in ('left','top','right','bottom')))
    if pitch_by_shape is None:
        votes=[]
        for p in pages[3::max(1,len(pages)//12)][:14]:
            try:
                a=load_image(p); v,s=measure(a<128);votes.append((a.shape,v,s))
            except Exception as e:errors.append(dict(page=p.get('page_no'),reason='calibration: '+str(e)))
        pitch_by_shape={shape:p.pitch for shape,p in calibrate(votes).items()}
    scanned=0; pending=0
    for p in pages:
        no=p['page_no']
        if page_numbers is not None and no not in page_numbers:continue
        try:
            a=load_image(p);pitch=pitch_by_shape.get(a.shape)
            if not pitch:raise ValueError('no reliable book-local pitch')
            scanned+=1
            good=[b for b in coords[no] if 0<=b[0]<b[2]<=a.shape[1] and 0<=b[1]<b[3]<=a.shape[0]]
            for f in proposals(a,pitch,good):items.append(dict(f,page=no,source=p['image_path'].replace('\\','/').rsplit('/',1)[-1]))
            if not good or rejected[no]:items.append(dict(page=no,kind='rejected_text_review',placeholders=rejected[no],valid_boxes=len(good),review_only=True,auto_propagate=False))
        except Exception as e:pending+=1;errors.append(dict(page=no,reason=str(e)))
    return dict(schema='sparse-recovery-review-v1',review_only=True,auto_propagate=False,scanned=scanned,pending=pending,scope_pages=len(pages),profiles=[dict(shape=list(k),pitch=v) for k,v in pitch_by_shape.items()],findings=items,errors=errors)

def review_project(manager,doc,*,expected_lineage=None):
    from pathlib import Path
    from PIL import Image
    from .native_glyph_workspace import dump
    lineage=manager.current_page_lineage_hash()
    if expected_lineage is not None and lineage!=expected_lineage:raise ValueError('page lineage changed')
    project=Path(manager.active_project).resolve();paths=manager.load_page_state()['page_images']
    def load(p):
        no=int(p['page_no'])
        if not 1<=no<=len(paths):raise ValueError('invalid page number')
        path=Path(paths[no-1]).resolve()
        rel=path.relative_to(project).as_posix();ip=p['image_path'].replace('\\','/')
        if not (ip==str(path) or ip==rel or ip.endswith('/'+rel)):raise ValueError('unverified page identity')
        with Image.open(path) as im:return np.asarray(im.convert('L'))
    report=review_document(doc,load)
    if manager.current_page_lineage_hash()!=lineage:raise ValueError('page lineage changed during audit')
    out=project/'artifacts'/'native_coverage'/'sparse_review.json'
    if out.resolve()!=out:raise ValueError('redirected audit path')
    report['page_lineage_hash']=lineage;dump(out,report)
    from .native_recovery_review_queue import queue
    queue_path=out.with_name('recovery_queue.json')
    if queue_path.resolve()!=queue_path:raise ValueError('redirected recovery queue path')
    dump(queue_path,queue(doc,report))
    return dict(status='review',scanned=report['scanned'],pending=report['pending'],findings=len(report['findings']),report=str(out),queue=str(queue_path),review_only=True)
