"""Full-source, reference-free book inventory. Safe, opt-in, resumable per page.

This is a pre-recognition source audit, not a publication approval. Source pixels
and coordinates remain intact. A missing/failed page is never counted complete.
"""
from __future__ import annotations
import collections, hashlib, json, os, re, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from adapters.native_page_inventory import audit_page, rect, digest, SCHEMA

IMAGE_EXTS={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.jp2'}

def _order(p):return tuple((0,int(s)) if s.isdigit() else (1,s.casefold()) for s in re.split(r'(\d+)',p.name))
def _sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def _atomic(path,data):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8');os.replace(tmp,path)
def _config_hash(d):return hashlib.sha256(json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def source_pages(source):
    root=Path(source).expanduser().resolve();root=root/'source'/'original' if (root/'source'/'original').is_dir() else root
    if not root.is_dir():raise ValueError('source image folder or project directory required')
    paths=sorted((p for p in root.iterdir() if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in IMAGE_EXTS),key=_order)
    if not paths:raise ValueError('no supported source images')
    if any(p.is_symlink() for p in paths):raise ValueError('source symlink not permitted')
    return paths

def pixel_roi(shape,config):
    h,w=shape
    if 'body_rect' in config and 'body_normalized' in config:raise ValueError('conflicting body rectangles')
    if 'body_normalized' in config:
        v=config['body_normalized'];
        if len(v)!=4 or any(not 0<=x<=1 for x in v):raise ValueError('invalid normalized body rect')
        return rect([round(a*b) for a,b in zip(v,(w,h,w,h))],shape)
    return rect(config.get('body_rect',[0,0,w,h]),shape)

def _page_job(path, config, recover):
    with Image.open(path) as im:gray=np.array(im.convert('L'))
    roi=pixel_roi(gray.shape,config);h,w=gray.shape;error=None
    mode=config.get('layout','vertical')
    if mode not in {'vertical','horizontal','mixed','special','review'}:raise ValueError('unsupported page layout')
    if 'columns' in config:cols=config['columns']
    elif mode=='vertical':
        try:
            from adapters.column_ocr_adapter import detect_vertical_columns
            columns=detect_vertical_columns(path,fixed_region_rect=(roi[0]/w,roi[1]/h,roi[2]/w,roi[3]/h),capture_ruby_candidates=True)
            cols=[[c.left,c.top,c.right,c.bottom] for c in columns]
        except Exception as e:cols=[];error=f'{type(e).__name__}: {e}'
    else:cols=[]
    if mode in {'special','review'} and (cols or config.get('cells')):raise ValueError('special layout requires an explicit separate geometry pass')
    if mode=='horizontal' and cols:
        # Explicit horizontal line boxes, no auto classification. Transpose
        # geometry only; source crop hashes always refer to original pixels.
        from adapters.native_page_inventory import foreground
        def swap(b):return [b[1],b[0],b[3],b[2]]
        result=audit_page(np.ascontiguousarray(gray.T),[swap(c) for c in cols],cells=[swap(c) for c in config.get('cells',[])],body_rect=swap(roi),approved_zones=[dict(z,box=swap(z['box'])) for z in config.get('approved_zones',[])],recover=recover)
        for k in ('columns','seed_cells'):result[k]=[swap(b) for b in result[k]]
        result['shape']=[h,w];result['body_rect']=list(roi);result['mask_sha256']=digest(foreground(gray))
        def restore(x):
            if isinstance(x,dict):
                if 'box' in x:
                    x['box']=swap(x['box'])
                    if 'pixel_sha256' in x:
                        l,t,r,b=x['box'];x['pixel_sha256']=digest(gray[t:b,l:r])
                for v in x.values():restore(v)
            elif isinstance(x,list):
                for v in x:restore(v)
        result['proposal_groups']=json.loads(json.dumps(result['proposal_groups']))
        for k in ('new_cells','ledger','approved_zones','column_proposals','proposal_groups'):restore(result[k])
        result['ruby_track_reviews']=[];result['contact_split_reviews']=[]
        result['axis']='horizontal'
    else:
        result=audit_page(gray,cols,cells=config.get('cells',[]),body_rect=roi,approved_zones=config.get('approved_zones',[]),recover=recover and mode in {'vertical','mixed'})
        result['axis']='vertical'

    result.update(layout=mode,geometry_error=error,source_file=path.name)
    # If no stable vertical geometry, everything remains in a page-level review.
    # Never declare a blank or title based only on failure to find a column.
    explicitly_excluded=bool(config.get('approved_zones')) and all(k=='approved_non_body' for k in result['counts'])
    if error or (mode in {'special','review'} and not explicitly_excluded) or (mode=='horizontal' and not cols and not explicitly_excluded) or (not cols and not explicitly_excluded):
        result['needs_review']=True
    return result

def inventory(source,out,manifest=None,*,recover=True,progress=None,resume=True):
    """Scan every source file. Manifest may supply per-page body rectangle,
    original column boxes, previously extracted *unlabelled* cell geometry,
    explicit page layout, and individually approved non-text regions.
    No text, reference EPUB or OCR labels are read.
    """
    paths=source_pages(source);out=Path(out).expanduser().resolve()
    if out==paths[0].parent or paths[0].parent in out.parents:raise ValueError('output must be outside original image directory')
    out.mkdir(parents=True,exist_ok=True);pages_dir=out/'pages';pages_dir.mkdir(exist_ok=True)
    spec=manifest or {};per=spec.get('pages',{});defaults=spec.get('defaults',{})
    if set(per)-{p.name for p in paths}:raise ValueError('manifest includes unknown page files')
    # Strictly allow only geometry, so a reference cannot enter as a label.
    allowed={'body_rect','body_normalized','columns','cells','layout','approved_zones'}
    if set(defaults)-allowed or any(set(v)-allowed for v in per.values()):raise ValueError('manifest contains non-geometry fields')
    if 'columns' in defaults or 'cells' in defaults or 'approved_zones' in defaults:raise ValueError('coordinates and exclusions must be page-specific')
    _atomic(out/'geometry_manifest.json',spec)
    t=time.monotonic();rows=[];states=collections.Counter();pixels=collections.Counter();total_cells=0;new_cells=0;total_proposals=0;total_groups=0;total_recovered=0;total_local=0;total_ruby=0;total_contact=0
    # A previous success report cannot remain after an interrupted new run.
    _atomic(out/'report.json',{'schema':SCHEMA,'status':'running','source_pages':len(paths),'recognition_complete':False,'publication_ready':False})
    for idx,path in enumerate(paths,1):
        local=per.get(path.name,{});config=dict(defaults)
        if 'body_rect' in local:config.pop('body_normalized',None)
        if 'body_normalized' in local:config.pop('body_rect',None)
        config.update(local);sha=None
        entry=pages_dir/f'{idx:06}.json';binding=None
        try:
            sha=_sha(path);binding=_config_hash({'schema':SCHEMA,'source':sha,'config':config,'recover':recover})
            obj=None
            if resume and entry.exists():
                old=json.loads(entry.read_text(encoding='utf-8'))
                if old.get('binding')==binding and old.get('source_file')==path.name and old.get('schema')==SCHEMA and old.get('status')=='ok':
                    # Basic integrity check before reusing a cached audit.
                    if sum(old['pixels'].values())==old['ink'] and sum(old['counts'].values())==old['components'] and old.get('ledger_sha256')==_config_hash(old['ledger']):obj=old
            if obj is None:
                obj=_page_job(path,config,recover);obj.update(status='ok',source_sha256=sha,binding=binding,page=idx,ledger_sha256=_config_hash(obj['ledger']))
                _atomic(entry,obj)
            states.update(obj['counts']);pixels.update(obj['pixels']);total_cells+=len(obj['seed_cells'])+len(obj['new_cells']);new_cells+=len(obj['new_cells']);total_proposals+=len(obj['column_proposals']);total_groups+=len(obj.get('proposal_groups',[]));total_recovered+=obj.get('recovered_slots',0);total_local+=obj.get('local_recovered_slots',0);total_ruby+=len(obj.get('ruby_track_reviews',[]));total_contact+=len(obj.get('contact_split_reviews',[]))
            row={'page':idx,'file':path.name,'sha256':sha,'ledger':str(entry.relative_to(out)),'status':'ok','needs_review':obj['needs_review'],'geometry_error':obj['geometry_error'],'cells':len(obj['seed_cells'])+len(obj['new_cells']),'new_cells':len(obj['new_cells']),'proposals':len(obj['column_proposals']),'counts':obj['counts'],'pixels':obj['pixels'],'ink':obj['ink']}
        except Exception as e:
            row={'page':idx,'file':path.name,'sha256':sha,'status':'failed','needs_review':True,'error':f'{type(e).__name__}: {e}'};_atomic(entry,dict(row,schema=SCHEMA,binding=binding,source_file=path.name))
        rows.append(row)
        if progress:progress(idx,len(paths),path.name)
    # Clear stale records of pages no longer present in source on read by using
    # only report.pages, never glob the pages directory.
    ok=sum(r['status']=='ok' for r in rows);report={'schema':SCHEMA,'status':'complete' if ok==len(paths) else 'incomplete','source_pages':len(paths),'audited_pages':ok,'failed_pages':len(paths)-ok,'pages_needing_review':sum(r['needs_review'] for r in rows),'candidate_cells':total_cells,'new_cells':new_cells,'column_proposals':total_proposals,'proposal_groups':total_groups,'recovered_slots':total_recovered,'local_recovered_slots':total_local,'ruby_track_reviews':total_ruby,'contact_split_reviews':total_contact,'component_counts':dict(states),'ink_pixels':dict(pixels),'detected_foreground_pixels':sum(pixels.values()),'recognition_complete':False,'publication_ready':False,'seconds':time.monotonic()-t,'pages':rows}
    _atomic(out/'report.json',report);return report

def export_queries(source,out):
    """Emit unlabelled native-pixel queries in dynamically sized canvas groups.
    Only cells that own complete detected components are emitted. No trust is
    assigned to the query, and the raw crop hash/offset is retained.
    """
    paths={p.name:p for p in source_pages(source)};out=Path(out).resolve();report=json.loads((out/'report.json').read_text());groups=collections.defaultdict(list)
    if report['status'] not in {'complete','incomplete'}:raise ValueError('finish inventory first')
    for row in report['pages']:
        if row['status']!='ok':continue
        obj=json.loads((out/row['ledger']).read_text());path=paths[row['file']]
        if _sha(path)!=obj['source_sha256'] or _config_hash(obj['ledger'])!=obj['ledger_sha256']:raise ValueError('source or ledger changed')
        owners={r['owner'] for r in obj['ledger'] if r['state']=='cell_candidate'}
        for i,box in enumerate(obj['seed_cells']+[r['box'] for r in obj['new_cells']],1):
            if i not in owners:continue
            l,t,r,b=box;size=max(48,int(np.ceil(max(r-l+4,b-t+8)/24))*24)
            # Unusually large typography must receive its own native group.
            # Preserve physical column identity and reading order independently of labels.
            # Ties remain review-only, not silently assigned to a neighbor.
            def ov(c):return max(0,min(r,c[2])-max(l,c[0]))*max(0,min(b,c[3])-max(t,c[1]))
            ranked=sorted(((ov(c),j) for j,c in enumerate(obj['columns'],1)),reverse=True)
            col=ranked[0][1] if ranked and ranked[0][0]>0 and (len(ranked)==1 or ranked[0][0]>ranked[1][0]) else None
            horizontal=obj.get('axis')=='horizontal'
            if horizontal:
                # Distinct segments on the same printed line may have slightly
                # different vertical bounds; group by vertical overlap, then
                # read from left to right within that line.
                lines=[]
                for j in sorted(range(1,len(obj['columns'])+1),key=lambda j:obj['columns'][j-1][1]):
                    c=obj['columns'][j-1];hit=None
                    for line in lines:
                        ref=obj['columns'][line[0]-1]
                        if min(ref[3],c[3])-max(ref[1],c[1])>=.55*min(ref[3]-ref[1],c[3]-c[1]):hit=line;break
                    if hit is None:lines.append([j])
                    else:hit.append(j)
                ordered=[j for line in lines for j in sorted(line,key=lambda j:obj['columns'][j-1][0])]
            else:ordered=sorted(range(1,len(obj['columns'])+1),key=lambda j:-sum(obj['columns'][j-1][::2]))
            col_order={j:k for k,j in enumerate(ordered)}
            recovered=i>len(obj['seed_cells']) and bool(obj['new_cells'][i-len(obj['seed_cells'])-1].get('method'))
            groups[size].append((row['file'],row['page'],obj['source_sha256'],i,box,col,col_order.get(col),horizontal,recovered))
    base=out/'query_groups';base.mkdir(exist_ok=True);summary={}
    for size,items in sorted(groups.items()):
        target=base/str(size);target.mkdir(exist_ok=True);arr=np.lib.format.open_memmap(target/'pixels.npy',mode='w+',dtype=np.uint8,shape=(len(items),size,size));rows=[];last=None;gray=None
        for j,(file,page,sha,idx,box,col,order,horizontal,recovered) in enumerate(items):
            if file!=last:
                if _sha(paths[file])!=sha:raise ValueError('source changed during export')
                with Image.open(paths[file]) as im:gray=np.array(im.convert('L'))
                last=file
            l,t,r,b=box;tile=gray[t:b,l:r];h,w=tile.shape;y=(size-h)//2;x=(size-w)//2;arr[j]=0;arr[j,y:y+h,x:x+w]=255-tile
            rows.append({'file':file,'page':page,'column_id':f'{file}:c{col}' if col is not None else f'{file}:unassigned','pos':idx,'cell_id':idx,'column_order':order,'reading_order':[page,order,l,t] if order is not None and horizontal else [page,order,t,l] if order is not None else None,'axis':'horizontal' if horizontal else 'vertical','box':box,'source_sha256':sha,'tile_sha256':digest(tile),'canvas_offset':[x,y],'label':'','clean':False,'review_only':True,'geometry_review_required':recovered})
        arr.flush();del arr;_atomic(target/'records.json',rows);summary[str(size)]={'queries':len(rows),'labels':0,'pixels':str((target/'pixels.npy').relative_to(out)),'records':str((target/'records.json').relative_to(out))}
    _atomic(base/'report.json',{'groups':summary,'total_queries':sum(x['queries'] for x in summary.values()),'trust':'unlabelled_review_only'});return summary
