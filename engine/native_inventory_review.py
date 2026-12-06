"""Source-bound geometry review packets. No reference or text substitution."""
from __future__ import annotations
import collections,json,zipfile,io
from pathlib import Path
from PIL import Image, ImageDraw
from engine.native_book_inventory import source_pages,_sha,_atomic,_config_hash


def _load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def _union(boxes):return [min(x[0] for x in boxes),min(x[1] for x in boxes),max(x[2] for x in boxes),max(x[3] for x in boxes)]

def make_review_packet(source,out,destination,*,first=1,last=None):
    """Group unresolved components by existing column or page quadrant.
    Images are source pixels with an additional preview overlay (not used for recognition).
    Every unresolved component ID appears in one group, including low-area marks.
    """
    root=Path(out).resolve();report=_load(root/'report.json');paths={p.name:p for p in source_pages(source)}
    if report['status'] not in {'complete','incomplete'}:raise ValueError('inventory not finished')
    dst=Path(destination);dst.parent.mkdir(parents=True,exist_ok=True);groups=[];pages=[]
    tmp=dst.with_name(dst.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for row in report['pages']:
            if not first<=row['page']<=(last or len(report['pages'])):continue
            if row['status']!='ok':pages.append({'file':row['file'],'page':row['page'],'status':'failed','error':row['error']});continue
            obj=_load(root/row['ledger']);path=paths[row['file']]
            if _sha(path)!=obj['source_sha256'] or _config_hash(obj['ledger'])!=obj['ledger_sha256']:raise ValueError('source or ledger changed; repeat audit')
            by=collections.defaultdict(list);h,w=obj['shape'];cols=obj['columns']
            for r in obj['ledger']:
                if r['state'] in {'cell_candidate','approved_non_body'}:continue
                x,y,a,b=r['box'];cx=(x+a)/2;cy=(y+b)/2
                if r['state']=='unsegmented_column_review' and r['owner']:key=('column',int(r['owner']))
                elif obj['layout'] in {'special','review','horizontal'}:key=('special_page',0)
                elif r['state']=='outside_body_review':key=('outside',0 if y<obj['body_rect'][1] else 1 if b>obj['body_rect'][3] else 2 if x<obj['body_rect'][0] else 3)
                else:key=('residual_tile',int(cx/max(1,w/8)),int(cy/max(1,h/4)))
                by[key].append(r)
            recovered=[dict(r,cell_id=len(obj['seed_cells'])+i,geometry_review_required=True) for i,r in enumerate(obj['new_cells'],1) if r.get('method')]
            if not by and not obj['needs_review'] and not recovered:continue
            with Image.open(path) as im:raw=im.convert('RGB')
            from engine.native_inventory_track_evidence import write_track_evidence
            track_evidence=write_track_evidence(z,raw,obj,f"tracks/{row['page']:06}") if obj.get('ruby_track_reviews') or obj.get('contact_split_reviews') else {'ruby':[],'contacts':[]}
            overlay=raw.copy();d=ImageDraw.Draw(overlay)
            for q in obj.get('ruby_track_reviews',[]):d.rectangle(q['box'],outline=(120,40,190),width=2)
            for q in obj.get('contact_split_reviews',[]):
                x,y,r,b=q['box'];d.line([(x+j,y+v) for j,v in enumerate(q['seam'])],fill=(0,150,75),width=2)
            for c in recovered:d.rectangle(c['box'],outline=(30,155,210),width=2)
            for q in obj['column_proposals']:d.rectangle(q['box'],outline=(255,150,0),width=2)
            for key,rs in by.items():
                box=_union([r['box'] for r in rs]);gid=f"p{row['page']:06}-{len(groups)+1:07}";ids=[r['id'] for r in rs]
                hint='unclassified'
                if obj['layout'] in {'horizontal','special','review'}:hint='special_layout_review'
                elif key[0]=='outside':hint='margin_review'
                elif cols and obj.get('axis')!='horizontal':
                    import statistics
                    median_width=statistics.median(c[2]-c[0] for c in cols)
                    near=[c for c in cols if 0<=box[0]-c[2]<=median_width*.85 and min(box[3],c[3])>max(box[1],c[1])]
                    if near and box[2]-box[0]<=median_width*.60:hint='possible_ruby_track'
                groups.append({'role_hint':hint,'id':gid,'file':path.name,'source_sha256':obj['source_sha256'],'ledger_sha256':obj['ledger_sha256'],'box':box,'component_ids':ids,'kind':key[0],'states':dict(collections.Counter(r['state'] for r in rs))})
                d.rectangle(box,outline=(220,0,30),width=2)
            # full source preserved in project. Preview has no resampling for
            # evidence; a viewer may zoom. Original coordinates remain exact.
            data=io.BytesIO();overlay.save(data,format='PNG');z.writestr(f"previews/{row['page']:06}.png",data.getvalue())
            pages.append({'file':path.name,'page':row['page'],'source_sha256':obj['source_sha256'],'ledger_sha256':obj['ledger_sha256'],'layout':obj['layout'],'body_rect':obj['body_rect'],'columns':cols,'proposals':obj['column_proposals'],'proposal_groups':obj.get('proposal_groups',[]),'recovered_cells':recovered,'ruby_track_reviews':obj.get('ruby_track_reviews',[]),'contact_split_reviews':obj.get('contact_split_reviews',[]),'track_evidence':track_evidence,'groups':len(by),'geometry_error':obj['geometry_error']})
            assert sum(len(v) for v in by.values())==sum(r['state'] not in {'cell_candidate','approved_non_body'} for r in obj['ledger'])
        z.writestr('review.json',json.dumps({'schema':'native-geometry-review-v1','pages':pages,'groups':groups},ensure_ascii=False,separators=(',',':')))
        z.writestr('decisions_template.json',json.dumps({'schema':'native-geometry-decisions-v1','pages':[]},ensure_ascii=False))
        z.writestr('README.txt','Red: unresolved source areas. Purple: possible ruby tracks (not excluded). Green: proposed contact seam (not applied). Orange: possible additional columns. Blue: recovered slots; verify geometry (including ruby and combined cells) before label approval. A proposal is not a confirmed text column. Decisions may revise per-page columns, cells, layout and explicitly approved non-body boxes; use source/ledger hashes in review.json. Re-run the inventory after importing. No source or OCR is modified. No claim of recognition accuracy.')
    tmp.replace(dst);return {'pages':len(pages),'review_groups':len(groups),'components':sum(len(x['component_ids']) for x in groups)}

def apply_geometry_decisions(source,out,manifest,decisions):
    """Return new manifest; never silently mark a component solved. The caller
    reruns inventory, so amended boundaries are audited again against raw ink.
    """
    if decisions.get('schema')!='native-geometry-decisions-v1':raise ValueError('wrong decision schema')
    root=Path(out).resolve();report=_load(root/'report.json');paths={p.name:p for p in source_pages(source)};rows={r['file']:r for r in report['pages']};m=json.loads(json.dumps(manifest or {}));per=m.setdefault('pages',{});seen=set()
    allowed={'body_rect','body_normalized','columns','cells','layout','approved_zones'}
    for d in decisions.get('pages',[]):
        name=d['file'];row=rows.get(name)
        if name in seen or row is None or row['status']!='ok':raise ValueError('duplicate, unknown, or failed page decision')
        seen.add(name);obj=_load(root/row['ledger'])
        if d.get('approved') is not True or d.get('source_sha256')!=obj['source_sha256'] or d.get('ledger_sha256')!=obj['ledger_sha256'] or _sha(paths[name])!=obj['source_sha256'] or _config_hash(obj['ledger'])!=obj['ledger_sha256']:raise ValueError('stale or unapproved geometry decision')
        changes=d['geometry'];
        if not changes or set(changes)-allowed:raise ValueError('non-geometry decision')
        cfg=dict(per.get(name,{}));cfg.update(changes)
        if 'body_rect' in changes:cfg.pop('body_normalized',None)
        if 'body_normalized' in changes:cfg.pop('body_rect',None)
        # Expand defaults when switching ROI units on a single page.
        per[name]=cfg
    return m
