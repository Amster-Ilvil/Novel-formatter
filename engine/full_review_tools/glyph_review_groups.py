"""Evidence-only deduplication; no OCR decisions or source edits."""
import hashlib,json,collections

def stable(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def japanese(c):
    return isinstance(c,str) and len(c)==1 and ('\u3400'<=c<='\u9fff' or '\u3041'<=c<='\u3096' or '\u30a1'<=c<='\u30fa')

def group_tasks(tasks):
    """Group only complete, verified native pixel evidence and identical candidate sets.
    Same-shape different alternatives stay separate. Never propagate text decisions.
    Every occurrence retains stable page/row, source and its alternatives.
    """
    seen=set();buckets=collections.defaultdict(list)
    for t in tasks:
        if t['id'] in seen:raise ValueError('duplicate task')
        seen.add(t['id'])
        labels=tuple(sorted(set(t['alternatives'])))
        eligible=(t.get('verified_geometry') is True and t.get('gray_sha256') and len(labels)>=2 and all(map(japanese,labels)))
        key=('shape',t['gray_sha256'],labels) if eligible else ('individual',t['id'])
        buckets[key].append(t)
    result=[]
    for key,tt in sorted(buckets.items(),key=lambda kv:min(t['id'] for t in kv[1])):
        tt=sorted(tt,key=lambda x:(x['page'],x['row_id'],x['id']))
        # Require more than one page for cross-page group, conservative proof of reuse.
        partitions=[tt] if key[0]=='shape' and len({t['page'] for t in tt})>1 else [[t] for t in tt]
        for pp in partitions:
            ids=[t['id'] for t in pp];gid='g_'+stable([key,ids])[:20]
            result.append(dict(group_id=gid,members=ids,representative=ids[0],alternatives=sorted(set(pp[0]['alternatives'])),gray_sha256=pp[0].get('gray_sha256'),status='pending_visual_review',automatic_writeback=False))
    assert {k for g in result for k in g['members']}==seen and sum(len(g['members']) for g in result)==len(seen)
    return result

def forced_correspondence(a,b):
    """Return only source characters with the same destination on EVERY optimal edit path.
    A unique substitution is allowed; ambiguous or deleted source positions are absent.
    """
    n,m=len(a),len(b);f=[[0]*(m+1) for _ in range(n+1)];g=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):f[i][0]=i;g[i][m]=n-i
    for j in range(m+1):f[0][j]=j;g[n][j]=m-j
    for i in range(1,n+1):
        for j in range(1,m+1):f[i][j]=min(f[i-1][j]+1,f[i][j-1]+1,f[i-1][j-1]+(a[i-1]!=b[j-1]))
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):g[i][j]=min(g[i+1][j]+1,g[i][j+1]+1,g[i+1][j+1]+(a[i]!=b[j]))
    opt=f[n][m];out={}
    for i in range(n):
        poss=[]
        for j in range(m+1):
            if f[i][j]+1+g[i+1][j]==opt:poss.append(None)
            if j<m and f[i][j]+(a[i]!=b[j])+g[i+1][j+1]==opt:poss.append(j)
        if len(poss)==1 and poss[0] is not None:out[i]=poss[0]
    return out

# Production adapter: optional on-demand from existing findtext evidence. No ScreenAI
# dependency, no prior full-volume glyph bank, no new inference, no source edits.
def _norm(s):
    import re,unicodedata
    return re.sub(r'\s+','',unicodedata.normalize('NFC',s))


def native_tasks(page, path, pending):
    import io
    import numpy as np
    from PIL import Image
    from engine.findtext_crop_advice import _box, _center_in, _overlap
    geo=page.get('findtext_geometry') or {};advice=page.get('findtext_crop_advice') or {}
    if geo.get('status')!='recognized' or advice.get('status')!='recognized':return [],{}
    if geo.get('source_sha256')!=page['source_sha256'] or advice.get('source_sha256')!=page['source_sha256']:raise ValueError('glyph evidence image identity mismatch')
    glyphs=geo['glyphs'];boxes={i:_box(g,page['size']) for i,g in enumerate(glyphs)}
    if any(b is None for b in boxes.values()) or advice.get('invalid_glyphs') or advice.get('unowned_glyphs'):return [],{}
    rows={f'r{i+1}':r for i,r in enumerate(page['rows'])};tasks=[];imgs={};a=None
    for ln in advice['lines']:
        alias=ln.get('row')
        if alias not in pending or alias not in rows or ln.get('orientation')!='vertical':continue
        r=rows[alias];obs=r['observations'];texts={o['engine']:_norm(o['raw_text']) for o in obs}
        if len(texts)!=len(obs) or len(texts)<2 or len(set(texts.values()))<2 or any(o.get('seeded_reuse') or o.get('consumed') for o in obs):continue
        # Only exact native line match, never attach an unmatched line to a row.
        ft=[o for o in obs if o['engine']=='findtext_centernet' and o['index']==ln['native_index']]
        if len(ft)!=1:continue
        ids=ln['body_glyphs']
        if not ids or len(ids)>256 or len(set(ids))!=len(ids) or any(not 0<=i<len(glyphs) for i in ids):continue
        if any(glyphs[i].get('emphasis') or (glyphs[i].get('ruby') and not glyphs[i].get('rubybase')) for i in ids):continue
        ss=[_norm(glyphs[i]['text']) for i in ids]
        if any(len(s)!=1 for s in ss):continue
        s=''.join(ss)
        if s!=texts['findtext_centernet'] or any(len(v)>256 for v in texts.values()):continue
        centers=[(boxes[i][1]+boxes[i][3])/2 for i in ids]
        if any(y>=z for y,z in zip(centers,centers[1:])):continue
        maps={e:forced_correspondence(s,v) for e,v in texts.items()}
        for j,i in enumerate(ids):
            if not japanese(s[j]) or any(j not in m for m in maps.values()):continue
            vals={e:texts[e][m[j]] for e,m in maps.items()};alts=sorted(set(vals.values()))
            if len(alts)<2 or not all(map(japanese,alts)):continue
            if a is None:
                # The page is already checked by compact export; independently check here as well.
                if hashlib.sha256(path.read_bytes()).hexdigest()!=page['source_sha256']:raise ValueError('glyph source image changed')
                with Image.open(path) as im:a=np.asarray(im.convert('L'))
                if [a.shape[1],a.shape[0]]!=page['size']:raise ValueError('glyph image size mismatch')
            l,t,x,b=boxes[i];h,w=a.shape;L,T,X,B=max(0,l-8),max(0,t-8),min(w,x+8),min(h,b+8)
            # Search a quiet border within 8 native pixels. No resizing, erasing or approximate matching.
            m=a[T:B,L:X]<220
            up=[y for y in range(T,t+1) if not m[y-T].any()];down=[y for y in range(b-1,B) if not m[y-T].any()]
            if not up or not down:continue
            y0,y1=max(up),min(down)+1;m=a[y0:y1,L:X]<220
            left=[v for v in range(L,l+1) if not m[:,v-L].any()];right=[v for v in range(x-1,X) if not m[:,v-L].any()]
            if not left or not right:continue
            x0,x1=max(left),min(right)+1;box=[x0,y0,x1,y1];p=a[y0:y1,x0:x1];mask=p<220
            if not mask.any() or mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():continue
            yy,xx=np.where(mask);tight=[x0+int(xx.min()),y0+int(yy.min()),x0+int(xx.max())+1,y0+int(yy.max())+1]
            if any(k!=i and (_center_in(ob,box) or _overlap(ob,tight)>0) for k,ob in boxes.items()):continue
            p=a[tight[1]:tight[3],tight[0]:tight[2]];digest=hashlib.sha256(str(p.shape).encode()+p.tobytes()).hexdigest()
            ident='native_'+stable([page['page'],page['source_sha256'],r['row_id'],i])[:24]
            task={'id':ident,'page':page['page'],'row':alias,'row_id':r['row_id'],'before_sha256':r['before_sha256'],'source_sha256':page['source_sha256'],'native_glyph_index':i,'box':box,'gray_sha256':digest,'verified_geometry':True,'alternatives':alts,'model_chars':vals,'normalized_offsets':{e:mp[j] for e,mp in maps.items()}}
            buf=io.BytesIO();Image.fromarray(p).save(buf,format='PNG');imgs[ident]=buf.getvalue();tasks.append(task)
    return tasks,imgs


def native_sidecar(root, originals, packets):
    """Only emit repeated groups; no new singleton review obligations. All rows stay in the normal protocol."""
    tasks=[];images={}
    for p,packet in zip(originals,packets,strict=True):
        assert p['page']==packet['page']
        pending={r['id'] for r in packet['rows'] if not r.get('prior') or r['prior'].get('action')=='uncertain'}
        tt,ii=native_tasks(p,root/p['image'],pending);tasks+=tt;images.update(ii)
    byid={t['id']:t for t in tasks};groups=[g for g in group_tasks(tasks) if len(g['members'])>1];files={};payload=[]
    for g in groups:
        path='glyph_review/'+g['group_id']+'.png';files[path]=images[g['representative']]
        payload.append({**g,'image':path,'members':[byid[k] for k in g['members']], 'context_review_required':True})
    if payload:files['glyph_review/groups.jsonl']=''.join(json.dumps(g,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n' for g in payload).encode()
    meta={'schema':'nf_glyph_evidence_only_v1','groups':len(groups),'positions':sum(len(g['members']) for g in groups),'unique_crop_candidates':len(tasks),'saved_repeated_crop_views':sum(len(g['members'])-1 for g in groups),'automatic_writeback':False,'files':{p:hashlib.sha256(v).hexdigest() for p,v in files.items()}}
    return meta,files
