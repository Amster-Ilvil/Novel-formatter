"""Advisory local glyph validation. Never approves or propagates a label.
Rendered font candidates are approximations, not native fingerprints.
"""
import base64,collections
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageFont,ImageDraw

THRESHOLDS=(64,96,128,160,192,224)

def holes(a):
    return [int(cv2.connectedComponents(np.pad((a>=t).astype(np.uint8),1,constant_values=1),connectivity=4)[0]-2) for t in THRESHOLDS]

def features(a):
    q=255-a.astype(np.uint8);yy,xx=np.where(q>16)
    if not len(xx):return np.zeros(1600,np.float32)
    q=q[yy.min():yy.max()+1,xx.min():xx.max()+1];h,w=q.shape;s=36/max(h,w);w1,h1=max(1,round(w*s)),max(1,round(h*s));z=np.zeros((40,40),np.float32);x,y=(40-w1)//2,(40-h1)//2
    z[y:y+h1,x:x+w1]=cv2.resize(q,(w1,h1),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)/255.;z=z.ravel();return z/max(float(np.linalg.norm(z)),1e-8)

def native_array(r):return np.frombuffer(base64.b64decode(r['gray_base64']),np.uint8).reshape(r['height'],r['width'])

def describe(a):
    ink=(a<255);return {'width':a.shape[1],'height':a.shape[0],'ink_pixels':int(ink.sum()),'row_projection':ink.sum(1).tolist(),'column_projection':ink.sum(0).tolist(),'holes':holes(a)}

def review_labels(task,decisions,bank,font_paths=()):
    """Compute source dimensions/projection, nearest native labels, optional full-font top 5.
    Unknown font glyphs are excluded by cmap, including TTC face 0. No downloads.
    """
    from fontTools.ttLib import TTFont
    if task['task_id']!=decisions['task_id']:raise ValueError('task mismatch')
    items={r['id']:r for r in task['items']}; rows=[];query=[]
    for d in decisions['decisions']:
        if d.get('approved') is not True:continue
        a=native_array(items[d['id']]);query.append(features(a));rows.append({'id':d['id'],'label':d['reference'],'source':describe(a),'font_candidates':[],'font_topology':[],'warnings':[]})
    if not rows:return {'reviewed':0,'rows':[],'advisory_only':True}
    Q=np.stack(query); entries=bank['entries']; labels=[r['reference'] for r in entries]
    if entries:
        F=np.stack([features(native_array(r)) for r in entries]);S=Q@F.T
        for row,score in zip(rows,S):
            idx=np.argsort(score)[-8:][::-1];row['native_candidates']=[{'label':labels[i],'width':entries[i]['width'],'height':entries[i]['height'],'score':round(float(score[i]),5)} for i in idx];same=[r for r in entries if r['reference']==row['label']]
            row['existing_label_shapes']=len(same)
            if same and not any(r['width']==row['source']['width'] and r['height']==row['source']['height'] for r in same):row['warnings'].append('已有同标签原生印章尺寸不同；需确认字体变体')
    best=[{} for _ in rows]
    for path in font_paths:
        font=ImageFont.truetype(str(path),45,index=0);tt=TTFont(str(path),fontNumber=0,lazy=True)
        try:chars=sorted(chr(i) for i in tt.getBestCmap() if (0x20<=i<=0x7e or 0x3000<=i<=0x30ff or 0x3400<=i<=0x9fff or 0xff01<=i<=0xff60 or 0x20000<=i<=0x2fa1f))
        finally:tt.close()
        def render(ch):
            im=Image.new('L',(100,100),255);ImageDraw.Draw(im).text((12,6),ch,font=font,fill=0);return np.asarray(im)
        # Blocked multiplication keeps local memory bounded.
        for st in range(0,len(chars),1024):
            cc=chars[st:st+1024];F=np.stack([features(render(c)) for c in cc]);ss=Q@F.T
            for bi,score in enumerate(ss):
                for i in np.argsort(score)[-5:]:best[bi][cc[i]]=max(best[bi].get(cc[i],-1.),float(score[i]))
                ch=rows[bi]['label']
                if ch in cc:best[bi][ch]=max(best[bi].get(ch,-1.),float(score[cc.index(ch)]))
        for row in rows:
            ch=row['label']
            if len(ch)==1 and ch in chars:row['font_topology'].append({'font':Path(path).name,'holes':holes(render(ch))})
    for row,score in zip(rows,best):
        row['font_candidates']=[{'label':k,'score':round(v,5)} for k,v in sorted(score.items(),key=lambda p:-p[1])[:5]]
        if len(row['label'])==1 and score and row['label']!=max(score,key=score.get):row['warnings'].append('与本地字体首选不一致；需独立原图复核')
        h=row['source']['holes'];f=row['font_topology']
        if len(set(h))==1 and f and all(len(set(t['holes'][:5]))==1 and t['holes'][0]!=h[0] for t in f):row['warnings'].append('多阈值封闭白区拓扑不一致；禁止未经核对的传播')
    return {'reviewed':len(rows),'flagged':sum(bool(r['warnings']) for r in rows),'fonts':[Path(p).name for p in font_paths],'advisory_only':True,'rows':rows}
