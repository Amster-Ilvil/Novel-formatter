"""Compact, advisory review groups for rasterized fonts with subpixel variations.
Exact native fingerprints remain the only automatic matches and permanent entries.
A group review approves its representative ONLY, never silently all variants.
"""
from __future__ import annotations
import base64,collections,hashlib,io
import cv2
import numpy as np
from PIL import Image


def feature(raw):
    # Normalize ONLY the advisory feature, not the source or permanent fingerprint.
    h,w=raw.shape; scale=22/max(h,w); ww,hh=max(1,round(w*scale)),max(1,round(h*scale))
    z=np.zeros((24,24),np.float32); x,y=(24-ww)//2,(24-hh)//2
    z[y:y+hh,x:x+ww]=cv2.resize(255-raw,(ww,hh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)/255.
    z=cv2.GaussianBlur(z,(3,3),.55);v=z.ravel();v/=max(1e-8,float(np.linalg.norm(v)))
    return v


def coarse(v):
    # Coarse buckets for completely unaligned shapes; no semantic label implied.
    z=cv2.resize(v.reshape(24,24),(8,8),interpolation=cv2.INTER_AREA)
    return np.packbits(z>max(float(z.max())*.28,1e-8)).tobytes()


def raw_id(raw):return f'{raw.shape[1]}x{raw.shape[0]}:{hashlib.sha256(raw.tobytes()).hexdigest()}'


class VariantReview:
    def __init__(self):
        self.groups=[];self.by_bucket=collections.defaultdict(list);self.exact={};self.members={};self.positions=0

    def add(self,raw,page,filename,col,box,context_box,loc,votes,uncertain=False):
        h,w=raw.shape;key=raw_id(raw);self.positions+=1
        vc=collections.Counter(v['candidate'] for v in votes)
        consensus=next(iter(vc)) if len(vc)==1 and len({v['engine'] for v in votes})>=2 and not uncertain else ''
        if key in self.exact:
            idx=self.exact[key];g=self.groups[idx];self.members[key]['count']+=1
        else:
            f=feature(raw)
            bucket=('ocr',consensus) if consensus else ('shape',coarse(f))
            idx=None;similarity=-1.
            # Avoid single-link chaining. Compare each new raw shape to the fixed representative.
            for j in self.by_bucket[bucket]:
                old=self.groups[j];ow,oh=old['item']['width'],old['item']['height']
                if abs(w-ow)>max(2,.12*max(w,ow)) or abs(h-oh)>max(2,.12*max(h,oh)):continue
                score=float(f@old['feature'])
                if score>=.955 and score>similarity:idx=j;similarity=score
            if idx is None:
                idx=len(self.groups);self.by_bucket[bucket].append(idx);l,t,r,b=context_box;buf=io.BytesIO();Image.fromarray(page[t:b,l:r]).save(buf,format='PNG')
                item={'id':key,'hash':key.split(':',1)[1],'width':w,'height':h,'gray_base64':base64.b64encode(raw.tobytes()).decode(),'count':0,'group_count':0,'variant_count':0,'examples':[],'variant_examples':[],'context_png_base64':base64.b64encode(buf.getvalue()).decode(),'context_box':context_box,'candidate_counts':{},'independent_agreement_counts':{},'geometry_uncertain_count':0,'group_hint':consensus,'group_policy':'representative_only','minimum_advisory_similarity':1.0}
                self.groups.append({'item':item,'feature':f});similarity=1.
            g=self.groups[idx];self.exact[key]=idx;self.members[key]={'representative':g['item']['id'],'count':1,'file':filename,'column':col,'box':box}
            item=g['item'];item['variant_count']+=1;item['minimum_advisory_similarity']=round(min(item['minimum_advisory_similarity'],similarity),5)
            if key!=item['id']:
                example={'id':key,'file':filename,'box':box,'similarity':round(similarity,5),'width':w,'height':h,'gray_base64':base64.b64encode(raw.tobytes()).decode()}
                if len(item['variant_examples'])<3:item['variant_examples'].append(example)
                else:
                    # Include the least similar example, not just the easiest ones.
                    k=max(range(3),key=lambda j:item['variant_examples'][j]['similarity'])
                    if similarity<item['variant_examples'][k]['similarity']:item['variant_examples'][k]=example
        item=g['item'];item['group_count']+=1
        if key==item['id']:item['count']+=1
        if len(item['examples'])<3:item['examples'].append({**loc,'exact_id':key})
        if uncertain:item['geometry_uncertain_count']+=1
        for c in vc:item['candidate_counts'][c]=item['candidate_counts'].get(c,0)+1
        if consensus:item['independent_agreement_counts'][consensus]=item['independent_agreement_counts'].get(consensus,0)+1

    def items(self):
        return sorted((g['item'] for g in self.groups),key=lambda i:(-i['group_count'],i['id']))

    def summary(self):
        items=self.items()
        return {'exact_unknown_shapes':len(self.exact),'review_groups':len(items),'unknown_positions':self.positions,'groups_with_independent_hint':sum(bool(i['group_hint']) for i in items),'positions_in_hinted_groups':sum(i['group_count'] for i in items if i['group_hint']),'grouped_variants':len(self.exact)-len(items),'representative_only':True}
