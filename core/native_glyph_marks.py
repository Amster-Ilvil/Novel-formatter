"""Independent local kana mark evidence; uncertain cases stay review-only.
No Unicode relabeling based on image shape alone. Same-shape script distinctions
(e.g. hiragana/katakana he) cannot be guaranteed from pixels.
"""
import collections,unicodedata as ud
import numpy as np


def kana_variants(label):
    if len(label or '')!=1:return {}
    n=ud.normalize('NFD',label);base=n[0]
    if not ('ぁ'<=base<='ヺ'):return {}
    candidates={k:ud.normalize('NFC',base+m) for k,m in [('none',''),('double','\u3099'),('ring','\u309a')]}
    out={k:v for k,v in candidates.items() if len(v)==1}
    return out if len(out)>=2 and label in out.values() else {}


def mark_signature(y):
    import cv2
    votes=[]
    for th in (75,100,130,160,190):
        mask=(y>=th).astype(np.uint8);yy,xx=np.where(mask)
        if len(xx)<10:continue
        x0,x1=xx.min(),xx.max();y0,y1=yy.min(),yy.max();w=x1-x0+1;h=y1-y0+1
        contours,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE);ring=False
        if tree is not None:
            for i,c in enumerate(contours):
                if tree[0,i,3]<0:continue
                x,yt,ww,hh=cv2.boundingRect(c);cx=x+ww/2;cy=yt+hh/2
                if cx>=x0+.68*w and cy<=y0+.36*h and 2<=ww<=9 and 2<=hh<=9 and cv2.contourArea(c)>=1.5:ring=True;break
        if ring:votes.append('ring');continue
        _,_,s,c=cv2.connectedComponentsWithStats(mask,connectivity=8);spots=[]
        for (x,yt,ww,hh,a),(cx,cy) in zip(s[1:],c[1:]):
            if 4<=a<=35 and 2<=ww<=9 and 2<=hh<=9 and cx>=x0+.65*w and cy<=y0+.4*h:spots.append((cx,cy))
        if len(spots)>=2 and any(1.5<=abs(a[0]-b[0])<=9 and .5<=abs(a[1]-b[1])<=8 for j,a in enumerate(spots) for b in spots[j+1:]):votes.append('double')
        elif not spots:votes.append('none')
        else:votes.append('unknown')
    c=collections.Counter(votes)
    if not c:return 'unknown',{}
    v,n=c.most_common(1)[0]
    return (v if n>=3 else 'unknown'),dict(c)


def annotate(y,flag):
    """Demote suspect *new* global matches, retain them in an audit queue.
    A missing mark is not proof of an unvoiced glyph; connected marks exist.
    """
    before,after=flag['before'],flag['after'];v=kana_variants(before)
    if {before,after}=={'へ','ヘ'}:
        flag['local_evidence']={'status':'script_ambiguous','reason':'pixel-identical or overlapping script shapes; context required'}
    elif v and after in v.values():
        obs,votes=mark_signature(y);expected=next(k for k,x in v.items() if x==after)
        # Confident contradiction prioritizes explicit mark reinspection, never deletes evidence.
        bad=obs not in ('unknown',expected) and votes.get(obs,0)>=3
        flag['local_evidence']={'status':'local_conflict' if bad else 'local_unresolved','mark':obs,'votes':votes,'candidate_mark':expected}
    else:flag['local_evidence']={'status':'not_applicable'}
    return flag


def partition_native(native):
    keep=[];deferred=[]
    for x in native:
        (deferred if x.get('local_evidence',{}).get('status') in ('local_conflict','script_ambiguous') else keep).append(x)
    return keep,deferred


def script_context_hint(text,position):
    """Advisory only: inspect adjacent Japanese script for visually identical he.
    A particle after a katakana noun or a katakana word ending before hiragana
    can be ambiguous; retain current text and never auto-apply this hint.
    """
    if not 0<=position<len(text) or text[position] not in ('へ','ヘ'):return None
    right=text[position+1:position+3];left=text[max(0,position-2):position]
    is_hira=lambda c:'ぁ'<=c<='ゖ'
    is_kata=lambda c:'ァ'<=c<='ヺ' or c=='ー'
    if len(right)==2 and all(is_kata(c) for c in right):return {'label':'ヘ','reason':'following katakana run','advisory':True}
    if right and is_hira(right[0]):return {'label':'へ','reason':'following hiragana context','advisory':True}
    if left and is_hira(left[-1]) and not (right and is_kata(right[0])):return {'label':'へ','reason':'preceding hiragana context','advisory':True}
    return None
