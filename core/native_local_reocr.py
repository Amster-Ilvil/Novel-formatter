"""Offline local OCR evidence. No reference text, no writeback."""
from dataclasses import dataclass
import io, re, subprocess, unicodedata
import numpy as np
from PIL import Image
from .native_sequence_coverage_review import review
from rapidfuzz.distance import Levenshtein as L

def normalize(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC',s))

def crop_column(gray, geometry):
    x,y,r,b=(geometry[k] for k in ('left','top','right','bottom'))
    if gray.ndim!=2 or not (0<=x<r<=gray.shape[1] and 0<=y<b<=gray.shape[0]):
        raise ValueError('invalid original column geometry')
    return np.ascontiguousarray(gray[y:b,x:r])

def recognize(tile, *, scale=1, executable='tesseract', timeout=12, horizontal=False):
    # Crop blank vertical margins only; the full original crop remains evidence.
    ys=np.flatnonzero((tile<192).any(axis=1))
    if not len(ys): return ''
    im=Image.fromarray(tile[max(0,int(ys[0])-8):min(tile.shape[0],int(ys[-1])+9)]).convert('L')
    if scale!=1: im=im.resize((im.width*scale,im.height*scale),Image.Resampling.LANCZOS)
    # White margins only; never change the source geometry or discard ink.
    canvas=Image.new('L',(im.width+24,im.height+24),255);canvas.paste(im,(12,12))
    data=io.BytesIO();canvas.save(data,format='PNG')
    p=subprocess.run([executable,'stdin','stdout','-l','jpn' if horizontal else 'jpn_vert','--psm','7' if horizontal else '5'],input=data.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,check=True)
    return normalize(p.stdout.decode('utf-8'))

def punctuation_slot_hint(base, predicted):
    # NFKC expands U+2026 to three ASCII dots; an ellipsis may occupy one em.
    # This is a diagnostic only, never a deletion or a confirmed slot count.
    folded=re.sub(r'\.{3}', '…', base)
    return folded!=base and len(folded)==len(predicted)

def anchored_substitutions(base, readings):
    if len(readings)!=2 or not all(readings): return []
    def edits(text):
        result=set()
        for o in L.opcodes(base,text):
            a,b,c,d=o.src_start,o.src_end,o.dest_start,o.dest_end
            if o.tag!='replace' or b-a!=1 or d-c!=1: continue
            if not (base[a].isalnum() and text[c].isalnum()): continue
            if min(a,c)<3 or b+3>len(base) or d+3>len(text):continue
            if base[a-3:a]!=text[c-3:c] or base[b:b+3]!=text[d:d+3]:continue
            result.add((a,base[a],text[c]))
        return result
    return [{'index':i,'before':a,'after':b,'review_only':True} for i,a,b in sorted(edits(readings[0])&edits(readings[1]))]

def assess(base, options, predicted, readings):
    """Two renders of one engine are stability checks, not independent votes."""
    known={normalize(s) for s in options}|{base}
    fresh=list(dict.fromkeys(s for s in readings if s and s not in known))
    stable=bool(len(readings)==2 and readings[0] and readings[0]==readings[1])
    matched=[s for s in fresh if len(s)==len(predicted)]
    proposal=review(base,[readings[0]],predicted) if stable and readings[0] in matched else None
    return {'readings':list(readings),'fresh':fresh,'length_matched':matched,'stable':stable,'proposal':proposal,'punctuation_slot_hint':punctuation_slot_hint(base,predicted),'local_substitutions':anchored_substitutions(base,readings),'review_only':True,'auto_propagate':False}
