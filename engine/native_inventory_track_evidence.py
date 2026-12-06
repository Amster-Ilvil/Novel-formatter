"""Review evidence from original raw pixels, with lossless component partitions."""
from __future__ import annotations
import io,json
import cv2
import numpy as np
from PIL import Image
from adapters.native_page_inventory import foreground,digest
from adapters.native_inventory_tracks import ruby_cell_hypotheses

def write_track_evidence(z,raw,obj,prefix):
    """Generate independent ruby crops and seam proposals. Only for review.
    Recompute the original mask and source component IDs before exporting.
    A seam never modifies a page; the two binary partitions preserve every
    foreground pixel of the selected component exactly once.
    """
    gray=np.asarray(raw.convert('L'));mask=foreground(gray)
    if digest(mask)!=obj['mask_sha256']:raise ValueError('source mask differs from audit')
    _,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
    def save(name,a):
        data=io.BytesIO();Image.fromarray(a).save(data,format='PNG');z.writestr(name,data.getvalue())
    result={'ruby':[],'contacts':[]}
    for i,q in enumerate(obj.get('ruby_track_reviews',[]),1):
        l,t,r,b=q['box'];base=f'{prefix}/ruby_{i:04}';tile=gray[t:b,l:r];save(base+'_source.png',tile)
        cells,remaining=ruby_cell_hypotheses(lab,stats,q)
        for j,c in enumerate(cells,1):
            x,y,w,h=c['box'];a=gray[y:h,x:w];name=base+f'_cell_{j:03}.png';save(name,a);c.update(tile_sha256=digest(a),image=name)
        result['ruby'].append(dict(q,source_image=base+'_source.png',source_tile_sha256=digest(tile),proposed_cells=cells,remaining_components=remaining))
    for i,q in enumerate(obj.get('contact_split_reviews',[]),1):
        l,t,r,b=q['box'];tile=gray[t:b,l:r];base=f'{prefix}/contact_{i:04}';k=q['component_ids'][0];fg=lab[t:b,l:r]==k;seam=np.asarray(q['seam'],dtype=int)
        if len(seam)!=r-l or np.any((seam<=0)|(seam>=b-t)):raise ValueError('invalid contact seam')
        upper=np.arange(b-t)[:,None]<seam[None,:];top=fg&upper;bottom=fg&~upper
        if np.any(top&bottom) or not np.array_equal(top|bottom,fg) or int(fg.sum())!=q['total_ink'] or int(top.sum())!=q['upper_ink'] or int(bottom.sum())!=q['lower_ink']:raise ValueError('contact pixel conservation failed')
        save(base+'_source.png',tile);save(base+'_top_mask.png',np.where(top,0,255).astype(np.uint8));save(base+'_bottom_mask.png',np.where(bottom,0,255).astype(np.uint8))
        result['contacts'].append(dict(q,source_image=base+'_source.png',source_tile_sha256=digest(tile),upper_mask=base+'_top_mask.png',lower_mask=base+'_bottom_mask.png',pixel_conservation=True))
    return result
