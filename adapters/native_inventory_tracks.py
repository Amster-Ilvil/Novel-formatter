"""Additive native body recovery; review-only ruby and contact hypotheses."""
import numpy as np

def union(s):
    return [int(s[:,0].min()),int(s[:,1].min()),int((s[:,0]+s[:,2]).max()),int((s[:,1]+s[:,3]).max())]

def recover_local_body(gray,mask,lab,stats,cols,grids,cell_map,zone_map,roi):
    if not cols:return []
    occupied=cell_map!=0; taken=np.zeros(len(stats),bool)
    taken[np.unique(lab[(occupied|(zone_map!=0))&mask.astype(bool)])]=True; taken[0]=True
    a=stats.astype(float);x,y,w,h,area=a.T;cx=x+w/2;cy=y+h/2
    typical=float(np.median([c[2]-c[0] for c in cols]));out=[]
    for i,(l,t,r,b) in enumerate(cols,1):
        width=r-l;g=grids[i-1].get('profile');p=float(g['pitch']) if g else width*1.08
        if not .78*typical<=width<=1.35*typical or not .75*width<=p<=1.55*width:continue
        inside=(np.minimum(x+w,r)-np.maximum(x,l))>=.65*w
        region=(~taken)&inside&(y>=max(t,roi[1]))&(y+h<=min(b,roi[3]))&(x>=roi[0])&(x+w<=roi[2])
        anchors=np.flatnonzero(region&(w>=.52*width)&(w<=1.15*width)&(h>=.53*p)&(h<=1.05*p)&(area>=.085*width*p)&(cx>=l+.16*width)&(cx<=r-.16*width))
        for k in sorted(anchors,key=lambda k:cy[k]):
            if taken[k]:continue
            if any(j!=k and not taken[j] and abs(cy[j]-cy[k])<.63*p for j in anchors):continue
            near=region&(~taken)&(cy>=y[k]-.12*p)&(cy<=y[k]+h[k]+.12*p)&(y>=y[k]-.22*p)&(y+h<=y[k]+h[k]+.22*p)&(cx>=l+.07*width)&(cx<=r-.07*width)
            ids=np.unique(np.r_[np.flatnonzero(near),k]);box=union(a[ids]);X,Y,Z,B=box
            if Z-X>1.20*width or B-Y>1.11*p or X<l-.15*width or Z>r+.15*width:continue
            ink=mask[Y:B,X:Z].astype(bool)
            if not ink.any() or ink.mean()>.68 or np.any((occupied[Y:B,X:Z]|(zone_map[Y:B,X:Z]!=0))&ink):continue
            actual=np.unique(lab[Y:B,X:Z]);actual=actual[actual>0]
            if not np.array_equal(actual,ids):continue
            if any(j!=i and min(Z,c[2])>max(X,c[0]) and min(B,c[3])>max(Y,c[1]) for j,c in enumerate(cols,1)):continue
            out.append({'box':box,'column':i,'component_ids':ids.tolist(),'method':'local_body_anchor_recovery','ink':int(ink.sum())})
            occupied[Y:B,X:Z]|=ink;taken[ids]=True
    return out

def contact_seam(tile,pitch):
    """Find a low-cost seam, partitioning rather than deleting ink."""
    h,w=tile.shape
    if h<1.4*pitch or h>2.35*pitch or w<3:return None
    lo=max(1,round(max(.65*pitch,h-1.15*pitch)));hi=min(h-2,round(min(1.25*pitch,h-.65*pitch)))
    if hi<lo:return None
    rows=np.arange(lo,hi+1);crossing=(tile[rows-1]&tile[rows]).astype(float)
    cost=4*crossing+.12*(tile[rows-1]+tile[rows])+.15*abs(rows[:,None]-h/2)/max(1,pitch)
    dp=cost[:,0].copy();back=np.zeros((len(rows),w),np.int32)
    for j in range(1,w):
        choices=np.stack((np.r_[np.inf,dp[:-1]]+.22,dp,np.r_[dp[1:],np.inf]+.22))
        choice=choices.argmin(0);back[:,j]=np.arange(len(rows))+choice-1;dp=choices.min(0)+cost[:,j]
    k=int(dp.argmin());seam=np.empty(w,np.int32)
    for j in range(w-1,-1,-1):seam[j]=rows[k];k=int(back[k,j])
    cut=int((tile[seam-1,np.arange(w)]&tile[seam,np.arange(w)]).sum())
    upper=np.arange(h)[:,None]<seam[None,:];a=int(tile[upper].sum());b=int(tile[~upper].sum())
    if min(a,b)<max(3,.14*(a+b)) or cut>max(2,.10*w):return None
    return {'seam':seam.tolist(),'crossing_pixels':cut,'upper_ink':a,'lower_ink':b,'total_ink':a+b}

def track_and_contact_reviews(mask,lab,stats,cols,grids,ledger,roi):
    if not cols:return [],[]
    a=stats.astype(float);x,y,w,h,area=a.T;cx=x+w/2;cy=y+h/2
    pending=np.zeros(len(a),bool)
    for q in ledger:
        if q['state'] in {'uncovered_body_review','unsegmented_column_review','column_boundary_review','cell_boundary_review'}:pending[q['id']]=True
    typical=float(np.median([c[2]-c[0] for c in cols]));ruby=[];contacts=[];used=set();contact_used=set()
    for i,(l,t,r,b) in enumerate(cols,1):
        width=r-l;g=grids[i-1].get('profile');p=float(g['pitch']) if g else width*1.08
        if not .78*typical<=width<=1.35*typical or not .7*width<=p<=1.65*width:continue
        near=pending&(x>=r-.14*width)&(cx>=r+.02*width)&(x+w<=r+.70*width)&(w<=.60*width)&(h<=.67*p)&(y>=max(t,roi[1]))&(y+h<=min(b,roi[3]))&(area>=2)
        for j,c in enumerate(cols,1):
            if i!=j:near&=~((cx>=c[0])&(cx<=c[2])&(cy>=c[1])&(cy<=c[3]))
        ids=[int(k) for k in np.flatnonzero(near) if k not in used];runs=[]
        for k in sorted(ids,key=lambda k:y[k]):
            if runs and y[k]-max(y[j]+h[j] for j in runs[-1])<=.65*p:runs[-1].append(k)
            else:runs.append([k])
        for ix in runs:
            box=union(a[ix]);X,Y,Z,B=box
            if len(ix)<2 or B-Y<.60*p or Z-X>.73*width or not mask[Y:B,l:r].any():continue
            ruby.append({'box':box,'column':i,'component_ids':ix,'status':'ruby_track_review','base_overlap_box':[l,Y,r,B]});used.update(ix)
        ids=np.flatnonzero(pending&(cx>=l+.1*width)&(cx<=r-.1*width)&(w>=.18*width)&(w<=1.22*width)&(h>=1.4*p)&(h<=2.35*p)&(y>=max(t,roi[1]))&(y+h<=min(b,roi[3])))
        for k in ids:
            k=int(k)
            if k in contact_used:continue
            X,Y,W,H,_=map(int,stats[k]);tile=(lab[Y:Y+H,X:X+W]==k).astype(np.uint8)
            s=contact_seam(tile,p)
            if s is None:continue
            contacts.append(dict(s,box=[X,Y,X+W,Y+H],column=i,component_ids=[k],status='contact_split_review',coordinate_system='native_box_local_y_by_x'));contact_used.add(k)
    return ruby,contacts


def ruby_cell_hypotheses(lab,stats,track):
    """Projection on a separately identified narrow track, not body pitch.

    Each proposed cell contains whole track components only. Unresolved
    components stay in the track ledger. No cell is a trusted label.
    """
    from adapters.native_page_inventory import learn_grid, _short_cells
    ids=np.asarray(track['component_ids'],dtype=np.int32)
    l,t,r,b=track['box'];tile=np.isin(lab[t:b,l:r],ids).astype(np.uint8)
    if not tile.any():return [],ids.tolist()
    width=r-l
    g=learn_grid(tile,(0,0,r-l,b-t))
    boxes=[(0,u,r-l,v) for u,v in zip(g['edges'],g['edges'][1:])] if g else _short_cells(tile,(0,0,r-l,b-t),width*1.12)
    cells=[];used=set()
    for x,y,z,q in boxes:
        actual=np.unique(lab[t+y:t+q,l+x:l+z]);actual=actual[actual>0]
        if not len(actual) or not set(actual).issubset(set(ids)) or set(actual)&used:continue
        s=stats[actual];X,Y,Z,B=union(s)
        if not (l+x<=X and t+y<=Y and Z<=l+z and B<=t+q):continue
        if B-Y>1.45*width:continue
        cells.append({'box':[X,Y,Z,B],'component_ids':actual.tolist(),'status':'ruby_cell_review'});used.update(actual.tolist())
    return cells,sorted(set(ids.tolist())-used)
