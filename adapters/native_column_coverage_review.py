"""Independent advisory coverage detection. Existing column coordinates are immutable.
Relative page scale, original pixels, no OCR or reference text. Caller supplies body ROI;
illustration/heading decisions remain explicit review items.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

def detect_uncovered_columns(page,boxes,body_rect):
    if page.ndim!=2 or page.dtype!=np.uint8:raise ValueError('expected grayscale source')
    if len(boxes)<2:return []
    H,W=page.shape; l,t,r,b=body_rect
    if not (0<=l<r<=W and 0<=t<b<=H):raise ValueError('invalid body ROI')
    a=np.asarray(boxes,dtype=float);widths=a[:,2]-a[:,0];centers=(a[:,2]+a[:,0])/2
    if not np.all(widths>0):raise ValueError('invalid columns')
    w=float(np.median(widths));dif=np.abs(np.diff(np.sort(centers)));valid=dif[(dif>w*1.25)&(dif<w*2.5)];pitch=float(np.median(valid)) if len(valid)>=3 else w*1.7
    crop=page[t:b,l:r];ink=(crop<150).astype('uint8');_,labels,s,_=cv2.connectedComponentsWithStats(ink,8);x,y,ww,hh,area=s.T
    good=(area>=max(5,w*w*.008))&(ww>=w*.23)&(hh>=w*.17)&(ww<=w*1.5)&(hh<=w*2.5);good[0]=False
    sm=gaussian_filter1d(good[labels].sum(0).astype(float),max(1,w*.12));peaks,_=find_peaks(sm,distance=max(3,int(pitch*.65)),prominence=max(5,w*.24),height=max(9,w*.36));out=[]
    for z in peaks:
        cx=z+l;dist=min(abs(cx-centers))
        if dist<pitch*.42:continue
        half=max(5,int(w*.47));left=max(l,cx-half);right=min(r,cx+half+1);ids=np.flatnonzero(good&(x+ww/2>=left-l)&(x+ww/2<right-l))
        if len(ids)<3:continue
        ymin=t+int(y[ids].min());ymax=t+int((y+hh)[ids].max())
        if ymax-ymin<w*1.4:continue
        out.append(dict(box=[int(left),ymin,int(right),ymax],peak=int(cx),width=w,pitch=pitch,components=len(ids),distance=float(dist),strength=float(sm[z]),status='review_only'))
    return out
