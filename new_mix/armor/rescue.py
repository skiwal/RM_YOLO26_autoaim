"""Single-frame side-panel verification. No prior frames, file names or true classes.
The secondary network must read the digit on its own before testing same-object consistency.
"""
from pathlib import Path
import cv2 as cv
import numpy as np
import onnxruntime as ort

HERE=Path(__file__).resolve().parent/'models'
BASE_DST=np.float32([[3.25,3.25],[3.25,27.75],[27.75,27.75],[27.75,3.25]])
DESTS=[(BASE_DST-15.5)*np.float32([z,1])+15.5 for z in (.89,1.,1.11)]
MORPH=np.ones((3,3),np.uint8)
def axes(box):
    rect=cv.minAreaRect(box)
    a,b,c,d=cv.boxPoints(rect)[np.argsort(cv.boxPoints(rect)[:,1])]
    edge=(c+d-a-b)*.5
    h=np.linalg.norm(edge)
    if h<6:return None
    v=edge/h
    if abs(v[0])>.56:return None
    return np.float32([[v[1],-v[0]],v])

def estimate(points,signal,dominant,anchor_h):
    # Use a vertical basis to avoid merging the projected width with the tilt.
    basis=axes(points)
    if basis is None:return
    x,y,w,h=cv.boundingRect(points)
    center=np.float32([x+w*.5,y+h*.5])
    sig=signal[y:y+h,x:x+w]
    bright=dominant[y:y+h,x:x+w]
    peak=int(cv.minMaxLoc(sig)[1])
    if peak<29 or int(cv.minMaxLoc(bright)[1])<54:return
    # Limit the fit to the high chroma core. Extremes include the halo and bezel.
    support=(sig>=max(17,.40*peak)) & (bright>=max(37,.45*float(bright.max())))
    iy,ix=np.where(support)
    if len(ix)<.045*h*h:return
    p=np.stack((ix+x,iy+y),1).astype(np.float32)-center
    hull=cv.convexHull(p)
    fit=axes(hull)
    if fit is not None and abs(fit[1,0]-basis[1,0])<.20:
        basis=fit
    uv=p@basis.T
    u,v=uv.T
    t,b=v.min(),v.max()
    height=b-t
    if not .61*anchor_h<height<1.25*anchor_h:return
    ends=[]
    for select in (v<t+.24*height,v>b-.24*height):
        col=u[select]
        if len(col)<4:return
        ends.append([col.min(),col.max()])
    # Both end strips must support the inferred left and right extent.
    left,right=np.mean(ends,axis=0)
    width=right-left
    ratio=width/height
    if width<4 or not .18<ratio<.83:return
    if min(d-a for a,d in ends)<.60*width:return
    stripe=(v>t+.18*height)&(v<b-.18*height)
    bins=np.clip(((v-t)*10/height).astype(np.int32),0,9)
    if max(len(np.unique(bins[stripe&(abs(u-x0)<.24*width)])) for x0 in (left,right))<5:return
    q=np.float32([[left,t],[left,b],[right,b],[right,t]])@basis+center
    return q

def regions(im,anchor,team,occupied):
    c=anchor.mean(0)
    h=(np.linalg.norm(anchor[0]-anchor[1])+np.linalg.norm(anchor[2]-anchor[3]))*.5
    if h<14 or h>im.shape[0]*.30:return
    width=(np.linalg.norm(anchor[0]-anchor[3])+np.linalg.norm(anchor[1]-anchor[2]))*.5
    if not .56<width/h<1.49:return
    for direction in (-1,1):
        if any(1.7*h<=direction*(v[0]-c[0])<=4.7*h and abs(v[1]-c[1])<.94*h for v in occupied):continue
        x1,x2=sorted(int(c[0]+direction*h*s) for s in (1.25,4.8))
        x1=max(0,x1);x2=min(im.shape[1],x2)
        y1=max(0,int(c[1]-1.55*h));y2=min(im.shape[0],int(c[1]+1.38*h))
        if x2-x1<h*.5 or y2-y1<h*.65:continue
        roi=im[y1:y2,x1:x2]
        b,g,r=cv.split(roi)
        a,z=(r,b) if team else (b,r)
        chroma=cv.subtract(a,g)
        side=cv.subtract(a,z)
        sig=cv.addWeighted(chroma,.63,side,.37,0)
        peak=cv.minMaxLoc(sig)[1]
        if peak<29:continue
        # A local response ignores the much brighter front plate outside this strip.
        mask=cv.inRange(sig,int(np.clip(peak*.27,14,57)),255)
        cv.bitwise_and(mask,cv.inRange(a,48,255),mask)
        cv.bitwise_and(mask,cv.inRange(side,10,255),mask)
        mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,MORPH)
        for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,z=cv.boundingRect(cnt)
            if not (.63*h<=z<=1.43*h and .13*z<w<1.24*z and cv.contourArea(cv.convexHull(cnt))>.085*h*h):continue
            q=estimate(cnt,sig,a,h)
            if q is None:continue
            center=q.mean(0)+np.float32([x1,y1])
            dx,dy=(center-c)/h
            if not (1.85<abs(dx)<4.3 and abs(dy)<.92):continue
            if any(np.linalg.norm(center-v)<.50*h for v in occupied):continue
            source=cv.merge((a,g,b if team else r))
            tiles=[cv.warpPerspective(source,cv.getPerspectiveTransform(q,dst),(32,32),flags=cv.INTER_CUBIC) for dst in DESTS]
            yield q+np.float32([x1,y1]),tiles

class Rescue:
    def __init__(self,threshold=.70,fallback=True):
        if not .5<=threshold<=1:raise ValueError(threshold)
        self.threshold=threshold
        self.fallback=None
        if fallback:
            from .classic import load
            self.fallback=load(threshold)
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(HERE/'side.onnx'),opts,providers=['CPUExecutionProvider'])
    def extra(self,bgr,detections):
        anchor=max(detections,key=lambda d:d['score'])
        team=anchor['cls']//4
        seen=[np.float32(row['q']).mean(0) for row in detections]
        candidates=list(regions(bgr,np.float32(anchor['q']),team,seen))
        if not candidates:return []
        crops=np.asarray([t for _,tiles in candidates for t in tiles],dtype=np.float32).transpose(0,3,1,2)/255
        logits=self.session.run(None,{'led':crops})[0].reshape(len(candidates),len(DESTS),5)
        p=np.exp(logits-logits.max(2,keepdims=True))
        p=(p/p.sum(2,keepdims=True)).mean(1)
        return [dict(q=q.tolist(),score=float(probs.max()),cls=int(np.argmax(probs))+4*team,probs=probs.tolist()) for (q,_),probs in zip(candidates,p)]
    def __call__(self,bgr,detections):
        out=list(detections)
        if not out and self.fallback is not None:out=self.fallback(bgr)
        if not out:return out
        anchor=max(out,key=lambda d:d['score'])
        if anchor['score']<max(self.threshold,.90):return out
        for d in sorted(self.extra(bgr,out),key=lambda x:-x['score']):
            if d['score']>=self.threshold and d['cls']==anchor['cls'] and np.argmax(d['probs'])<4:
                out.append({k:d[k] for k in ('cls','score','q')})
                break
        return out
