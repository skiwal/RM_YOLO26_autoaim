"""CPU-only side-panel verifier with one-pass early exits and three-view ambiguity resolution."""
import json
import numpy as np
import cv2 as cv
from pathlib import Path
from .rescue import Rescue,estimate,DESTS,MORPH
GATES=json.loads((Path(__file__).resolve().parent/'models/gates.json').read_text())
# Same local geometry as plus.search.rescue.regions, deferring the projection.
def deferred(im,anchor,team,occupied):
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
            yield q+np.float32([x1,y1]), source,q

def views(src,q,scales):
    return [cv.warpPerspective(src,cv.getPerspectiveTransform(q,DESTS[k]),(32,32),flags=cv.INTER_CUBIC) for k in scales]

def prediction(q,probs,team):
    digit=int(np.argmax(probs))
    return dict(q=q.tolist(),score=float(probs[digit]),cls=digit+4*team,probs=probs.tolist())

class AdaptiveRescue(Rescue):
    """Same API as Rescue. last is (candidate count, projections, network calls, decision).

    Limits were fitted for score>=.70 only. Other cutoffs and multi-candidate
    batches fall back to the fixed variant to preserve score ranking.
    """
    def __init__(self,threshold=.70,fallback=True):
        super().__init__(threshold,fallback)
        self.first=int(GATES['scale'])
        self.remaining=tuple(k for k in range(3) if k!=self.first)
        self.lo=float(GATES['low'])
        self.hi=float(GATES['high'])
        self.last=(0,0,0,'inactive')

    def __call__(self,bgr,detections):
        self.last=(0,0,0,'inactive')
        return super().__call__(bgr,detections)

    def infer(self,tiles):
        x=np.asarray(tiles,dtype=np.float32).transpose(0,3,1,2)/255
        z=self.session.run(None,{'led':x})[0]
        p=np.exp(z-z.max(1,keepdims=True))
        return p/p.sum(1,keepdims=True)

    def extra(self,bgr,detections):
        anchor=max(detections,key=lambda d:d['score'])
        team=anchor['cls']//4
        seen=[np.float32(row['q']).mean(0) for row in detections]
        candidates=list(deferred(bgr,np.float32(anchor['q']),team,seen))
        n=len(candidates)
        if n==0:
            self.last=(0,0,0,'no_crop')
            return []
        if n>1 or self.threshold!=.70:
            self.last=(n,3*n,1,'fixed_batch')
            batch=[tile for _,src,q in candidates for tile in views(src,q,range(3))]
            p=self.infer(batch).reshape(n,3,5).mean(1)
            return [prediction(q,s,team) for (q,_,_),s in zip(candidates,p)]
        quad,src,q=candidates[0]
        first=self.infer(views(src,q,(self.first,)))[0]
        x=float(first[anchor['cls']%4])
        if x>=self.hi or x<=self.lo:
            self.last=(1,1,1,'positive' if x>=self.hi else 'negative')
            return [prediction(quad,first,team)]
        others=self.infer(views(src,q,self.remaining))
        complete=[others[0],others[1]]
        complete.insert(self.first,first)
        self.last=(1,3,2,'uncertain')
        return [prediction(quad,np.float32(complete).mean(0),team)]
