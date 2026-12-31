"""Stateless full-frame proposals, local exposure adaptation and intensity CNN for 2027 panels."""
from pathlib import Path
import cv2 as cv
import numpy as np
import onnxruntime as ort
HERE=Path(__file__).resolve().parent/'models'
DST=np.float32([[3.6,3.6],[3.6,35.4],[35.4,35.4],[35.4,3.6]])
K=np.ones((3,3),np.uint8)
def quad(cnt):
    hull=cv.convexHull(cnt)
    r=cv.minAreaRect(hull)
    if min(r[1]) < 4 or cv.contourArea(hull)<.59*np.prod(r[1]):return
    v=cv.boxPoints(r)
    a,b,c,d=v[v[:,1].argsort()]
    if a[0]>b[0]:a,b=b,a
    if c[0]<d[0]:c,d=d,c
    q=np.float32([a,d,c,b])
    l=np.linalg.norm(q-np.roll(q,-1,axis=0),axis=1)
    if not .22<=l[1]/l[0]<=1.49:return
    # Estimate the two dominant slopes from the four sides; fit only the middle part of each.
    p=cnt.reshape(-1,2)
    lines=[]
    for u,w in zip(q,np.roll(q,-1,axis=0)):
        e=w-u
        side=max(np.linalg.norm(e),1)
        axis=e/side
        n=np.float32([-axis[1],axis[0]])
        rel=p-u
        t=rel@axis
        sel=p[(t>.15*side)&(t<.85*side)&(abs(rel@n)<min(l)*.17+1.)]
        if len(sel)>=4:
            dx,dy,x,y=cv.fitLine(sel,cv.DIST_L2,0,.01,.01).ravel()
            if abs(dx*n[0]+dy*n[1])>.28:dx,dy,x,y=*axis,*u
        else:dx,dy,x,y=*axis,*u
        lines.append([dy,-dx,dx*y-dy*x])
    crosses=np.cross(np.roll(lines,1,axis=0),lines)
    if np.any(abs(crosses[:,2])<.5):return q
    return (crosses[:,:2]/crosses[:,2:]).astype(np.float32)
def proposals(im,scratch):
    if len(scratch)==0 or scratch[0].shape!=im.shape[:2]:
        scratch[:]=[np.empty(im.shape[:2],np.uint8) for _ in range(4)]
    blue,red,delta,mask=scratch
    cv.extractChannel(im,0,blue);cv.extractChannel(im,2,red)
    cv.extractChannel(im,1,mask)
    cv.max(blue,red,delta)
    cv.subtract(delta,mask,delta)
    cv.threshold(delta,41,255,cv.THRESH_BINARY,mask)
    cv.morphologyEx(mask,cv.MORPH_CLOSE,K,dst=mask)
    for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]:
        x,y,w,h=cv.boundingRect(cnt)
        if h<7 or w<5 or not .19*h<w<1.90*h or len(cnt)<1.5*h:continue
        win=np.s_[y:y+h,x:x+w]
        b,r=blue[win],red[win]
        if cv.minMaxLoc(delta[win])[1]<59:continue
        side=int(cv.mean(r,mask[win])[0]>cv.mean(b,mask[win])[0])
        field=r if side else b
        vmax=cv.minMaxLoc(field)[1]
        if vmax<98:continue
        green=cv.extractChannel(im[win],1)
        if cv.minMaxLoc(cv.subtract(field,green))[1]<39:continue
        # Recover the lit edge inside the halo, from local brightness instead of colour alone.
        local=cv.bitwise_and(field,field,mask=mask[win])
        a=cv.threshold(local,vmax*.635,255,cv.THRESH_BINARY)[1]
        a=cv.morphologyEx(a,cv.MORPH_CLOSE,K)
        contours=cv.findContours(a,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
        if contours:
            inner=max(contours,key=cv.contourArea)
            if cv.contourArea(cv.convexHull(inner))>.40*w*h and cv.boundingRect(inner)[3]>.6*h:
                cnt=inner+np.int32([x,y])
        q=quad(cnt)
        if q is None:continue
        M=cv.getPerspectiveTransform(q,DST)
        tile=cv.warpPerspective(red if side else blue,M,(40,40))
        mid=tile[9:31,9:31]
        s=np.stack((tile[9:31,2:10].max(1),tile[9:31,30:38].max(1),tile[2:10,9:31].max(0),tile[30:38,9:31].max(0)))
        level=s.mean()
        if level<81 or mid.max()-int(mid.min())<22 or mid.mean()>level*1.025:continue
        if (s>level*.61).mean()<.65 or mid.max()<.50*level:continue
        yield tile,side,q
class Detector:
    def __init__(self,threshold=.70):
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(HERE/'digits.onnx'),opts,providers=['CPUExecutionProvider'])
        self.scratch=[]
        self.threshold=threshold
    def __call__(self,im):
        dets=list(proposals(im,self.scratch))
        if not dets:return []
        x=np.stack([v[0] for v in dets]).astype(np.float32)[:,None]/255
        z=self.session.run(None,{'led':x})[0]
        p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(1,keepdims=True)
        out=[]
        for (tile,side,q),prob in zip(dets,p):
            cl=int(np.argmax(prob)); conf=float(prob[cl])
            if cl<4 and conf>=self.threshold:
                out.append(dict(cls=4*side+cl,score=conf,q=q.tolist()))
        return sorted(out,key=lambda r:-r['score'])
def load():return Detector()
