"""Instrumented RM27 CPU pipeline. The input array is always the original 1280x720 BGR frame."""
from pathlib import Path
from time import perf_counter_ns as tick
from functools import lru_cache
from collections import Counter
import os,ctypes as C,weakref
import numpy as np
import cv2 as cv
from .hybrid import quad,DST,K,Detector
from .common import mapping,pack,keep,NAMES
from .classic import load as classic
from .rescue import Rescue
from .orbit import Orbit,camera
HERE=Path(__file__).resolve().parent
STAGES=['scan','morph_contours','fit_warp','primary','filter','fallback','side','geometry','pack','total']
@lru_cache(None)
def library(variant):
    path=HERE/'native'/(variant+('.dll' if os.name=='nt' else '.so'))
    if not path.is_file():raise FileNotFoundError('Run python tools/build.py before using native modes.')
    dll=C.CDLL(str(path));ptr=C.c_void_p
    dll.search_new.argtypes=[];dll.search_new.restype=ptr
    dll.search_free.argtypes=[ptr];dll.search_free.restype=None
    dll.search_backend.argtypes=[];dll.search_backend.restype=C.c_char_p
    dll.search_mask.argtypes=[ptr,ptr,C.c_int,C.c_int,C.c_int,C.c_int,ptr,ptr]
    dll.search_mask.restype=C.c_int
    return dll
class Scan:
    def __init__(self,step=1,scalar=False):
        self.dll=library('scalar' if scalar else 'scan')
        self.backend=self.dll.search_backend().decode()
        self.ctx=self.dll.search_new()
        if not self.ctx:raise MemoryError
        self.close=weakref.finalize(self,self.dll.search_free,self.ctx)
        self.step=step
        self.info=(C.c_int*6)()
        self.mask=np.empty((720,1280),np.uint8)
    def __call__(self,bgr):
        if bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8:raise ValueError('Expected BGR uint8')
        if bgr.strides[1:]!=(3,1) or bgr.strides[0]<bgr.shape[1]*3:bgr=np.ascontiguousarray(bgr)
        if self.mask.shape!=bgr.shape[:2]:self.mask=np.empty(bgr.shape[:2],np.uint8)
        rc=self.dll.search_mask(self.ctx,bgr.ctypes.data,bgr.shape[1],bgr.shape[0],bgr.strides[0],self.step,self.mask.ctypes.data,self.info)
        if rc:raise RuntimeError('search_mask failed %d'%rc)
        return self.mask
class SideCalls:
    def __init__(self,net):self.net=net
    def run(self,keys,inputs):
        self.n+=len(inputs['led'])
        return self.net.run(keys,inputs)
class Edges:
    def __init__(self):
        self.dll=C.CDLL(str(HERE/'native'/('edges.dll' if os.name=='nt' else 'edges.so')))
        self.fit=self.dll.fit_edges
        self.fit.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
        self.fit.restype=C.c_int
    def __call__(self,cnt):
        hull=cv.convexHull(cnt)
        r=cv.minAreaRect(hull)
        if min(r[1])<4 or cv.contourArea(hull)<.59*np.prod(r[1]):return
        p=cv.boxPoints(r)
        c=p[p[:,1].argsort()]
        q=np.empty((4,2),np.float32)
        arr=np.ascontiguousarray(cnt,dtype=np.int32)
        assert arr.size==2*len(cnt)
        rc=self.fit(arr.ctypes.data,len(cnt),c.ctypes.data,q.ctypes.data)
        if rc<0:raise RuntimeError(rc)
        if rc:return q
class Pipeline:
    """A0 reference, A1 dense, A2 stride two. Append Q for native edge fitting, G for native geometry, S for adaptive side search."""
    def __init__(self,scene=2,version='A2QG',*,scalar=False,geometry=None):
        if version[:2] not in ('A0','A1','A2') or version[2:] not in ('','G','S','GS','Q','QG','QGS','QS'):
            raise ValueError(version)
        self.version=version
        self.quad=Edges() if 'Q' in version else quad
        self.detector=Detector(.70)
        self.fallback=classic(.70)
        self.geometry=geometry or camera(scene)
        self.scan=None if version[1]=='0' else Scan(int(version[1]),scalar)
        self.backend=self.scan.backend if self.scan else 'opencv'
        self.buffers=[np.empty((720,1280),np.uint8) for _ in range(4)] if not self.scan else []
        self.tracker_class=Orbit
        if 'G' in version:
            from .fast import FastOrbit
            self.tracker_class=FastOrbit
        if 'S' in version:
            from .adaptive import AdaptiveRescue
            self.side=AdaptiveRescue(.70,False)
        else:self.side=Rescue(.70,False)
        self.meter=SideCalls(self.side.session)
        self.side.session=self.meter
        self.last_ms={};self.counts=Counter()
        self.reset()
    def reset(self):
        self.tracker=self.tracker_class(self.geometry)
    def candidates(self,im):
        c=self.counts=Counter()
        s=tick()
        if self.scan:
            mask=self.scan(im)
            c.update(dict(zip(('positions','spans','components','small_group','roi_count','roi_pixels'),self.scan.info)))
        else:
            blue,red,delta,mask=self.buffers
            cv.extractChannel(im,0,blue);cv.extractChannel(im,2,red);cv.extractChannel(im,1,mask)
            cv.max(blue,red,delta);cv.subtract(delta,mask,delta)
            cv.threshold(delta,41,255,cv.THRESH_BINARY,mask)
            c['positions']=mask.size
        a=tick()
        cv.morphologyEx(mask,cv.MORPH_CLOSE,K,dst=mask)
        contours=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
        b0=tick()
        c['contours']=len(contours);tiles=[]
        for cnt in contours:
            x,y,w,h=cv.boundingRect(cnt)
            if h<7 or w<5 or not .19*h<w<1.90*h or len(cnt)<1.5*h:
                c['reject_size']+=1;continue
            win=np.s_[y:y+h,x:x+w]
            if self.scan:
                b,green,r=cv.split(im[win])
                peak=cv.minMaxLoc(cv.subtract(cv.max(b,r),green))[1]
            else:
                b,r=blue[win],red[win]
                peak=cv.minMaxLoc(delta[win])[1]
            if peak<59:
                c['reject_delta']+=1;continue
            side=int(cv.mean(r,mask[win])[0]>cv.mean(b,mask[win])[0])
            field=r if side else b
            vmax=cv.minMaxLoc(field)[1]
            if vmax<98:
                c['reject_dark']+=1;continue
            if not self.scan:green=cv.extractChannel(im[win],1)
            if cv.minMaxLoc(cv.subtract(field,green))[1]<39:
                c['reject_green']+=1;continue
            local=cv.bitwise_and(field,field,mask=mask[win])
            inner_mask=cv.threshold(local,vmax*.635,255,cv.THRESH_BINARY)[1]
            inner_mask=cv.morphologyEx(inner_mask,cv.MORPH_CLOSE,K)
            sub=cv.findContours(inner_mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
            if sub:
                inner=max(sub,key=cv.contourArea)
                if cv.contourArea(cv.convexHull(inner))>.40*w*h and cv.boundingRect(inner)[3]>.6*h:
                    cnt=inner+np.int32([x,y])
            q=self.quad(cnt)
            if q is None:
                c['reject_quad']+=1;continue
            M=cv.getPerspectiveTransform(q,DST)
            # Native search leaves BGR in place, so warp the small crop before selecting the channel.
            if self.scan:tile=cv.extractChannel(cv.warpPerspective(im,M,(40,40)),2 if side else 0)
            else:tile=cv.warpPerspective(red if side else blue,M,(40,40))
            mid=tile[9:31,9:31]
            edge=np.stack((tile[9:31,2:10].max(1),tile[9:31,30:38].max(1),tile[2:10,9:31].max(0),tile[30:38,9:31].max(0)))
            level=edge.mean()
            if level<81 or mid.max()-int(mid.min())<22 or mid.mean()>level*1.025 or (edge>level*.61).mean()<.65 or mid.max()<.50*level:
                c['reject_texture']+=1;continue
            tiles.append((tile,side,q))
        c['tiles']=len(tiles)
        self.last_ms=dict(scan=(a-s)*1e-6,morph_contours=(b0-a)*1e-6,fit_warp=(tick()-b0)*1e-6)
        return tiles
    def primary(self,tiles):
        p=[]
        if tiles:
            batch=np.stack([v[0] for v in tiles]).astype(np.float32)[:,None]/255
            z=self.detector.session.run(None,{'led':batch})[0]
            prob=np.exp(z-z.max(axis=1,keepdims=True));prob/=prob.sum(1,keepdims=True)
            for (_,side,q),pr in zip(tiles,prob):
                cl=int(np.argmax(pr));score=float(pr[cl])
                if cl==4:self.counts['reject_background']+=1
                elif score<.70:self.counts['reject_primary']+=1
                else:p.append(dict(cls=4*side+cl,score=score,q=q.tolist()))
        return sorted(p,key=lambda r:-r['score'])
    def detect(self,im):
        if im.shape!=(720,1280,3) or im.dtype!=np.uint8:raise ValueError('1280x720 BGR uint8 required')
        tiles=self.candidates(im)
        ms=self.last_ms;c=self.counts
        s=tick();raw=self.primary(tiles);a=tick()
        h=keep([pack(r) for r in raw])
        c['reject_border']=len(raw)-len(h)
        b=tick();large=h or keep([pack(r) for r in self.fallback(im)])
        d=tick();c['fallback']=int(not h)
        base=large[:1]+[p for p in large[1:] if p[1]>=.95]
        c['reject_secondary']=len(large)-len(base)
        e=tick()
        self.meter.n=0
        augmented=self.side(im,[mapping(p) for p in base])
        extra=keep([pack(p) for p in augmented[len(base):]])
        c['side_views']=self.meter.n;c['side_added']=len(extra);c['base']=len(base)
        c['side_candidates']=self.side.last[0] if hasattr(self.side,'last') else self.meter.n//3
        labels=['hybrid' if h else 'classicgreen']*len(base)+['side']*len(extra)
        ms.update(primary=(a-s)*1e-6,filter=(b-a+e-d)*1e-6,fallback=(d-b)*1e-6,side=(tick()-e)*1e-6)
        return base+extra,labels
    def step(self,bgr,dt):
        s=tick()
        obs,labels=self.detect(bgr)
        a=tick();model=self.tracker.step(obs,dt);b=tick()
        if model is not None:
            model.update(current=np.mean(model['q'],axis=1).tolist(),name=NAMES[model['key']])
        result=dict(detections=[dict(mapping(p),name=NAMES[p[0]],source=name) for p,name in zip(obs,labels)],model=model)
        now=tick()
        self.last_ms.update(geometry=(b-a)*1e-6,pack=(now-b)*1e-6,total=(now-s)*1e-6)
        return result
