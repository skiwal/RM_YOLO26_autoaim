"""Original uninstrumented CPU baseline for paired evaluation."""
import numpy as np
from .orbit import camera,Orbit
from .hybrid import Detector
from .classic import load as classic
from .rescue import Rescue
from .common import pack,keep,mapping,NAMES

class Analyzer:
    def __init__(self,scene,*,geometry=None):
        self.detector=Detector(.70)
        self.classic=classic(.70)
        self.rescue=Rescue(.70,False)
        self.geometry=geometry or camera(scene)
        self.tracker=Orbit(self.geometry)
    def reset(self):
        self.tracker=Orbit(self.geometry)
    def step(self,bgr,dt):
        if bgr.shape!=(720,1280,3) or bgr.dtype!=np.uint8:raise ValueError('Expected 1280x720 BGR uint8')
        h=keep([pack(r) for r in self.detector(bgr)])
        large=h or keep([pack(r) for r in self.classic(bgr)])
        base=large[:1]+[p for p in large[1:] if p[1]>=.95]
        augmented=self.rescue(bgr,[mapping(p) for p in base])
        extra=keep([pack(p) for p in augmented[len(base):]])
        obs=base+extra
        labels=['hybrid' if h else 'classicgreen']*len(base)+['side']*len(extra)
        model=self.tracker.step(obs,dt)
        if model is not None:
            model.update(current=np.mean(model['q'],axis=1).tolist(),name=NAMES[model['key']])
        return dict(detections=[dict(mapping(p),name=NAMES[p[0]],source=s) for p,s in zip(obs,labels)],model=model)
