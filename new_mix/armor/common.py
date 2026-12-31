"""Shared class indices, margin checks and output rounding."""
import numpy as np

NAMES=['B1','B3','B4','B7','R1','R3','R4','R7']
def inside(q,width,height,margin):
    if not margin:return True
    xs,ys=zip(*q)
    left,right,top,bottom=round(min(xs),2),round(max(xs),2),round(min(ys),2),round(max(ys),2)
    return min(left,top,width-1-right,height-1-bottom)>=margin*(bottom-top)

def pack(p):
    return [int(p['cls']),round(float(p['score']),7),*[round(float(x),3) for xy in p['q'] for x in xy]]
def keep(rows):
    return [p for p in rows if inside(list(zip(p[2::2],p[3::2])),1280,720,.1)]
def mapping(p):
    return dict(cls=p[0],q=np.array(p[2:]).reshape(4,2).tolist(),score=p[1])
