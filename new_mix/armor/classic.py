"""Stateless LED panel recognition with a coloured contour and a glyph correlation bank."""
from pathlib import Path
import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent/'models'
CORNERS=np.float32([[2,2],[2,33],[33,33],[33,2]])
K3=np.ones((3,3),np.uint8)
K5=np.ones((5,5),np.uint8)

def _bank():
    raw=cv.imread(str(HERE/'glyphs.png'),cv.IMREAD_GRAYSCALE)
    if raw is None:raise RuntimeError('Missing armor/models/glyphs.png. Check the deployment files.')
    stack=[]
    for template in np.hsplit(raw,4):
        for sx,sy in ((1,1),(1.14,1.1),(.90,.92),(1.23,1.04)):
            for dx in (-1.45,0.,1.45):
                for dy in (-1.1,0.,1.1):
                    trans=np.float32([[sx*47/31,0,23.5+(dx-9.5)*sx*47/31],
                                      [0,sy*47/31,23.5+(dy-9.5)*sy*47/31]])
                    glyph=cv.warpAffine(template,trans,(20,20),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
                    stack.append(glyph.ravel())
    stack=np.float32(stack)
    stack-=stack.mean(1,keepdims=True)
    return stack/np.linalg.norm(stack,axis=1,keepdims=True)

def _corners(contour):
    hull=cv.convexHull(contour)
    length=cv.arcLength(hull,True)
    for f in (.045,.064,.029):
        approx=cv.approxPolyDP(hull,f*length,True)
        if len(approx)==4:
            v=approx[:,0,:]
            break
    else:
        v=cv.boxPoints(cv.minAreaRect(hull))
    a,b,c,d=v[v[:,0].argsort()]
    if a[1]>b[1]:a,b=b,a
    if c[1]<d[1]:c,d=d,c
    q=np.float32([a,b,c,d])
    sizes=np.linalg.norm(q[[1,2,3,0]]-q,axis=1)
    height=(sizes[0]+sizes[2])*.5
    width=(sizes[1]+sizes[3])*.5
    if height<7 or width<.21*height or width>1.59*height:return
    if min(b[1]-a[1],c[1]-d[1])<.58*height:return
    if min(d[0]-a[0],c[0]-b[0])<.43*width:return
    if max(abs(int(b[0])-int(a[0])),abs(int(c[0])-int(d[0])))>.5*height:return
    if height<14:return q
    # Estimate four support lines from the middle of each edge. Corner LEDs
    # stop short of the intersections. A hull alone systematically cuts them off.
    pts=np.float32(contour[:,0,:])
    lines=[]
    for i,t in enumerate(q):
        axis=(q[(i+1)%4]-t)/sizes[i]
        norm=np.array([-axis[1],axis[0]])
        centered=pts-t
        use=(np.abs(centered@axis-.5*sizes[i])<.34*sizes[i])&(np.abs(centered@norm)<.090*height+1.1)
        p=pts[use]
        if len(p)<4:return q
        dx,dy,x,y=cv.fitLine(p,cv.DIST_L2,0,.01,.01).ravel()
        lines.append([dy,-dx,dx*y-dy*x])
    m=np.float32(lines)
    cross=np.cross(m[[3,0,1,2]],m)
    if np.min(np.abs(cross[:,2]))<.34:return q
    fine=cross[:,:2]/cross[:,2:]
    return fine if np.max(np.abs(fine-q))<.17*height else q

def _match(q,signal,raw,green,bank):
    matrix=cv.getPerspectiveTransform(q,CORNERS)
    c=cv.warpPerspective(signal,matrix,(36,36))
    intensity=cv.warpPerspective(raw,matrix,(36,36))
    sides=np.stack([c[6:30,0:9].max(1),c[6:30,27:].max(1),c[0:9,6:30].max(0),c[27:,6:30].max(0)])
    peak=float(sides.mean())
    if peak<48:return
    coverage=(sides>max(.37*peak,30)).mean(1)
    if coverage.mean()<.62 or min(coverage)<.08:return
    # A single status LED has a bright centre. A dot matrix display has a
    # darker support behind the glyph and an independently lit perimeter.
    ends=np.stack([intensity[6:30,:9].max(1),intensity[6:30,27:].max(1),
                   intensity[:9,6:30].max(0),intensity[27:,6:30].max(0)])
    light=float(ends.mean())
    contrast=light-float(intensity[8:28,8:28].mean())
    chroma=peak-float(c[8:28,8:28].mean())
    if light<100 or (contrast<10 and chroma<20) or (chroma<3 and contrast<25):return
    if chroma<25 and cv.mean(cv.warpPerspective(green,matrix,(36,36)))[0]>.68*light:return
    # Colour contrast and absolute brightness are complementary when one
    # colour channel clips. Normalized correlation removes local DC and gain.
    patch=cv.addWeighted(c,.62,intensity,.38,0)
    core=cv.GaussianBlur(patch,(5,5),.85)[8:28,8:28].astype(np.float32)
    core-=core.mean()
    norm=float(cv.norm(core))
    if norm<185:return
    scores=cv.gemm(bank,core.reshape(-1,1),1/norm,None,0).reshape(4,-1).max(1)
    best=int(scores.argmax())
    corr=float(scores[best])
    margin=corr-float(np.partition(scores,-2)[-2])
    if corr<.40 or margin<.016:return
    shape=(.62*coverage.mean()+.17*min(coverage)+.21*min(1,peak/138))
    aspect=np.linalg.norm(q[2]-q[1])+np.linalg.norm(q[3]-q[0])
    aspect/=np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[3]-q[2])
    quality=.36*shape+.45*corr+.19*min(1.,margin/.26)
    # Foreshortening and occlusion can remove the vertical line of the
    # display. Discount the foreshortened match even when its glyph fits.
    score=quality-.84*max(0.,.61-aspect)-.13*max(0.,1.-max(chroma,contrast)/38)
    return float(np.clip(score,0,1)),best

def _candidate_boxes(frame):
    h0,w0=frame.shape[:2]
    stride=min(h0,w0,max(1,round(max(h0,w0)/1010)))
    tiny=cv.resize(frame,(w0//stride,h0//stride),interpolation=cv.INTER_AREA) if stride>1 else frame
    b,g,r=cv.split(tiny)
    mask=cv.threshold(cv.subtract(cv.max(b,r),g),52,255,cv.THRESH_BINARY)[1]
    cv.bitwise_and(mask,cv.threshold(cv.max(b,r),78,255,cv.THRESH_BINARY)[1],dst=mask)
    join=cv.morphologyEx(mask,cv.MORPH_CLOSE,K3)
    sx,sy=w0/tiny.shape[1],h0/tiny.shape[0]
    for co in cv.findContours(join,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv.boundingRect(co)
        if h<max(8,round(tiny.shape[1]*.008)) or not .17*h<=w<=1.88*h:continue
        if w*h>tiny.size*.08 or cv.contourArea(cv.convexHull(co))<.39*w*h:continue
        if cv.countNonZero(mask[y:y+h,x:x+w])<.105*w*h:continue
        pad=max(4,int(h*.22))
        x0,y0=max(0,int((x-pad)*sx)),max(0,int((y-pad)*sy))
        crop=frame[y0:int((y+h+pad)*sy),x0:int((x+w+pad)*sx)]
        yield crop,x0,y0,h*sy

def _proposals(frame,bank):
    for crop,x0,y0,height in _candidate_boxes(frame):
        mag=2 if height<17 and frame.shape[1]<800 else 1
        if mag>1:
            crop=cv.resize(crop,None,fx=mag,fy=mag,interpolation=cv.INTER_CUBIC)
            height*=mag
        b,g,r=cv.split(crop)
        side=int(cv.mean(r)[0]>cv.mean(b)[0])
        a,z=(r,b) if side else (b,r)
        d=cv.subtract(a,z)
        # Exclude yellow and cyan props, keeping a margin for clipped LEDs.
        if cv.countNonZero(cv.threshold(cv.subtract(a,g),42,255,0)[1])<.04*d.size:continue
        signal=cv.addWeighted(d,.62,cv.subtract(a,g),.38,0)
        peak=cv.minMaxLoc(signal)[1]
        excellent=False
        for level,k in ((max(48,.33*peak),K3),(max(27,.20*peak),K5),(max(77,.54*peak),K3)):
            if excellent:break
            mask=cv.threshold(signal,level,255,0)[1]
            joined=cv.morphologyEx(mask,cv.MORPH_CLOSE,k)
            for co in cv.findContours(joined,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]:
                x,y,w,h=cv.boundingRect(co)
                if not .67*height<=h<=1.48*height or not .18*h<=w<=1.73*h:continue
                if cv.contourArea(cv.convexHull(co))<.46*w*h:continue
                q=_corners(co)
                if q is None:continue
                match=_match(q,d,a,g,bank)
                if match is not None:
                    score,digit=match
                    excellent=score>.92
                    yield score,side*4+digit,(q+.5)/mag-.5+np.float32([x0,y0])

def load(threshold=.70):
    """Return an independent BGR uint8 frame -> detections function. Score is
    a bounded template/shape quality measure, not a calibrated probability."""
    bank=_bank()
    def predict(frame):
        if not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8 or not frame.size:
            raise ValueError('Expected a nonempty uint8 H x W x 3 BGR frame.')
        keep=[]
        for score,cls,q in sorted(_proposals(frame,bank),key=lambda t:-t[0]):
            if score<threshold:break
            center=q.mean(0)
            h=float(np.ptp(q[:,1]))
            if any(np.linalg.norm(center-p[0])<.44*max(h,p[1]) for p in keep):continue
            keep.append((center,h,dict(score=score,cls=cls,q=q.tolist())))
        return [item[2] for item in keep]
    return predict
