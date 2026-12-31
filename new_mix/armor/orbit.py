"""Causal single-robot estimator. Image-plane state with 3D shape in units of one luminous-frame height.
Corner order TL BL BR TR, image x right and y down. A-D are relative, within a continuous track.
"""
import numpy as np
import math
from collections import deque
PI2=math.pi/2
SIDES=np.arange(4)*PI2
RIGHT=np.array([-.5,-.5,.5,.5])
DOWN=np.array([-.5,.5,.5,-.5])
EPS=np.array([.02,.02,.002,.0001,.0003,.0003])
class Camera:
    def __init__(self,focal,tilt,aspect=1.096,shape=(1280,720)):
        self.focal=focal;self.zero=np.array(shape)*.5;self.ratio=aspect
        self.s,self.c=math.sin(tilt),math.cos(tilt)
        self.dx=RIGHT*self.ratio
        self.dy=DOWN*math.cos(math.radians(15))
        self.dz=DOWN*math.sin(math.radians(15))
    def render(self,b,ids):
        # Batched pinhole projection for a 4-panel ring. Pitch rotates optical y and depth.
        b=np.asarray(b).reshape(-1,6)
        u,v,h,phase,r,step=b.T[:,:,None,None]
        t=phase+SIDES[ids,None]
        ct=np.cos(t);st=np.sin(t)
        x=(r+self.dz)*st+self.dx*ct
        d=-(r+self.dz)*ct+self.dx*st
        y=self.dy+step*(.5-ids[:,None]%2)
        depth=self.c*d+self.s*y
        offset=self.c*y-self.s*d
        k=self.focal/(self.focal+depth*h)
        return np.stack(((u-self.zero[0]+h*x)*k+self.zero[0],(v-self.zero[1]+h*offset)*k+self.zero[1]),axis=-1)
    def project(self,x):
        return self.render(x,np.arange(4))[0]
def camera(scene):
    # Optical approximations only. Select by the recording setup, never by its robot ID.
    f,alpha={2:(1170,.20),3:(1240,.023),5:(930,.0)}[int(scene)]
    return Camera(f,alpha)
def candidate(p):
    q=np.asarray(p[2:]).reshape(4,2)
    l=np.linalg.norm(np.diff(np.vstack([q,q[:1]]),axis=0),axis=1)
    height=(l[0]+l[2])/2;width=(l[1]+l[3])/2
    if height<9 or not .215<width/height<1.43 or l[0]<.55*l[2] or l[2]<.55*l[0]:return
    return (p[0],q,q.mean(0),height,width,p[1])
class Orbit:
    def __init__(self,cam):
        self.cam=cam;self.track=0;self.clear()
    def clear(self):
        self.x=None;self.key=None;self.v=np.zeros(6);self.missing=0;self.age=0
        self.clock=0;self.past=deque(maxlen=26)
    def group(self,ps):
        items=[a for p in ps if (a:=candidate(p)) is not None and (self.key is None or p[0]==self.key)]
        if not items:return []
        best=max(items,key=lambda a:a[4]*a[5]**2)
        if best[4]/best[3]<.33:return []
        if self.x is not None and np.linalg.norm(best[2]-self.x[:2])>4.7*self.x[2]:return []
        pairs=[]
        for a in items:
            if a[0]!=best[0] or a is best:continue
            dx,dy=np.abs(a[2]-best[2])/best[3]
            if 1.7<dx<4.6 and dy<1.12 and .55<a[3]/best[3]<1.48:
                pairs.append((abs(dx-3.25)+.4*dy+1-a[5],a))
        return [best]+([min(pairs,key=lambda r:r[0])[1]] if pairs else [])
    def fit(self,obs,prior):
        h=obs[0][3]; q=np.array([a[1] for a in obs]); dual=len(obs)==2
        side=int(np.sign(obs[-1][2][0]-obs[0][2][0])) if dual else 0
        offset=np.array([0,side] if dual else [0])
        # Signed edge inclination and apparent width each give a cue for yaw.
        # Start-up uses a bank of normalized silhouettes, subsequent frames use the last rigid state.
        if prior is None:
            rx=obs[0][2][0]-self.cam.zero[0]
            yaw=np.arange(-74,75,3)*np.pi/180-math.atan(rx/self.cam.focal)
            if dual:yaw=yaw[yaw*side<-.055]
            pool=np.zeros((len(yaw),6))
            pool[:,:2]=q.mean((0,1));pool[:,2]=h;pool[:,3]=yaw;pool[:,4]=2.34
            ids=offset%4
            for j in range(2):
                proj=self.cam.render(pool,ids)
                mu=proj.mean((1,2))
                pool[:,:2]+=q.mean((0,1))-mu
                if j==0:
                    a=proj-mu[:,None,None,:]
                    pool[:,2]*=np.clip(np.sum(a*(q-q.mean((0,1))),axis=(1,2,3))/np.sum(a*a,axis=(1,2,3)),.80,1.28)
            index=((self.cam.render(pool,ids)-q)**2).sum((1,2,3)).argmin()
            state=pool[index].copy();target=state.copy()
        else:
            pred=self.cam.project(prior)
            # Keep assignment causal, including frames that switch which plate is widest.
            ids0=(np.arange(4)[:,None]+offset)%4
            cost=((pred[ids0]-q)**2).mean((1,2,3))
            facing=np.cos(prior[3]+SIDES+math.atan((prior[0]-self.cam.zero[0])/self.cam.focal))
            cost+=np.sum(np.minimum(0,facing[ids0])**2,1)*(3*h)**2
            ids=ids0[cost.argmin()]; state=prior.copy();target=prior
        # IRLS in pixel space, with a shape prior. Only a pair constrains stagger and radius.
        conf=np.array([a[5] for a in obs])
        aspects=np.array([a[4]/a[3] for a in obs])
        quality=(.35+.65*np.clip(aspects/.58,0,1))*conf
        if prior is None:reg=np.array([.02,.02,.1,1.,7.,6. if dual else 10000.])
        else:reg=np.array([.26,.26,1.75,max(4.,h*(.19 if dual else .39)),max(22.,h*1.3) if dual else 10000.,max(18.,h*.82) if dual else 10000.])
        for _ in range(5 if prior is None else 3):
            batch=np.broadcast_to(state,(7,6)).copy()
            batch[1:]+=np.diag(EPS)
            proj=self.cam.render(batch,ids)
            residual=(q-proj[0]).ravel()
            jac=((proj[1:]-proj[0]).reshape(6,-1)/EPS[:,None]).T
            weights=np.repeat(quality,8)/np.sqrt(1+(residual/max(2.,.075*h))**2)
            jt=jac.T*weights
            move=np.linalg.solve(jt@jac+np.diag(reg**2),jt@residual+reg**2*(target-state))
            state+=move
            state[2]=np.clip(state[2],7.,220.)
            state[4:]=np.clip(state[4:],[1.75,-.80],[2.96,.80])
            if np.linalg.norm(move[:3])<.025:break
        err=np.linalg.norm(self.cam.render(state,ids)[0]-q,axis=-1).mean(1)
        if err.max()>max(3.2,.145*h):
            if dual:return self.fit([obs[0]],prior)
            return None
        return state,dict(zip(map(int,ids),obs)),float(err.mean())
    def step(self,ps,dt):
        if not 0<dt<=.2:raise ValueError(dt)
        self.clock+=dt
        prior=self.x+self.v*dt if self.x is not None else None
        observations=self.group(ps)
        result=self.fit(observations,prior) if observations else None
        mapped={};err=None
        if result is None:
            self.missing+=dt
            if prior is None or self.missing>.15:
                self.clear();return None
            self.x=prior
        else:
            fit,mapped,err=result
            if prior is None:
                self.x=fit;self.key=observations[0][0];self.track+=1
            else:
                change=fit-prior
                # Two visible plates constrain motion reliably. Keep the weak single-view yaw bounded.
                dual=len(mapped)==2
                gain=np.array([.86,.79,.42,.83 if dual else .67,.36,.5])
                beta=np.array([.19,.14,.046,.19 if dual else .087,0.,0.])
                rate=dt*60
                self.x=prior+(1-(1-gain)**rate)*change
                self.v+=beta*60*rate*change
                limit=np.array([1900,1050,90,18,0.,0.])
                self.v=np.clip(self.v,-limit,limit)
            self.missing=0;self.age+=1
            self.past.append((self.clock,self.x.copy(),len(mapped)))
        velocity=self.v.copy()
        if len(self.past)>=5:
            # A short weighted regression suppresses width jitter while retaining angular velocity.
            hist=np.array([np.r_[t,x[:4],n] for t,x,n in self.past if t>=self.clock-.15])
            if len(hist)>=4:
                t=hist[:,0]-self.clock
                w=np.exp(t/.085)*np.where(hist[:,-1]==2,1.,.65)
                u=t-np.average(t,weights=w)
                slope=(w*u)@hist[:,1:5]/((w*u)@u)
                velocity[:4]+=(slope-velocity[:4])*[.50,.60,.45,.48]
        quad=self.cam.project(self.x)
        ahead=self.cam.project(self.x+velocity*.100)
        return dict(epoch=self.track,key=self.key,age=self.age,gap=self.missing,state=self.x.tolist(),velocity=velocity.tolist(),raw_velocity=self.v.tolist(),
                    q=quad.tolist(),future=ahead.mean(1).tolist() if self.age>=6 else None,
                    obs={str(i):o[1].tolist() for i,o in mapped.items()},conf={str(i):o[5] for i,o in mapped.items()},fit=err)
