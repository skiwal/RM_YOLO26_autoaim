"""Train an independent verification network for poorly resolved side views."""
import json
import time

import cv2 as cv
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from .cache import SAMPLES, WORK, check_args, training_files
else:
    from cache import SAMPLES, WORK, check_args, training_files

OUT = WORK / 'side'
DEV = 'cuda'


def data():
    files = training_files()
    rng=np.random.default_rng(1227)
    X=[];Y=[];A=[]
    for file in files:
        with np.load(file) as z:
            for im,q,c in zip(z['patch'],z['local'],z['labels']):
                if c<0:
                    x,y=rng.integers(0,56,2)
                    patch=cv.resize(im[y:y+72,x:x+56],(52,52),interpolation=cv.INTER_AREA)
                    team=1 if patch[:,:,2].mean()>patch[:,:,0].mean() else 0
                    label=4;asp=1
                else:
                    pts=(q+.5)*128-.5
                    a,b,d,e=np.linalg.norm(np.roll(q,1,0)-q,axis=1)
                    asp=(a+d)/(b+e)
                    M=cv.getPerspectiveTransform(pts,np.float32([[6,6],[6,45],[45,45],[45,6]]))
                    patch=cv.warpPerspective(im,M,(52,52),flags=cv.INTER_CUBIC)
                    label=int(c)%4;team=int(c)//4
                X.append(patch[:,:,[team*2,1,2-team*2]])
                Y.append(label);A.append(asp)
    return np.array(X),np.int64(Y),np.float32(A)
def block(a,b,s):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=s,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(block(4,20,2),block(20,20,1),block(20,32,2),block(32,32,1),block(32,40,2),block(40,48,1),nn.Flatten(),nn.Dropout(.20),nn.Linear(48*4*4,5))
    def forward(self,led):
        v=led[:,0:1]
        features=torch.cat([v,v-led[:,1:2],v-led[:,2:3],v-F.avg_pool2d(v,9,1,4,count_include_pad=False)],1)
        centered=features-features.mean((2,3),keepdim=True)
        y=centered*torch.rsqrt(centered.square().mean((2,3),keepdim=True)+.0007)
        return self.encode(y.clamp(-3.,3.))
def views(x):
    n=x.shape[0]
    rnd=torch.rand(n,24,device=x.device)
    M=torch.stack([.80+.45*rnd[:,0],.30*(rnd[:,1]-.5),.32*(rnd[:,2]-.5),.14*(rnd[:,3]-.5),.91+.24*rnd[:,4],.14*(rnd[:,5]-.5)],1).view(n,2,3)
    g=F.affine_grid(M,(n,3,32,32),align_corners=False)
    f=F.grid_sample(x,g,padding_mode='border',align_corners=False)
    r=rnd[:,:,None,None]
    # Darkening, bar occlusion and streaked LEDs at low projected width.
    f=f.lerp(F.max_pool2d(f,3,1,1),.5*r[:,6:7]**3)
    grid=torch.arange(32,device=x.device)[None,None,None,:]/32
    hide=torch.where(r[:,7:8]<.5,grid<.23,grid>.77)
    f=f*(1.-hide*.82*r[:,8:9]**2)
    f=f.clamp(.002,1).pow(.6+.85*r[:,9:10])
    f=f.lerp(F.avg_pool2d(f,(3,9),1,(1,4)),.84*r[:,10:11])
    h=np.random.randint(15,33);w=np.random.randint(6,19)
    if np.random.rand()<.87:
        f=F.interpolate(F.interpolate(f,(h,w),mode='area'),(32,32),mode='bilinear',align_corners=False)
    f=f*(.34+.79*r[:,11:12])*(.85+.28*r[:,12:15])+.10*r[:,15:16]
    return (f+torch.randn_like(f)*.012).clamp(0,1)
if __name__=='__main__':
    check = check_args()
    cv.setNumThreads(1);torch.set_num_threads(2);torch.manual_seed(1227);np.random.seed(1227)
    X,Y,A=data()
    if np.bincount(Y).tolist() != SAMPLES:
        raise ValueError('Unexpected training class counts')
    if check:
        print('side', X.shape, np.bincount(Y), 'samples OK')
        raise SystemExit(0)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('The original training configuration needs a CUDA GPU with BF16 support.')
    OUT.mkdir(parents=True, exist_ok=False)
    print(X.shape,np.bincount(Y),np.bincount(Y[A<.6]),torch.cuda.get_device_name(),flush=True)
    X=torch.tensor(X,device=DEV).float().permute(0,3,1,2)/255.
    Y=torch.tensor(Y,device=DEV)
    A=torch.tensor(A,device=DEV)
    groups=[torch.where(Y==j)[0] for j in range(5)]+[torch.where((Y==j)&(A<.60))[0] for j in range(4)]
    net=Net().to(DEV,memory_format=torch.channels_last).train()
    epochs=62
    opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=.0003,fused=True)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    history=[]
    for ep in range(1,epochs+1):
        t=time.monotonic()
        ids=torch.cat([g[torch.randint(len(g),(768,),device=DEV)] for g in groups])
        ids=ids[torch.randperm(len(ids),device=DEV)]
        stats=[]
        for idx in ids.split(192):
            x=views(X[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(x.contiguous(memory_format=torch.channels_last))
                loss=F.cross_entropy(z,Y[idx],label_smoothing=.008)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),6.);opt.step()
            stats.append(torch.stack([loss.detach(),(z.argmax(1)==Y[idx]).float().mean()]))
        decay.step()
        loss,acc=torch.stack(stats).mean(0).tolist()
        history.append(dict(epoch=ep,loss=loss,acc=acc,time=round(time.monotonic()-t,3)))
        if ep%10==0 or ep in (1,epochs):print(history[-1],flush=True)
    net=net.eval().cpu()
    dummy=torch.rand(5,3,32,32)
    torch.save(net.state_dict(),OUT/'side.pt')
    torch.onnx.export(net,dummy,OUT/'side.onnx',opset_version=14,dynamic_axes={'led':{0:'batch'},'out':{0:'batch'}},input_names=['led'],output_names=['out'])
    import onnxruntime as ort
    ortnet=ort.InferenceSession(str(OUT/'side.onnx'),providers=['CPUExecutionProvider'])
    delta=float(abs(net(dummy).detach().numpy()-ortnet.run(None,{'led':dummy.numpy()})[0]).max())
    assert delta<.0001
    info=dict(gpu=torch.cuda.get_device_name(),seed=1227,onnx_error=delta,params=sum(p.numel() for p in net.parameters()),n=np.bincount(Y.cpu().numpy()).tolist(),history=history)
    (OUT/'training.json').write_text(json.dumps(info,indent=1))
    print('saved',delta,info['params'])
