"""Local single-frame experiment. No test/validation imagery and no pretrained weights."""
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

OUT = WORK / 'digits'


def data():
    files = training_files()
    rng=np.random.default_rng(301)
    patches=[];y=[]
    for f in files:
        with np.load(f) as z:
            for im,q,cl in zip(z['patch'],z['local'],z['labels']):
                if cl<0:
                    offset=rng.integers(0,40,2)
                    a=im[offset[1]:offset[1]+80,offset[0]:offset[0]+80]
                    x=cv.resize(cv.max(a[:,:,0],a[:,:,2]),(64,64),interpolation=cv.INTER_AREA)
                    y.append(4)
                else:
                    verts=(q+.5)*128-.5
                    m=cv.getPerspectiveTransform(verts,np.float32([[6,6],[6,57],[57,57],[57,6]]))
                    x=cv.warpPerspective(im[:,:,0 if cl<4 else 2],m,(64,64),flags=cv.INTER_CUBIC)
                    y.append(int(cl%4))
                patches.append(x)
    return np.ascontiguousarray(patches),np.int64(y)
def conv(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class Digit(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(conv(2,16,3,2),conv(16,24),conv(24,32,3,2),conv(32,32),conv(32,48,3,2),conv(48,48),nn.Flatten(),nn.Dropout(.16),nn.Linear(48*5*5,5))
    def forward(self,x):
        # Normalize local illumination, then append continuous local contrast.
        sigma=(x.square().mean((2,3),keepdim=True)-x.mean((2,3),keepdim=True).square()).clamp(min=0.0)
        z=((x-x.mean((2,3),keepdim=True))*torch.rsqrt(sigma+.0016)).clamp(-2.8,2.8)
        hp=z-F.avg_pool2d(z,9,stride=1,padding=4,count_include_pad=False)
        return self.net(torch.cat([z,hp],1))
def augment(x):
    n=len(x)
    r=torch.rand(n,20,device=x.device)
    a=(r[:,0]-.5)*.30
    scale=.76+.44*r[:,1]
    t=torch.stack([a.cos()*scale,(a.sin()+.18*(r[:,2]-.5)),(r[:,3]-.5)*.18,-a.sin()+.18*(r[:,4]-.5),scale*(.91+.18*r[:,5]),(r[:,6]-.5)*.18],1).view(-1,2,3)
    grid=F.affine_grid(t,(n,1,40,40),align_corners=False)
    im=F.grid_sample(x,grid,padding_mode='border',align_corners=False)
    r=r[:,:,None,None]
    # Emulate halos, small targets, partial row dropout, defocus and streaks.
    im=im.lerp(F.max_pool2d(im,3,1,1),r[:,7:8]**3*.65)
    low=F.avg_pool2d(im,5,1,2)
    im=im.lerp(low,r[:,8:9]*.88)
    im=im.lerp(F.avg_pool2d(im,(1,7),1,(0,3)),r[:,9:10]**3*.72)
    if np.random.rand()<.56:
        h=np.random.randint(10,28);w=np.random.randint(max(7,int(h*.55)),h+1)
        im=F.interpolate(F.interpolate(im,size=(h,w),mode='area'),size=(40,40),mode='bilinear',align_corners=False)
    im=im.clamp(.001,1).pow(.55+r[:,10:11]*1.18)
    y=torch.arange(40,device=x.device)[None,None,:,None]/40
    im=im*(1-.52*((r[:,11:12]<.17)&((y-r[:,12:13]).abs()<.023)))
    return (im*(.64+.59*r[:,13:14])+r[:,14:15]*.17+torch.randn_like(im)*.028).clamp(0,1)
if __name__=='__main__':
    check = check_args()
    cv.setNumThreads(1);torch.set_num_threads(2)
    torch.manual_seed(301);np.random.seed(301)
    x,y=data()
    if np.bincount(y).tolist() != SAMPLES:
        raise ValueError('Unexpected training class counts')
    if check:
        print('digits', x.shape, np.bincount(y), 'samples OK')
        raise SystemExit(0)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('The original training configuration needs a CUDA GPU with BF16 support.')
    OUT.mkdir(parents=True, exist_ok=False)
    d='cuda';print(torch.cuda.get_device_name(0),x.shape,np.bincount(y),flush=True)
    xx=torch.from_numpy(x).unsqueeze(1).to(d).float()/255
    yy=torch.from_numpy(y).to(d)
    groups=[torch.where(yy==j)[0] for j in range(5)]
    net=Digit().to(d,memory_format=torch.channels_last).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.00035,fused=True)
    epochs=48
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00009)
    history=[]
    for ep in range(1,epochs+1):
        begin=time.time()
        ids=torch.cat([g[torch.randint(len(g),(1280,),device=d)] for g in groups])
        ids=ids[torch.randperm(len(ids),device=d)]
        stats=[]
        for idx in ids.split(128):
            inp=augment(xx[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=net(inp.contiguous(memory_format=torch.channels_last))
                loss=F.cross_entropy(logits,yy[idx],label_smoothing=.008)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),6.)
            opt.step()
            stats.append(torch.stack((loss.detach(),(logits.argmax(1)==yy[idx]).float().mean())))
        sch.step()
        loss,acc=torch.stack(stats).mean(0).tolist()
        history.append(dict(epoch=ep,loss=loss,aug_acc=acc,seconds=time.time()-begin))
        if ep%4==0 or ep==1:print(history[-1],flush=True)
    net=net.eval().cpu()
    torch.save(net.state_dict(),OUT/'digits.pt')
    dummy=torch.rand(12,1,40,40)
    torch.onnx.export(net,dummy,OUT/'digits.onnx',opset_version=14,input_names=['led'],output_names=['logits'],dynamic_axes={'led':{0:'n'},'logits':{0:'n'}})
    import onnxruntime as ort,onnx
    onnx.checker.check_model(str(OUT/'digits.onnx'))
    sess=ort.InferenceSession(str(OUT/'digits.onnx'),providers=['CPUExecutionProvider'])
    delta=float(abs(net(dummy).detach().numpy()-sess.run(None,{'led':dummy.numpy()})[0]).max())
    assert delta<.0003
    info=dict(classes=['1','3','4','7','background'],samples=np.bincount(y).tolist(),gpu=torch.cuda.get_device_name(0),seed=301,onnx_error=delta,params=sum(p.numel() for p in net.parameters()),history=history)
    (OUT/'training.json').write_text(json.dumps(info,indent=1))
    print('export',delta,info['params'],flush=True)
