"""Paired step-level regression and timing. No video, inference or annotation work is timed."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from armor.orbit import Orbit,camera
from armor.fast import FastOrbit

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def get_windows():
    fixtures=json.loads(gzip.decompress((HERE/'recorded.json.gz').read_bytes()))
    assert len(fixtures)==8 and all(len(w['data'])==450 for w in fixtures)
    return fixtures

def maxabs(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))

def xyerr(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b),axis=-1).max())

def cmp(a,b):
    fields=('state','raw_velocity','velocity','fit','corner','future','future_axis')
    diff={f:0. for f in fields}
    if a is None or b is None:
        assert a is b
        return diff
    assert a.keys()==b.keys()
    for k in ('epoch','key','age','gap','obs','conf'):
        assert a[k]==b[k],(k,a[k],b[k])
    assert list(a['obs'])==list(b['obs'])
    for k in ('state','raw_velocity','velocity'):
        diff[k]=maxabs(a[k],b[k])
    for k in ('fit','future'):
        assert (a[k] is None)==(b[k] is None)
    if a['fit'] is not None:diff['fit']=abs(a['fit']-b['fit'])
    diff['corner']=xyerr(a['q'],b['q'])
    if a['future'] is not None:
        diff['future']=xyerr(a['future'],b['future'])
        diff['future_axis']=maxabs(a['future'],b['future'])
    assert all(math.isfinite(v) for v in diff.values())
    return diff

def regression(fixtures):
    frames=[];pairs=[]
    for w in fixtures:
        name=w['clip'];scene=int(name[0])
        traces=[]
        for cls in (Orbit, FastOrbit):
            tr=cls(camera(scene))
            traces.append([tr.step(p,1/60) for p in w['data']])
        ref,fast=traces
        for i,(a,b) in enumerate(zip(ref,fast)):
            d=cmp(a,b)
            slots=lambda r:'' if not r else ''.join('ABCD'[int(k)] for k in r['obs'])
            frames.append(dict(clip=name,frame=i,modeled=int(a is not None),epoch=a['epoch'] if a else '',
                               reference_slots=slots(a),native_slots=slots(b),same_observations=int(not a or a['obs']==b['obs']),
                               predicts=int(bool(a and a['future'] is not None)),**d))
            if i+6>=len(ref) or a is None or a['future'] is None:continue
            end=ref[i+6]
            if not end or end['epoch']!=a['epoch']:continue
            for slot,q in end['obs'].items():
                k=int(slot); t=np.mean(q,axis=0)
                e0=xyerr(t,a['future'][k]);e1=xyerr(t,b['future'][k])
                pairs.append(dict(clip=name,start=i,end=i+6,slot='ABCD'[k],start_seen=int(slot in a['obs']),
                                  reference_px=e0,native_px=e1,abs_delta_px=abs(e0-e1)))
    return frames,pairs

def aux(fixtures):
    # The unmodified windows contain no resets. Exercise them separately.
    rows=fixtures[0]['data']
    first=rows[0]
    assert first
    wrong=[[int((p[0]+1)%8),*p[1:]] for p in first]
    invalid=[[first[0][0],.95,*([12.]*8)]]
    tests=[
        ('120Hz',[(p,1/120) for p in rows]),
        ('alternating_dt',[(p,(1/60)*(.89 if i%2 else 1.11)) for i,p in enumerate(rows)]),
        ('gaps_and_reset',[(p,1/60) for p in rows[:34]+[[],[],invalid,wrong]+rows[38:80]+[[]]*12+rows[92:120]]),
        ('many_candidates',[(first*6,1/60) for _ in range(35)]),
        ('no_observations',[(p,1/60) for p in [[],invalid,[],invalid]]),
    ]
    results=[]
    for name,steps in tests:
        r,c=Orbit(camera(2)),FastOrbit(camera(2))
        errors=[];epochs=[];seen=0
        for p,dt in steps:
            a,b=r.step(p,dt),c.step(p,dt)
            d=cmp(a,b)
            errors.append(d['future'])
            if a:
                epochs.append(a['epoch'])
                seen+=bool(a['obs'])
        if name=='gaps_and_reset':assert len(set(epochs))==2 and seen<len(epochs)<len(steps)
        results.append(dict(test=name,frames=len(steps),observed=seen,modeled=len(epochs),epochs=len(set(epochs)),
                            max_future_px=max(errors)))
        r.clear();c.clear()
        cmp(r.step(first,1/60),c.step(first,1/60))
    for cl in (Orbit,FastOrbit):
        obj=cl(camera(2))
        for dt in (float('nan'),0.,-.05,.21):
            try:obj.step(first,dt)
            except ValueError:continue
            raise AssertionError('invalid dt accepted')
    return results

def timing(fixtures,reps):
    # Preload shared library and warm both paths outside the measured series.
    for cl in (Orbit,FastOrbit):
        obj=cl(camera(2))
        for p in fixtures[0]['data'][:150]:obj.step(p,1/60)
    measurements=[]
    for rep in range(reps):
        for iw,w in enumerate(fixtures):
            impls=[Orbit,FastOrbit]
            if (rep+iw)%2:impls.reverse()
            for cl in impls:
                obj=cl(camera(w['clip'][0]))
                records=[]
                read_ns=time.perf_counter_ns
                for i,p in enumerate(w['data']):
                    start=read_ns()
                    a=obj.step(p,1/60)
                    end=read_ns()
                    records.append((end-start)*.001)
                    del a
                measurements.append((rep,w['clip'],cl.__name__,records))
    summary=[]
    for which in ('ALL',*[w['clip'] for w in fixtures]):
        for cl in ('Orbit','FastOrbit'):
            subsets=[values for _,clip,k,values in measurements if k==cl and (which=='ALL' or clip==which)]
            v=np.concatenate(subsets)
            p=np.percentile(v,[50,95,99])
            summary.append(dict(clip=which,method=cl,n=len(v),p50_us=p[0],p95_us=p[1],p99_us=p[2],
                                mean_us=float(v.mean()),first_step_mean_us=float(np.mean([v[0] for v in subsets]))))
    per_frame=[]
    for w in fixtures:
        cls={k:np.asarray([v for _,clip,name,v in measurements if name==k and clip==w['clip']]) for k in ('Orbit','FastOrbit')}
        for i,(a,b) in enumerate(zip(np.median(cls['Orbit'],axis=0),np.median(cls['FastOrbit'],axis=0))):
            per_frame.append((w['clip'],i,a,b))
    return summary,per_frame

def scores(pairs):
    result=[]
    for group in ('all','seen','unseen'):
        filtered=[p for p in pairs if group=='all' or p['start_seen']==int(group=='seen')]
        for method in ('reference','native'):
            a=np.array([p[method+'_px'] for p in filtered])
            result.append(dict(group=group,method=method,count=len(a),median_px=float(np.median(a)),
                               p95_px=float(np.percentile(a,95)),mean_px=float(np.mean(a))))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reps',type=int,default=5)
    parser.add_argument('--out',type=Path,default=ROOT/'work'/'geometry')
    args=parser.parse_args()
    if args.reps<1:parser.error('Positive repetitions required')
    if not __debug__:parser.error('Run without -O to enable regression checks')
    target=args.out
    target.mkdir(parents=True)
    examples=get_windows()
    frames,pairs=regression(examples)
    comparisons=scores(pairs)
    drift={k:max(r[k] for r in frames) for k in ('state','raw_velocity','velocity','fit','corner','future','future_axis')}
    print('max drift',drift,flush=True)
    print('forecast',comparisons,flush=True)
    checks=aux(examples)
    print('extra checks',checks,flush=True)
    assert len(frames)==3600 and len(pairs)==5513 and sum(p['start_seen']==0 for p in pairs)==517
    assert max(drift.values())<1.e-4 and max(t['max_future_px'] for t in checks)<1.e-4
    summary,byframe=timing(examples,args.reps)
    for f,(clip,i,p,n) in zip(frames,byframe):
        assert f['clip']==clip and f['frame']==i
        f.update(ref_p50_us=round(float(p),4),native_p50_us=round(float(n),4))
    for f,items in [('frame_comparison',frames),('pairs',pairs),('forecast',comparisons),('edge_checks',checks),('timing',summary)]:
        write(target/(f+'.csv'),items)
    dll='orbit_cpu.dll' if os.name=='nt' else 'liborbit_cpu.so'
    report=dict(platform=platform.platform(),architecture=platform.machine(),python=platform.python_version(),
                numpy=np.__version__,repeats=args.reps,step_s=1/60,source='recorded.json.gz' ,
                inputs=[{k:v for k,v in w.items() if k!='data'} for w in examples],
                sha256={f:checksum(ROOT/f) for f in ['armor/native/orbit_cpu.cpp','armor/fast.py','tests/test_geometry.py','tests/recorded.json.gz','armor/native/'+dll,'armor/orbit.py']},
                frames=len(frames),modeled=sum(f['modeled'] for f in frames),same_obs=sum(f['same_observations'] for f in frames),
                with_future=sum(f['predicts'] for f in frames),drift=drift,pair_drift=max(p['abs_delta_px'] for p in pairs),
                speedup_p50=summary[0]['p50_us']/summary[1]['p50_us'])
    (target/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('timing',summary[:2],report['speedup_p50'],flush=True)

if __name__=='__main__':main()
