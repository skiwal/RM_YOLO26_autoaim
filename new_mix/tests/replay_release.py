"""End-to-end release regression. Only input pixels and nominal frame intervals reach step()."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from armor import Analyzer, Pipeline, NAMES
from armor.common import pack
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
META=json.loads((ROOT/'tests/videos.json').read_text(encoding='utf8'))
MODES=('A2QG','A2QGS')

def frames(binary,path):
    cmd=[binary,'-nostdin','-loglevel','error','-c:v','hevc_cuvid','-resize','1280x720',
         '-i',str(path),'-map','0:v:0','-an','-vsync','0','-pix_fmt','nv12','-f','rawvideo','pipe:1']
    buf=np.empty((1080,1280),np.uint8)
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,bufsize=1048576) as p:
        try:
            while n:=p.stdout.readinto(buf):
                if n!=buf.nbytes:raise IOError('Incomplete video frame')
                yield cv.cvtColor(buf,cv.COLOR_YUV2BGR_NV12)
            if p.wait():raise IOError('NVDEC failed')
        finally:
            if p.poll() is None:p.terminate()

def one(job):
    row,root,ffmpeg=job
    name=row['clip']
    expected=NAMES.index(row['identity'])
    engines=[Analyzer(row['scene'])]+[Pipeline(row['scene'],v) for v in MODES]
    checks={v:dict(clip=name,mode=v,frames=0,hit=0,wrong=0,empty=0,ids_changed=0,
                   corners_changed=0,scores_changed=0,association_changed=0,predictions=0,
                   max_future_delta_px=0.) for v in MODES}
    for im in frames(ffmpeg,root/row['path']):
        values=[a.step(im,1/row['fps']) for a in engines]
        ref=values[0]
        a=[pack(p) for p in ref['detections']]
        x=ref['model']
        for mode,y in zip(MODES,values[1:],strict=True):
            stats=checks[mode]
            b=[pack(p) for p in y['detections']]
            stats['frames']+=1
            stats['hit']+=int(any(p[0]==expected for p in b))
            stats['wrong']+=sum(p[0]!=expected for p in b)
            stats['empty']+=int(not b)
            for field,key in [('ids_changed',0),('corners_changed',slice(2,None)),('scores_changed',1)]:
                stats[field]+=int([p[key] for p in a]!=[p[key] for p in b])
            z=y['model']
            same=(x is None)==(z is None)
            if x and z:
                same=all(x[k]==z[k] for k in ['age','epoch','key','obs']) and (x['future'] is None)==(z['future'] is None)
                if same and x['future'] is not None:
                    delta=float(np.linalg.norm(np.subtract(x['future'],z['future']),axis=1).max())
                    if not np.isfinite(delta):raise ValueError('Nonfinite prediction')
                    stats['predictions']+=1
                    stats['max_future_delta_px']=max(delta,stats['max_future_delta_px'])
            stats['association_changed']+=int(not same)
    if checks[MODES[0]]['frames']!=row['frames']:raise IOError('Frame count mismatch '+name)
    print('Checked',name,checks[MODES[0]]['frames'],flush=True)
    return list(checks.values())

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--ffmpeg',required=True,help='FFmpeg with HEVC CUVID for the archived pixel convention')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=1)
    args=cli.parse_args()
    if args.out.exists():cli.error('Choose a new CSV path')
    if not 1<=args.workers<=8:cli.error('Choose 1 to 8 workers')
    rows=[r for r in META['videos'] if r['clip'] in META['groups']['all16']]
    if not (args.root/rows[0]['path']).is_file():
        args.root=args.root/META['source']
    for row in rows:
        if not (args.root/row['path']).is_file():cli.error('Missing input '+row['path'])
    jobs=[(r,args.root,args.ffmpeg) for r in sorted(rows,key=lambda x:-x['frames'])]
    with ProcessPoolExecutor(args.workers) as pool:
        data=[r for part in pool.map(one,jobs) for r in part]
    for mode in MODES:
        group=[r for r in data if r['mode']==mode]
        out=dict(clip='ALL',mode=mode)
        for key in list(group[0])[2:]:
            out[key]=(max if key.startswith('max_') else sum)(r[key] for r in group)
        data.append(out)
        print(out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
    for r in data[-len(MODES):]:
        if r['frames']!=40544 or r['hit']!=40475 or r['wrong']!=3 or r['empty']!=69 or any(
            r[k] for k in ('ids_changed','corners_changed','association_changed')):
            raise SystemExit('Release regression differs from archived counts. Inspect the CSV.')
if __name__=='__main__':main()
