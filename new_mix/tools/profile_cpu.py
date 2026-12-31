"""Single-stream CPU timing. JPEG decompression and evaluation never run inside a timed interval."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,sys,json
from pathlib import Path
from evaluate import manifests,frames,write_csv,cv,np
from armor import Analyzer,Pipeline
from armor.pipeline import STAGES
from time import perf_counter_ns
from collections import Counter
import platform,onnxruntime
VERSIONS=['reference','A0','A1scalar','A1','A2','A2Q','A1QG','A2QG','A2QGS']
def stat(values):
    a=np.asarray(values)
    return dict(zip(('p50_ms','p95_ms','p99_ms','mean_ms'),[round(float(x),6) for x in [*np.percentile(a,[50,95,99]),a.mean()]]))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='New output directory')
    parser.add_argument('--ffmpeg',nargs='?',const='ffmpeg')
    parser.add_argument('--smoke',action='store_true',help='30 frames from the first window only')
    args=parser.parse_args()
    args.spec,videos,_=manifests()
    windows=args.spec['windows'][:1] if args.smoke else args.spec['windows']
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    save=lambda name,rows: write_csv(out,name,rows)
    count=30 if args.smoke else 450
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    logs=[];counts={v:Counter() for v in VERSIONS[1:]}
    environment=dict(python=sys.version,platform=platform.platform(),opencv=cv.__version__,numpy=np.__version__,onnxruntime=onnxruntime.__version__,threads=cv.getNumThreads(),warmup=15,frames=count,smoke=args.smoke,decoder='NVDEC' if args.ffmpeg else 'OpenCV')
    for n,w in enumerate(windows):
        clip=w['clip']
        info=videos[clip]
        scene=info['scene']
        # Recreate the quality-96 JPEG inputs before timing. Do not run a decoder in parallel.
        encoded=[]
        for j,im in frames(args,info,start=w['start_seconds'],count=count):
            ok,buf=cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,96])
            if not ok:raise IOError('JPEG encoding failed')
            encoded.append(buf)
        if len(encoded)!=count:raise ValueError('Window length mismatch')
        models={v:(Analyzer(scene) if v=='reference' else Pipeline(scene,v.replace('scalar',''),scalar='scalar' in v)) for v in VERSIONS}
        environment['backend']=models['A1'].backend
        for j in range(15):
            im=cv.imdecode(encoded[j],cv.IMREAD_COLOR)
            for a in models.values():a.step(im,1/60)
        for a in models.values():a.reset()
        for b in range(0,count,30):
            batch=[cv.imdecode(encoded[j],cv.IMREAD_COLOR) for j in range(b,b+30)]
            for j,im in enumerate(batch,b):
                shift=(j+n)%len(VERSIONS)
                result={}
                for v in VERSIONS[shift:]+VERSIONS[:shift]:
                    a=models[v]
                    t=perf_counter_ns()
                    r=a.step(im,1/60)
                    wall=(perf_counter_ns()-t)*1e-6
                    result[v]=r
                    s=dict(clip=clip,frame=j,version=v,wall=round(wall,6),**dict.fromkeys(STAGES,''))
                    if v!='reference':
                        s.update({k:round(a.last_ms[k],6) for k in STAGES})
                        counts[v].update(a.counts)
                    logs.append(s)
                assert result['reference']==result['A0'],(clip,j)
                assert result['A1scalar']==result['A1'],(clip,j)
        print('timed',clip,len(logs),flush=True)
    save('samples.csv',logs)
    (out/'environment.json').write_text(json.dumps(environment,indent=2))
    stages=[];latency=[]
    for v in VERSIONS:
        rows=[r for r in logs if r['version']==v]
        assert len(rows)==len(windows)*count
        for col in ['wall']+([] if v=='reference' else STAGES):
            s=dict(version=v,stage=col,n=len(rows),**stat([r[col] for r in rows]))
            stages.append(s)
            if col=='wall':
                latency.append(s);print(s)
    save('stage_timing.csv',stages);save('latency.csv',latency)
    keys=sorted(set().union(*(c.keys() for c in counts.values()))|{'reject_delta','reject_dark','reject_border','reject_green','reject_quad','reject_texture','reject_size','reject_background','reject_primary','reject_secondary','small_group','fallback'})
    save('rejections.csv',[dict(version=v,frames=len(windows)*count,**{k:c[k] for k in keys}) for v,c in counts.items()])
if __name__=='__main__':main()
