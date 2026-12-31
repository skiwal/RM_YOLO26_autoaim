"""Verify the archived measurements without videos, a compiler or a GPU."""
import csv
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results'
MODES=('A0','A1','A2','A2QG','A2QGS')

def check(condition,detail):
    if not condition:raise ValueError(detail)

def rows(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def verify_files():
    paths=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    for file,reference in paths.items():
        content=(ROOT/file).read_bytes()
        if Path(file).suffix in ('.csv','.json'):content=content.replace(b'\r\n',b'\n')
        check(hashlib.sha256(content).hexdigest()==reference,file)
    # Preserve the exact Windows byte digests emitted during the original replays.
    for report in ('plates_replay.json','forecast_replay.json'):
        for file,digest in json.loads((DATA/report).read_text(encoding='utf8'))['manifests'].items():
            body=(ROOT/'tests'/file).read_bytes().replace(b'\r\n',b'\n')
            check(hashlib.sha256(body.replace(b'\n',b'\r\n')).hexdigest()==digest,report)
    print('SHA256:',len(paths),'files')

def counts():
    meta=json.loads((ROOT/'tests/videos.json').read_text(encoding='utf8'))
    groups=meta['groups']
    sizes={v['clip']:v['frames'] for v in meta['videos']}
    seen=Counter()
    stats=defaultdict(Counter)
    for r in rows('frame_diff'):
        c=r['clip']
        check(seen[c]==int(r['frame']),(c,r['frame']))
        seen[c]+=1
        for v in MODES:
            a=stats[c,v]
            a['frames']+=1
            n=int(r[v+'_n'])
            a['reported']+=n
            a['empty']+=int(n==0)
            a['multiple']+=int(r[v+'_multi'])
            for key in ('hit','wrong','changed','box_change','id_change'):
                a[key]+=int(r[v+'_'+key])
    check(seen==Counter({c:sizes[c] for c in groups['all16']}),'clip set')
    for r in rows('clips'):
        for k,n in stats[r['clip'],r['version']].items():
            check(int(r[k])==n,(r,k))
    for r in rows('overall'):
        a=Counter()
        for c in groups[r['group']]:a.update(stats[c,r['version']])
        check(all(int(r[k])==n for k,n in a.items()),r)
        check(abs(a['hit']/a['frames']-float(r['rate']))<=5.1e-9,r)
    release=list(rows('release'))
    for v in ('A2QG','A2QGS'):
        group=[r for r in release if r['mode']==v and r['clip']!='ALL']
        check(len(group)==16 and {r['clip'] for r in group}==set(seen),v)
        for r in group:
            check(all(int(r[k])==stats[r['clip'],v][k] for k in ('frames','hit','wrong','empty')),r)
            check(all(int(r[k])==0 for k in ('ids_changed','corners_changed','association_changed')),r)
        total=next(r for r in release if r['mode']==v and r['clip']=='ALL')
        for k in ('frames','hit','wrong','empty','predictions','scores_changed'):
            check(sum(int(r[k]) for r in group)==int(total[k]),k)
        print(v,total['hit'],'/',total['frames'],'wrong',total['wrong'],'empty',total['empty'])

def plates():
    detail=list(rows('plate_detail'))
    hits={}
    for r in rows('plates'):
        v=r['version']
        entries=[p for p in detail if p['version']==v]
        selected={(p['clip'],p['frame'],p['board']) for p in entries if int(p['hit'])}
        hits[v]=selected
        check(len(entries)==int(r['gt'])==76 and len(selected)==int(r['correct']),v)
        check(int(r['new_vs_A0'])==len(selected-hits['A0']) and int(r['lost_vs_A0'])==len(hits['A0']-selected),v)
        check(int(r['outputs'])==len(selected)+int(r['unmatched'])+int(r['misread']),r)
        narrow=[p for p in entries if int(p['narrow'])]
        check(len(narrow)==int(r['narrow']) and sum(int(p['hit']) for p in narrow)==int(r['narrow_hit']),v)
        if v=='A2QGS':print('Boards:',len(selected),'/',len(entries),'outputs:',r['outputs'])

def forecasts():
    data=defaultdict(list)
    for r in rows('forecast_pairs'):
        check(int(r['end'])-int(r['start'])==6,r)
        data[r['version'],'all'].append(r)
        if int(r['emerging']):data[r['version'],'emerging'].append(r)
    for r in rows('forecast'):
        v,g=r['version'],r['group']
        part=data[v,g]
        values=[float(p['forecast_px']) for p in part if int(p['common'])]
        check(len(part)==int(r['pairs']) and len(values)==int(r['common']),r)
        q=np.percentile(values,[50,95])
        check(np.allclose(q,[float(r['median_px']),float(r['p95_px'])],atol=5.1e-6,rtol=0),r)
        if v=='A2QGS':print('Forecast:',g,len(values),q)

def latency():
    stamps=defaultdict(list)
    for r in rows('samples'):
        stamps[r['version']].append(float(r['wall']))
    for r in rows('latency'):
        v=r['version']
        a=stamps[v]
        check(len(a)==int(r['n'])==3600,v)
        q=np.percentile(a,[50,95,99])
        check(np.allclose(q,[float(r[k]) for k in ('p50_ms','p95_ms','p99_ms')],atol=1.1e-6,rtol=0),v)
        if v in ('reference','A2QG','A2QGS'):print('Wall time (ms):',v,q)

if __name__=='__main__':
    verify_files()
    counts()
    plates()
    forecasts()
    latency()
    print('Archived results OK')
