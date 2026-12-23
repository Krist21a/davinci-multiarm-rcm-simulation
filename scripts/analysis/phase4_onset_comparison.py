"""Read-only paired terminal diagnostic after the two independent V4/V5 audits."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
from run_phase4_optical_bursts_v5 import DATA,HOME,SLOTS,check,read,sha,ID,previous

PINS = {previous.ID:'2919b7152835222e3ffe215776c51e2130bf94238561910a9427928667092a9e',
        ID:'90e3c24a8266e0232a60c3d1455f0e309668481ad262ddb264fc2926c9fbddb9'}


def matched(x,t,reading):
    if not reading.get('usable'):
        return dict(action=reading['action'],available=False)
    a,b = reading['pair']
    rows = reading['rows']
    check((a,b)==(1,14) and len(rows)>=3 and sorted(set(rows))==rows
          and set(rows)<=set(range(4,8)),'wrong material stations')
    optical = np.subtract(reading['ref_mm'],reading['cur_mm'])
    def length(tick):
        return np.linalg.norm(x[tick-1,rows,a]-x[tick-1,rows,b],axis=1)*1000.
    actual = length(144)-length(t)
    value = float(np.median(optical))
    physical = float(np.median(actual))
    check(len(optical)==len(actual) and np.isfinite(actual).all()
          and abs(value-reading['e_out_mm'])<1.e-10,'inconsistent image span')
    return dict(action=reading['action'],available=True,rows=rows,estimate_mm=value,
                geometric_mm=physical,error_mm=value-physical)


def report(name,pin):
    p = HOME/name
    a = p/'audit'
    summary = read(a/'summary.json')
    check(sha(a/'summary.json')==pin and sha(a/'scores.json')==summary['scores'] and
          sha(a/'lock.json')==summary['lock'] and sha(a/'start.json')==read(a/'lock.json')['start'] and
          sha(p/'lock.json')==read(a/'start.json')['physical']==sha(DATA/name/'lock.json'),
          'wrong evidence')
    lock = read(p/'lock.json')
    results = read(a/'scores.json')
    check(list(results)==list(SLOTS) and all(v['verified'] and v['paired'] for v in results.values()),
          'unmatched slots')
    output = {}
    for n,r in results.items():
        def bound(k):
            f = DATA/name/n/k
            check(sha(f)==lock[n+'/'+k],'changed trajectory')
            return f
        trace = read(bound('result.json'))['monitor'][414:]
        peak,tick = max((q['health']['psm3']['drift_mm'],415+i) for i,q in enumerate(trace))
        active = [set(c['node'] for c in q['contacts']['psm3']) for q in trace]
        losses = len(active[0]-set.intersection(*active))
        if name==ID:
            check(r['total_right']==dict(end=r['steps'],peak_mm=peak,losses=losses),'changed slip')
        obs = r['observation']['observations'][-1]
        with np.load(bound('support.npz'),allow_pickle=False) as raw:
            x = raw['nodes']
            check(len(x)==len(trace)+414==r['steps'],'wrong physical endpoint')
            channels = {k:matched(x,len(x),obs[k]) for k in ('hd','transverse')}
        output[n] = dict(tick=r['steps'],peak_tick=tick,peak_mm=peak,losses=losses,channels=channels)
    return output


if __name__=='__main__':
    print(json.dumps({name:report(name,h) for name,h in PINS.items()},allow_nan=False,indent=2))
