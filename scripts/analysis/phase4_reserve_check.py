"""Verify the terminal reserve with no changes to the independent contact grader."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_reserve_probe as live
from run_phase4_reserve_probe import old,check,sha,read,reserve

pilot = old.physical


def motion(d,expected,fk):
    check(sha(d/'result.json')==expected,'unverified motion')
    r = read(d/'result.json')
    check(sha(d/'support.npz')==r['support_sha256'] and sha(d/'run.json')==r['run_sha256'],
          'record drift')
    with np.load(d/'support.npz',allow_pickle=False) as z:
        g,v = z['nodes'],z['v']
    check(g.shape==(672,14,24,3) and r['protocol']['max_advance_mm'][2]==2.
          and r['protocol']['aim_before_diagonal_mm']==.1,'wrong geometry')
    report,start,points = reserve.reconstruct(g[444:478],v)
    trace = r['tracking']
    check([o['steps'] for o in r['proposals']]==list(range(447,474,2))
          and np.allclose(points,[o['goal'] for o in r['proposals']],atol=1e-12,rtol=0)
          and all(t['closures']==2 for t in trace[444:478]) and trace[478]['closures']==3,
          'timed samples do not match')
    q0,q1 = (np.array(r['moves'][j]['q']) for j in (9,10))
    final = np.array(points[-1])
    norm = np.linalg.norm
    f = r['refresh']
    check(norm(start-r['reserve_start'])<1e-12 and norm(start+.00190*v-f['original'])<1e-12
          and norm(final-f['corrected'])<1e-12 and norm(fk.pose(q0)[:,3]-start)<=1e-6
          and norm(fk.pose(q1)[:,3]-final)<=1e-6 and len(f['samples'])==3
          and r['third_advance']==dict(before=473,q=q1.tolist(),ticks=5),'incorrect reserved approach')
    for row,i in zip(f['samples'],(462,467,472),strict=True):
        check(row['steps']==i+1 and row['stamp']==trace[i]['time_s']
              and row['q']==f['samples'][0]['q'] and np.allclose(row['q'],q0,atol=1e-6,rtol=0),
              'open hold mismatch')
    shot = read(d/'run.json')['captures']['006_work']
    with np.load(d/'scoring/006_work.npz',allow_pickle=False) as z:
        tip = z['tcp'][:,3]
        check(np.allclose(z['q'],q1,atol=1e-6,rtol=0),'wrong advance')
    material = .5*(g[477,6,11]+g[477,7,12])-.0001*v
    check(shot['stamp']==trace[477]['time_s'] and norm(tip-final)<.00005 and norm(tip-material)<.00005,
          'expired actual tip')
    return dict(report,tip_error_um=float(norm(tip-material)*1e6))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    for opt in ('root','out','build','height'):
        p.add_argument('--'+opt,type=Path,required=True)
    a = p.parse_args()
    check(read(a.root/'plan.json')==live.register(a.build,a.height),'reserve source drift')
    with patch.multiple(pilot,fixture=live,inspect_motion=motion):
        if a.stage=='predict':
            pilot.predict(a.root,a.out)
        else:
            pilot.score(a.root,a.out,a.build,a.height)
