"""Replay the fixture offset, blade command and residual from the monitored steps."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import phase4_load_check as parent
from phase4_load_check import score,base,check,lock,ROOT
import run_phase4_open_refresh as live

previous = parent.registration


def registration():
    reg = previous()
    reg['sources'][Path(__file__).relative_to(ROOT).as_posix()] = base.sha256(Path(__file__))
    reg['open_refresh'] = base.load(live.SPEC)
    return reg


def check_stroke(d,expected,model):
    check(base.sha256(d/'result.json')==expected,'unverified trajectory')
    report = base.load(d/'result.json')
    check(base.sha256(d/'support.npz')==report['support_sha256'],'support changed')
    with np.load(d/'support.npz',allow_pickle=False) as z:
        v,g = z['v'],z['nodes']
    controls = report['protocol']
    check(g.shape==(672,14,24,3) and controls['targets']==[3,5,7,9] and
          controls['max_advance_mm'][2]==2 and controls['aim_before_diagonal_mm']==.1,'fixture drift')
    first,opened,closed = .5*(g[[444,462,477],6,11]+g[[444,462,477],7,12])-.0001*v
    p = first-.002*v
    shift = opened-first
    proposal = first+shift/max(1.,float(np.linalg.norm(shift))/.0000125)
    new = p+(proposal-p)/max(1.,float(np.linalg.norm(proposal-p))/.002)
    record = report['refresh']
    check(np.allclose([first,opened,new],[record[k] for k in ('original','opened','corrected')],
                      atol=1e-12,rtol=0),'fixture did not use declared samples')
    approach,aim = [model.pose(np.asarray(report['moves'][k]['q']))[:,3] for k in (9,10)]
    run = base.load(d/'run.json')
    check(run['captures']['006_work']['stamp']==report['tracking'][477]['time_s'] and
          report['tracking'][477]['closures']==2 and report['tracking'][478]['closures']==3,
          'third closure skew')
    with np.load(d/'scoring/006_work.npz',allow_pickle=False) as z:
        measured = z['tcp'][:,3]
    norms = np.linalg.norm
    adj,step,residual,pre = norms(new-first),norms(new-p),norms(new-closed),norms(shift)
    check(adj<=.0000125+1e-12 and step<=.002+1e-12 and (new-p)@v>0 and pre<.00005
          and residual<.00005 and norms(measured-new)<.00005
          and max(norms(approach-p),norms(aim-new))<=1e-6
          and np.allclose([adj*1e6,step*1000,pre*1e6],
                          [record['adjust_um'],record['step_mm'],record['drift_um']],atol=1e-8,rtol=0),
          'refresh or pose exceeds limits')
    return dict(original_drift_um=float(1e6*norms(first-closed)),adjust_um=float(1e6*adj),
                step_mm=float(1000*step),residual_um=float(1e6*residual),
                measured_tip_um=float(1e6*norms(measured-new)),pre_um=float(1e6*pre))


def score_all(root,out):
    result = base.load(out/'summary.json')
    fk = score.reference_model()
    checks = {p['name']:check_stroke(root/p['name'],p['result_sha256'],fk)
              for p in result['episodes'] if p['outcome']=='completed'}
    passed = result['passed'] and len(checks)==8
    lock.write(out/'refresh.json',dict(summary=base.sha256(out/'summary.json'),checks=checks,passed=passed))
    print('bounded refresh',passed,len(checks))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('root',type=Path)
    for k in ('build','height','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    with patch.object(parent,'registration',registration),patch.object(parent,'live',live):
        if a.stage=='predict':
            parent.predict(a.root,a.out)
        else:
            parent.inspect(a.root,a.build,a.height,a.out)
            score_all(a.root,a.out)
