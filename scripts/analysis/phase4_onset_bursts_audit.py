"""Independent reconstruction of the optical request and right onset in millimetres."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_optical_bursts_v5 as trial
import phase4_metered_bursts_audit as earlier
import phase4_optical_bursts_audit as audit
from phase4_metered_bursts_audit import HOME,read,sha,check,score


def sequence(pred,mode,error):
    check(mode=='independent' and error=='nominal' and pred['authority'] is False,'wrong source')
    left,right = pred['mm']
    q = read(trial.SPEC)['selected']
    check(q in ('uniform','ramp'),'unexpected profile')
    # Reconstruct the two endpoints directly from the image estimates.
    weights = [1.]*12 if q=='uniform' else [1.,2.,3.,4.]+[5.]*8
    first = right/3.
    ticks,_,_ = earlier.timing(False)
    path = [(ticks[1]+2*j,left/30.,first*v/sum(weights)) for j,v in enumerate(weights)]
    path.extend((ticks[2]+2*j,(.6*left-.3)/12.,(right-.4-first)/12.) for j in range(12))
    path.extend((ticks[3]+2*j,.3/9.,.3/9.) for j in range(9))
    values = np.array(path)[:,1:]
    check(values.shape==(33,2) and np.isfinite(values).all() and (values>0.).all()
          and (values<=.05+1.e-15).all() and max(pred['moves'][mode])<=1.5 and
          np.allclose(values.sum(0),pred['moves'][mode],rtol=0.,atol=1.e-12),'incorrect travel')
    return path


def compare(n,raw,batch,files):
    row = earlier.compare(n,raw,batch,files)
    if not row['verified']:
        return row
    previous = trial.previous
    prior = read(HOME/previous.ID/'audit/scores.json')[n]
    old = previous.OUT/n/'support.npz'
    current = trial.OUT/n/'support.npz'
    check(sha(old)==read(HOME/previous.ID/'lock.json')[n+'/support.npz'] and
          sha(current)==files[n+'/support.npz'],'unbound comparison')
    with np.load(old,allow_pickle=False) as b,np.load(current,allow_pickle=False) as a:
        same = all(np.array_equal(a[k][:415],b[k][:415]) for k in ('tcp','nodes'))
        if raw['bursts']:
            check(not np.array_equal(a['tcp'][415,1],b['tcp'][415,1]),'unchanged right onset')
    prior_raw = prior['observation']
    record = read(trial.OUT/n/'result.json')
    trace = record['monitor'][414:]
    for label,items in (('first',trace[:26]),('total',trace)):
        active = [set(c['node'] for c in r['contacts']['psm3']) for r in items]
        row[label+'_right'] = dict(peak_mm=max(r['health']['psm3']['drift_mm'] for r in items),
            losses=len(active[0]-set.intersection(*active)),end=len(items)+414)
    row.update(previous_full_match=row['paired'],matched=same,paired=same and
               raw['images'][:7]==prior_raw['images'][:7] and raw['first']==prior_raw['first'],
               comparison_steps=415)
    check(row['paired'],'unmatched first grant')
    return row


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply live or optical seal')
    with (patch.multiple(earlier,trial=trial,sequence=sequence),
          patch.multiple(audit,trial=trial,REPORT=trial.REPORT,task=trial.task,
                         readout=earlier.readout,compare=compare,summarize=earlier.summarize)):
        (audit.predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
