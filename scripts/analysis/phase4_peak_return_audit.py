"""Audit the fixed two-tick taper with no new permissions for visual readers."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_peak_return as trial
import phase4_bank_stress_audit as stress
from phase4_bank_stress_audit import prior,HOME,read,sha,check,HD_TICKS,SLOTS

PARENT = 'phase4_bank_stress_v1'
PIN = 'f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921'
PEAK_MM = (.0375,.075,.1,.125,.1375,.15,.15,.15,.125,.1,.075,.05,.025,0.)


def setup(exp,pin):
    with patch.object(stress,'trial',trial):
        return dict(stress.setup(exp,pin),return_program=sha(Path(__file__)),stress_parent=PIN,
                    expected_left_mm=list(PEAK_MM))


def predict(exp,pin):
    with patch.multiple(prior,setup=setup,trial=trial):
        prior.predict(exp,pin)


def earlier():
    p = HOME/PARENT/'field'
    check(sha(p/'summary.json')==PIN and sha(p/'scores.json')==read(p/'summary.json')['scores']
          and sha(p.parent/'lock.json')==read(p/'summary.json')['physical'],'unsealed baseline')
    return read(p/'scores.json')


def history():
    old = stress.previous()
    for r in earlier().values():
        old.update(b['history'] for b in r['field']['bank'])
    return old


def commands(rec,order):
    events = rec['events']
    check(tuple(order)==trial.ORDER and len(events)<=14 and (not rec['complete'] or len(events)==14),
          'changed number of targets')
    for i,x in enumerate(events):
        check(x['index']==0 and x['start']==354+2*i and
              np.allclose(x['target_m'],[.001*PEAK_MM[i],0.],rtol=0.,atol=1.e-15),
              'unexpected peak schedule')
    return dict(attempted=len(events),readbacks=sum(x['readback'] for x in events))


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    with patch.multiple(stress,trial=trial,verify_path=commands):
        f = stress.field(exp,d,r,observed,files,folder,nodes,tcp,u)
    # Compare the actual study that first lost a contact, in addition to the original P1 baseline.
    source = exp.parent_run.OUT
    check(sha(source/'lock.json')==sha(HOME/PARENT/'lock.json'),'changed comparison data')
    digest = read(source/'lock.json')
    key = folder.name+'/'
    for k in ('support.npz','result.json'):
        check(sha(source/(key+k))==digest[key+k],'unbound comparison')
    old = read(source/(key+'result.json'))
    with np.load(source/(key+'support.npz'),allow_pickle=False) as z:
        same = np.array_equal(z['nodes'][:354],nodes[:354]) and np.array_equal(z['tcp'][:354],tcp[:354])
    f['stress_prefix'] = dict(physical=bool(same and all(r[k][:354]==old[k][:354] for k in ('monitor','tracking'))),
        optics=all(files[key+k+'.npz']==digest[key+k+'.npz'] for k in (*trial.KEYS[:2],trial.HD_KEYS[0])))
    expected = np.array([0.,*np.repeat(PEAK_MM,2),0.])
    check(len(f['deep_trace'])<=len(expected),'excessive horizon')
    for i,x in enumerate(f['deep_trace']):
        xyz = tcp[352,:,:,3].copy()
        xyz[0] -= .001*expected[i]*u
        x['error_mm'] = (1000.*np.linalg.norm(tcp[i+353,:,:,3]-xyz,axis=1)).tolist()
    return f


def outcome(row,source):
    f = row['field']
    path = f['deep_trace']
    c = stress.check_contacts(path,row['error'],row['support']['tracked'],row['support']['steps'])
    a = source['field']
    before = a['deep_trace'][0]
    check(path and {k:path[0][k] for k in before}==before and f['ids'][:2]==a['ids'][:2]
          and f['bank'][0]['history']==a['bank'][0]['history'] and f['matched_hd']
          and f['stress_prefix']==dict(physical=True,optics=True),'unmatched origin')
    loss = {}
    for arm in ('psm1','psm3'):
        original = set(before[arm]['depths'])
        loss[arm] = sorted(int(v) for v in original if any(v not in x[arm]['depths'] for x in path))
    err = np.array([v['error_mm'] for v in path])
    goal = np.array([0.,*np.repeat(PEAK_MM,2),0.])[:len(path)]
    actual = np.array([v['outward_mm'] for v in path])
    check(err.shape==actual.shape==(len(path),2) and np.isfinite(err).all() and (err>=0.).all()
          and np.all(np.abs(actual-np.column_stack((goal,goal*0)))<=err+1.e-9),'inconsistent readback')
    if row['verified']:
        check(f['motion']['holds']==[7,8] and f['path']==dict(attempted=14,readbacks=14)
              and len(path)==30 and [v['tick'] for v in f['bank']]==list(HD_TICKS),
              'missing peak, hold or final exposure')
    return dict(contact=c,loss=loss,worst_mm=err.max(0).tolist(),end_mm=actual[-1].tolist(),
        peak_mm=float(actual[:,0].max()),deep_min=[min(len(v[k]['deep']) for v in path) for k in prior.ARMS],
        intact=bool(row['verified'] and not loss['psm1'] and err.max()<=.01))


def summarize(rows):
    with patch.multiple(prior,trial=trial,history_with_parent=history):
        report = stress.SUM(rows)
    parent = earlier()
    contact = {n:outcome(r,parent[n]) for n,r in rows.items()}
    groups = {}
    for k,ticks in [('peak',[366]),('partial',[374]),('returned',[382,383]),('after',HD_TICKS[1:])]:
        group = [b for r in rows.values() for b in r['field']['bank'] if b['tick'] in ticks]
        groups[k] = stress.group(group)
    count = sum(v['intact'] for v in contact.values())
    ok = bool(report['reproduced'] and count==4)
    return dict(report,contact=contact,by_phase=groups,retained=count,fixture_passed=ok,
                evaluator=sha(Path(__file__)),control=PIN,autonomous_recoveries=0,full_cuts=0)


def score(exp,pin):
    with patch.multiple(prior,trial=trial,setup=setup,field=field,summarize=summarize):
        prior.score(exp,pin)
