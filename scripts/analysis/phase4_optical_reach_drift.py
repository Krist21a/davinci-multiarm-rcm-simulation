"""Explain all parked errors by exposure interval, after the failed reach study.

Post-hoc only. No change to the original verdict. For all 32 attempts report the
observed material movement between parked WORK, REVIEW, pre-open WORK and
open WORK. Attribute staging error to readback FK, same-shutter metrology,
the two intervening material changes and the numerical solver residual.
Require their vector sum to reproduce the locked error within 1e-8 mm.
"""
import argparse
from pathlib import Path

import numpy as np

import phase4_optical_reach_replay as reach
from phase4_optical_reach_replay import read, require, sha, write, seq, legacy, archive

FAILED = '5bc74ce05cf17eeefeb590036039321af1c0cfba3b7e43ec4e63f49d9c94d77d'
TERMS = ('fk','optical','park_to_review','review_to_stage','solver')
INTERVALS = ('park_to_review','review_to_stage','stage_to_open')


def distance(v):
    return float(np.linalg.norm(v))


def verify_sum(row):
    terms = row['components_mm']
    total = np.array([terms[k] for k in TERMS])
    require(total.shape==(5,3) and np.isfinite(total).all()
            and abs(distance(total.sum(0))-row['error_mm'])<1.e-8,'inconsistent error budget')


def report(rows):
    require([(x['slot'],x['station']) for x in rows]==[(s,i) for s in seq.SLOTS for i in (3,5,7,9)],
            'missing shot')
    values = {k:[] for k in (*TERMS,'stage_to_open','park_to_stage')}
    for row in rows:
        verify_sum(row)
        terms = row['components_mm']
        for k in values:
            v = np.add(terms['park_to_review'],terms['review_to_stage']) if k=='park_to_stage' else terms[k]
            values[k].append(distance(v))
    return {k:dict(maximum=max(v),median=float(np.median(v)),n=len(v)) for k,v in values.items()}


def run(views,prior,out):
    receipt = read(out/'summary.json')
    require(sha(out/'summary.json')==FAILED==sha(reach.HOME/'summary.json')
            and sha(out/'scores.json')==receipt['scores']==sha(reach.HOME/'scores.json')
            and not receipt['passed'] and receipt['groups']['stage']['ok']==31
            and receipt['groups']['advance']['ok']==32,'wrong reach results')
    reach.verify(views,prior,out,receipt['lock'])
    records = read(out/'scores.json')
    model,_,plan = reach.constants()
    rows = []
    for item in read(archive.PROOF/'summary.json')['slots']:
        slot = item['name']
        folder = views/slot
        require(sha(folder/'run.json')==item['run_sha256'] and sha(folder/'result.json')==item['result_sha256']
                and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],'unbound trial')
        log = read(folder/'run.json')
        with np.load(folder/'support.npz',allow_pickle=False) as f:
            u,v = f['u'],f['v']
        basis = reach.projection.orthogonal([u,v,np.cross(u,v)])
        calls = read(prior/(slot+'.json'))
        predictions = read(out/(slot+'.json'))
        for i,station in enumerate(plan['targets']):
            keys = seq.ORDER[5*i:5*i+4]
            states,times,points = [],[],[]
            for j,key in enumerate(keys):
                capture = log['aux'] if key.startswith('aux/') else log
                times.append(capture['captures'][Path(key).name]['stamp'])
                jaw,_,_,state = legacy.labels(folder,log,key,calls[key]['sha256'])
                if i==j==0:
                    baseline = archive.damage.DamageBaseline(state['edges'])
                require(jaw==('open' if j==3 else 'closed')
                        and archive.damage.exact_endpoint(baseline.score(state['edges']),(0,3,5,7)[i]),
                        'wrong exposure')
                states.append(state)
                nodes = state['nodes']
                points.append(500.*(nodes[station-1,11]+nodes[station,12]))
            require(np.all(np.diff(times)>0.),'reordered shutters')
            pred = predictions[2*i]
            score = records[slot][2*i]
            require(pred['key']==keys[0]==score['key'] and pred['sha256']==calls[keys[0]]['sha256']
                    and np.array_equal(pred['joints'],states[0]['q']),'mixed readbacks')
            tip = 1000.*states[0]['tcp'][:,3]
            origin = model.pose(pred['joints'])
            fk = 1000.*origin[:,3]
            solution = pred['estimate']
            proposed = 1000.*model.pose(solution['q'])[:,3]
            delta = solution['delta_mm']@reach.projection.aligned_basis(model,origin)
            setback = plan['aim_before_diagonal_mm']+plan['max_advance_mm'][i]
            terms = dict(fk=fk-tip,optical=tip+delta-(points[0]-setback*v),solver=proposed-fk-delta)
            # Error contribution is earlier target minus later target, not the motion direction.
            terms.update({k:points[j]-points[j+1] for j,k in enumerate(INTERVALS)})
            rows.append(dict(slot=slot,station=station,keys=keys,interval_s=np.diff(times).tolist(),
                             components_mm={k:(basis@x).tolist() for k,x in terms.items()},
                             error_mm=score['error_mm'],ok=score['ok']))
    result = dict(parent=FAILED,code=sha(Path(__file__)),rows=rows,magnitude_mm=report(rows),
                  posthoc=True,online=False,qualification=False,closure_authority=False)
    write(out/'drift.json',result)
    print('drift',sha(out/'drift.json'),len(rows))
    for k,s in result['magnitude_mm'].items():
        print(k,s['median'],s['maximum'])
    for row in rows:
        if not row['ok']:
            print(row['slot'],row['station'],row['interval_s'])
            print({k:round(distance(v),7) for k,v in row['components_mm'].items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('views','prior','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    run(args.views,args.prior,args.out)
