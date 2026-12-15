"""Counterfactual error of a frozen stage estimate during an actual closed return."""
import argparse
from pathlib import Path

import numpy as np

import phase4_sag_transfer as transfer
from phase4_sag_transfer import check,sag,read,require,sha,write,entry,readers

ID = 'phase4_sag_delay_v1'
HOME = entry.ROOT/'validation/task'/ID
SPEC = entry.ROOT/'config/learn'/(ID+'.json')
PIN = '985fa7742a1d487cd2517941c762aa2e6312308079c905962793e3c204cc023f'


def window(track,tcp,start):
    """Uninterrupted stationary support throughout the actual return to ready."""
    require(len(track)==len(tcp)==start+16 and start>=0,'wrong support window')
    interval = track[start:]
    require(interval[0]['phase']=='entry_level_8' and all(p['phase']=='ready' for p in interval[1:])
            and all(p['closures']==0 for p in interval),'missing closed hold')
    t = np.array([p['time_s'] for p in interval])
    require(np.allclose(t-t[0],.05*np.arange(16),atol=1.e-8,rtol=0.),'time discontinuity')
    delta = 1000.*(tcp[start:,:,:,3]-tcp[start,:,:,3])
    peak = float(np.linalg.norm(delta,axis=2).max())
    require(peak<=.020,'supports moved')
    return peak


def audit(targets_mm,frame,stage_mm):
    targets = sag.projection.array(targets_mm,(16,3))
    basis = sag.projection.orthogonal(frame)
    shift = targets-targets[0]
    travel = np.linalg.norm(shift,axis=1)
    local = shift@basis.T
    data = dict(movement_mm=travel.tolist(),local_mm=local.tolist(),max_move_mm=float(travel.max()),
                final_move_mm=float(travel[-1]),passed=False)
    if stage_mm is None:
        return dict(data,issue='missing stage')
    errors = np.linalg.norm(targets-sag.projection.array(stage_mm,(3,)),axis=1)
    bad = np.flatnonzero(errors>=.05)
    return dict(data,errors_mm=errors.tolist(),initial_mm=float(errors[0]),final_mm=float(errors[-1]),
                worst_mm=float(errors.max()),first_violation_tick=int(bad[0]) if bad.size else None,
                passed=not bool(bad.size))


def sample(row,position,slot):
    frame,log,nodes,levels,stats = sag.mechanical()
    folder = sag.FOLDER
    result = read(folder/'result.json')
    key = log['stops'][-1]['key']
    start = log['stops'][-1]['step']
    require(slot==sag.SLOT and key=='008_work' and row['key']==key and log['stops'][-1]['down_um']==0
            and row['sha256']==position['sha256']==log['captures'][key]['sha256']
            and row['compatible']==position['compatible'] and row['slot']==slot
            and result['tracking'][start]['time_s']==log['captures'][key]['stamp']
            and all(abs(d)<=.02 for d in levels[-1].values()),'different reference')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        drift = window(result['tracking'],f['tcp'],start)
    targets = 500.*(nodes[start:,2,11]+nodes[start:,3,12])-3.10*frame[1]
    stage = None
    if position['compatible']:
        q = sag.projection.array(position['optical']['q'],(6,))
        stage = 1000.*sag.reach.constants()[0].pose(q)[:,3]
    report = audit(targets,frame,stage)
    if stage is not None:
        require(abs(row['stage']['error_mm']-report['initial_mm'])<1.e-9,'initial error changed')
    return dict(report,slot=slot,sha256=row['sha256'],start=start,steps=stats['steps'],
                support_delta_mm=drift,original_ok=row['ok'],passed=bool(row['ok'] and report['passed']))


def score(pin):
    cfg = read(SPEC)
    require(sha(SPEC)==PIN and cfg['id']==ID and not HOME.exists() and
            cfg['transfer']==sha(transfer.SPEC)==transfer.run.PIN,'wrong timing study')
    old = check.HOME/'summary.json'
    fresh = transfer.HOME/'estimates/summary.json'
    require(sha(old)==cfg['source'] and sha(fresh)==pin and read(fresh)['prior']==cfg['source']
            and read(old)['passed'] and not read(fresh)['online'],'unsealed comparison')
    for path in (old,fresh):
        require(sha(path.parent/'scores.json')==read(path)['scores'],'changed scores')
    first = read(old.parent/'scores.json')['rows'][8]
    second = read(fresh.parent/'scores.json')['rows'][-1]
    check.verify(read(old)['lock'])
    prediction = read(check.OUT/'bend_view_5.json')[cfg['key']]
    rows = [sample(first,prediction,cfg['slots'][0])]
    with transfer.layout():
        data = read(fresh)
        require(readers.verify(transfer.ESTIMATES,data['lock'])==dict(optical=data['optical'])
                and readers.verify(transfer.LIGHT,data['optical'])==transfer.setup(data['capture']),
                'unbound second estimate')
        estimate = read(transfer.ESTIMATES/'view_7.json')[cfg['key']]['assisted']
        rows.append(sample(second,estimate,cfg['slots'][1]))
    require(len({r['sha256'] for r in rows})==2 and sha(fresh)==pin and sha(old)==cfg['source'],
            'substituted sample')
    HOME.mkdir(exist_ok=False)
    write(HOME/'timing.json',dict(rows=rows))
    passed = all(r['passed'] for r in rows)
    report = dict(plan=PIN,program=sha(Path(__file__)),first=cfg['source'],second=pin,
                  timing=sha(HOME/'timing.json'),passed=passed,retrospective=True,online=False,
                  closure_authority=False,qualification=False,new_families=0)
    write(HOME/'summary.json',report)
    print('timing',sha(HOME/'summary.json'),passed,flush=True)
    for row in rows:
        print({k:v for k,v in row.items() if not isinstance(v,list)},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    score(parser.parse_args().pin)
