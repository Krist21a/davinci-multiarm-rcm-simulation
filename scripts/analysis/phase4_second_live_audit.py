"""Check axial distances on the two fresh second-position exposures after the live audit."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import run_phase4_visual_resume_v7 as trial
from run_phase4_visual_resume_v7 import stage,SLOTS,HOME,DATA,sha,read,emit,check
from phase4_second_transfer_check import staged

ID = 'phase4_second_live_v1'
OUT = DATA/ID
ARCHIVE = HOME/trial.ID
C = stage.control


def protocol(pin):
    report = read(ARCHIVE/'resume/summary.json')
    check(sha(ARCHIVE/'resume/summary.json')==pin and not report['qualification']
          and report['physical']==sha(trial.OUT/'lock.json')==sha(ARCHIVE/'lock.json')
          and report['scores']==sha(ARCHIVE/'resume/scores.json')
          and report['lock']==sha(trial.OUT/'resume/lock.json'),'unbound trial')
    return dict(trial=trial.ID,summary=pin,physical=report['physical'],slots=SLOTS,
                source=sha(Path(__file__)),reader=sha(Path(stage.__file__)),
                comparison=sha(Path(sys.modules[staged.__module__].__file__)),
        design='Descriptive check of all actual V7 second closed placements, after optical and physical '
               'scores. No new selection or motion. Compare each raw, calibrated wall and face range '
               'with the corresponding post hoc geometric gap at ticks 280 and 281. Report what the '
               'raw veto alone would have said at the same executed position. Record the exact '
               'observed damage and verified completion separately. Missing positions remain missing.')


def measure(slot,files,score,station,model,pred):
    folder = trial.OUT/slot
    for name in ('run.json','support.npz'):
        check(sha(folder/name)==files[slot+'/'+name],'changed trial')
    d = read(folder/'run.json')
    event = next((e for e in score['damage']['events'] if e['target']==5),None)
    result = dict(complete=score['verified'],event=event)
    if not all(d.get(k,{}).get('consumed') for k in C.STAGED):
        check(not event,'unobserved advance')
        return dict(result,shots=[])
    p = d['adjustment']['proposal']['choice']
    reg = p['registration']
    check(reg['mode']==stage.METHOD and reg['sources']==[d[k]['digest'] for k in C.NEAR]
          and abs(np.linalg.norm(reg['correction_mm'])-.5*abs(reg['error_mm']))<1.e-6,'different plan')
    raw = staged(d,station,model,p)
    with np.load(folder/'support.npz',allow_pickle=False) as data:
        nodes,u,v = data['nodes'],data['u'],data['v']
    end = model.pose(np.array(p['hypothetical_q']))
    shots = []
    for i,k in enumerate(C.STAGED):
        row = d[k]
        o = C.reading(d,k,i+2,station,model)
        frame = pred['landmarks'][k]
        check(frame['result']==d['landmarks'][k]['result'] and raw[i]['digest']==row['digest'],
              'changed pixel replay')
        m = stage.measurement(frame,o,station)
        pose = model.pose(o['q'])
        tip,face = stage.dual.corrected(o,m,stage.FIT,pose[:,3])
        mid = nodes[row['steps']-1,3,11:13].mean(0)
        geometry = C.adjustment.orientation(dict(axes=[u,v]),mid,model,pose,end)
        actual = float(1000.*((mid-pose[:,3])@v))
        gap = lambda f,t:float(1000.*((f-t)@o['v']))
        shot = dict(key=k,digest=o['digest'],rays=m['rays'],actual_mm=actual,
                    raw_mm=gap(o['front'],o['tip']),wall_mm=gap(o['front'],tip),face_mm=gap(face,tip),
                    original_allowed=raw[i]['admissible'],valid=bool(geometry['ok']))
        if d['adjustment']['confirmed']:
            proof = d['follow']['proof']['second_surface'][i]
            check(all(shot[a]==proof[a] for a in ('digest','rays','raw_mm','wall_mm','face_mm'))
                  and proof['fit_mm']==stage.FIT,'different range from live motion')
        shots.append(shot)
    return dict(result,shots=shots,confirmed=d['adjustment']['confirmed'],
                shift_mm=.5*reg['error_mm'],travel_mm=p['travel_mm'])


def summarize(rows):
    check(list(rows)==SLOTS,'incomplete batch')
    scores = read(ARCHIVE/'resume/scores.json')
    shots = []
    for name,r in rows.items():
        score = scores[name]
        check(r['complete']==score['verified'] and [e for e in score['damage']['events'] if e['target']==5]
              ==([r['event']] if r['event'] else []),'changed result')
        if r['shots']:
            check([x['key'] for x in r['shots']]==list(C.STAGED) and .2<=r['travel_mm']<=2.
                  and abs(r['shift_mm'])<=.200001 and (not r['event'] or r['confirmed']),'changed position')
            shots.extend(r['shots'])
        else:
            check(not r['event'],'missing readings')
    check(len({s['digest'] for s in shots})==len(shots) and all(s['rays']>=1200 and
          np.isfinite([s[k+'_mm'] for k in ('actual','raw','wall','face')]).all() for s in shots),
          'invalid range or duplicate frame')
    error = {k:float(np.mean([abs(s[k+'_mm']-s['actual_mm']) for s in shots])) if shots else None
             for k in ('raw','wall','face')}
    eligible = [v for v in rows.values() if v['shots']]
    return dict(slots=len(rows),placements=len(eligible),frames=len(shots),mae_mm=error,
                original_ready=sum(all(s['original_allowed'] for s in v['shots']) for v in eligible),
                confirmed=sum(v['confirmed'] for v in eligible),invalid=sum(v['confirmed'] and not all(
                    s['valid'] for s in v['shots']) for v in eligible),
                exact=sum(bool(v['event'] and v['event']['passed']) for v in rows.values()),
                complete=sum(v['complete'] for v in rows.values()),authority=False,qualification=False)


def run(pin):
    plan = protocol(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    files = read(ARCHIVE/'lock.json')
    station = read(ARCHIVE/'registration.json')['station']
    check(files['registration.json']==sha(ARCHIVE/'registration.json'),'different station')
    folder = trial.OUT/'continuation'
    check(sha(folder/'lock.json')==sha(ARCHIVE/'continuation/lock.json') and
          sha(folder/'predictions.json')==read(folder/'lock.json')['predictions'],'changed replay')
    pred = read(folder/'predictions.json')
    scores = read(ARCHIVE/'resume/scores.json')
    model = trial.first.reach.constants()[0]
    rows = {k:measure(k,files,scores[k],station,model,pred[k]) for k in SLOTS}
    summary = summarize(rows)
    check(plan==protocol(pin),'changed trial')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(summary,sha(OUT/'summary.json'))


if __name__=='__main__':
    run(sys.argv[1])
