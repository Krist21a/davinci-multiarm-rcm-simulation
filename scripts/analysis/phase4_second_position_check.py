"""Post-trial paired second-closure replay. Use the same pre-closure mesh for both commands."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_second_registration_replay as study
import phase4_second_bite_control as staged
import run_phase4_visual_resume_v5 as exp
from phase4_second_registration_replay import ROOT,HOME,DATA,read,sha,check,emit,replay,first,SLOTS,KEYS

ID = 'phase4_second_position_v1'
OUT = DATA/ID
ARCHIVE = HOME/exp.ID
MODES = ('original',exp.METHOD)


def registration():
    score = ARCHIVE/'resume/summary.json'
    summary = read(score)
    files = read(ARCHIVE/'lock.json')
    check(summary['physical']==sha(ARCHIVE/'lock.json')==sha(exp.OUT/'lock.json')
          and summary['scores']==sha(ARCHIVE/'resume/scores.json')==sha(exp.OUT/'resume/scores.json')
          and files['registration.json']==sha(ARCHIVE/'registration.json')
          and read(ARCHIVE/'registration.json')['binding']['resume_protocol']==read(exp.SPEC)
          and exp.PIN==sha(exp.SPEC) and read(exp.SPEC)['registration']==exp.METHOD,
          'unsealed second trial')
    return dict(id=ID,source=sha(Path(__file__)),trial=sha(score),protocol=exp.PIN,slots=SLOTS,
                methods=list(MODES),comparison=sha(Path(study.__file__)),controller=sha(Path(exp.__file__)),
                design='Compare the frozen pre-closure state of each V5 arrival under V4 and the '
                'executed plan. Include earlier stops without credit. Seal both plans before running '
                'the native sweep. Reproduce all executed outcomes. No extrapolation to later movements.')


def position(d,station,constants,settings):
    """Keep all second-stage observations, even when a veto prevents opening."""
    if 'staged_confirm' not in d:
        return []
    model = constants[0]
    choice = d['adjustment']['proposal']['choice']
    start,end = [model.pose(np.array(choice[k])) for k in ('start_q','hypothetical_q')]
    with patch.object(exp.placement.current,'closed',exp.closed),exp.placement.current.development():
        try:
            proof = staged.prepare(d,station,*constants,settings)
        except ValueError as exc:
            check(str(exc)=='unverified blade direction or clearance' and 'reserve' not in d
                  and d['closures']==1,'different refusal')
        else:
            check(proof==d['follow']['proof'],'different closed-stage proof')
    ref = staged.adjustment.reference.reference(d['observations']['settled'],station)
    observations = [staged.reading(d,k,i,station,model) for i,k in enumerate(staged.NEAR+staged.STAGED)]
    rows = []
    for tag,o in zip(staged.STAGED,observations[2:],strict=True):
        image = start.copy()
        image[:,3] = o['tip']
        states = [staged.adjustment.orientation(dict(axes=axes),o['front'],model,p,end)
                  for p in (start,image) for axes in (ref['axes'],staged.consensus(observations))]
        rows.append(dict(tag=tag,tick=d[tag]['steps'],digest=o['digest'],
            gap_mm=float(1000.*((o['front']-o['tip'])@o['v'])),
            metal_mm=float(1000.*((o['tip']-start[:,3])@o['v'])),
            direction=all(z['admissible'] for x in states for z in x['angles']),
            clearance=all(staged.clearance(model,p,o['front'],o['v'])>=.40 for p in (start,image)),
            position=all(x['start']['ok'] for x in states)))
    return rows


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    constants = first.reach.constants()
    rows,views = {},{}
    for slot in SLOTS:
        folder,_,d,station = study.prior.load_slot(exp.ID,slot)
        entry = rows[slot] = {}
        settings = read(folder.parent/'registration.json')['binding']['settings']
        views[slot] = position(d,station,constants,settings)
        if d['closures']<2:
            continue
        check(d['second_arrival']['steps']==299 and d['second_arrival']['consumed'],'missing arrival')
        args = (d['observations']['settled'],d['continuation']['plan'],[d['landmarks'][k] for k in KEYS],
                [d[k] for k in KEYS],station,*constants,settings)
        for mode,fn in zip(MODES,(exp.CLOSED,exp.closed),strict=True):
            try:
                proposal = fn(*args)
            except ValueError as exc:
                if mode==exp.METHOD:
                    raise
                entry[mode] = dict(error=str(exc))
                continue
            p = proposal['choice']
            if mode==exp.METHOD:
                check(proposal==d['adjustment']['proposal']==d['continuation']['evidence']
                      and p['start_q']==d['reserve']['start_q'] and p['hypothetical_q']==d['reserve']['end_q']
                      and np.allclose(p['hypothetical_q'],d['second_arrival']['q'],atol=1.e-6,rtol=0.),
                      'different executed command')
            entry[mode] = dict(candidate=p,gap=proposal['min_clearance_mm'])
    check(plan==registration(),'changed trial')
    emit(OUT/'predictions.json',dict(plans=rows,views=views))
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(data):
    rows,views = data['plans'],data['views']
    check(list(rows)==list(views)==SLOTS,'missing trial')
    live = read(ARCHIVE/'resume/scores.json')
    counts = dict.fromkeys(MODES,0)
    reached = wins = losses = 0
    for slot,case in rows.items():
        check(bool(case)==(live[slot]['closures']>=2),'missing executed trial')
        samples = views[slot]
        if samples:
            check([v['tick'] for v in samples]==[280,281] and len({v['digest'] for v in samples})==2
                  and bool(case)==all(x['position'] and x['direction'] and x['clearance'] for x in samples)
                  and all(np.isfinite([x['gap_mm'],x['metal_mm'],x['material_mm']]).all() for x in samples),
                  'different staged verdict')
        else:
            check(not case,'missing closed readings')
        if not case:
            continue
        reached += 1
        check(list(case['results'])==list(MODES),'wrong plans')
        for mode,item in case['results'].items():
            if 'error' in item:
                check(mode=='original' and not item['passed'],'unreproduced execution')
                continue
            reg = item['registration']
            t = item['tests'][0]
            check(t['offset']==[0.,0.] and t['exact']==(t['lost']==10 and not t['off_centre']
                  and t['prefix']==t['farthest']==t['partial']==5)
                  and item['passed']==bool(t['exact'] and t['room_mm']>0. and item['intact'] and item['aligned'])
                  and .2<=item['travel_mm']<=2. and 0.<=item['closed_mm']<=.40 and item['gap_mm']>=.40,
                  'invalid closure')
            if mode==exp.METHOD:
                event = live[slot]['damage']['events'][1]
                check(reg['mode']==mode and len(set(reg['sources']))==2 and
                      np.linalg.norm(reg['correction_mm'])<=.400001 and
                      event['edges']==case['actual']==dict(prefix_rows=t['prefix'],farthest_row_end=t['farthest'],
                          farthest_partial_row_end=t['partial'],newly_dead_edges=t['lost'])
                      and event['passed']==item['passed'],'changed actual outcome')
            else:
                check(reg is None,'changed comparison')
            counts[mode] += item['passed']
        old,new = (case['results'][mode]['passed'] for mode in MODES)
        wins += new and not old
        losses += old and not new
    return dict(slots=len(rows),reached=reached,counts=counts,wins=wins,losses=losses,
                staged=sum(bool(x) for x in views.values()),
                physically_admissible=sum(v['physical'] for pair in views.values() for v in pair),
                new_cuts=0,authority=False,qualification=False)


def geometry(slot,pair,model):
    if not pair:
        return []
    folder,files,d,_ = study.prior.load_slot(exp.ID,slot)
    check(sha(folder/'support.npz')==files[slot+'/support.npz'],'unsealed geometry')
    p = d['adjustment']['proposal']['choice']
    start,end = [model.pose(np.asarray(p[k])) for k in ('start_q','hypothetical_q')]
    result = []
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        u,v = z['u'],z['v']
        for observation in pair:
            front = z['nodes'][observation['tick']-1,3,11:13].mean(0)
            verdict = staged.adjustment.orientation(dict(axes=[u,v]),front,model,start,end)
            result.append(dict(observation,physical=verdict['ok'],
                               material_mm=float(1000.*((front-start[:,3])@v))))
    return result


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'unsealed comparison')
    runtime,model = study.old.stage.native.LuaRuntime(),first.reach.constants()[0]
    data = read(OUT/'predictions.json')
    views = {k:geometry(k,v,model) for k,v in data['views'].items()}
    with chdir(OUT),patch.object(study,'OFFSETS',[[0.,0.]]):
        plans = {k:study.assess(exp.OUT/k,v,runtime,model) if v else {} for k,v in data['plans'].items()}
    results = dict(plans=plans,views=views)
    report = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed comparison')
        score(sys.argv[2])
