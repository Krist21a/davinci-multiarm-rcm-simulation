"""Check frozen pooled WORK observations through conservative advance, arrival and native projection."""
from pathlib import Path
import sys

import numpy as np

import phase4_open_pool as optical
import score_phase4_open_pool as scoring
from phase4_open_pool import HOME,DATA,ROOT,TEST,source,read,sha,emit,check,archive
import run_phase4_aligned_review as live

ID = 'phase4_joint_projection_v1'
OUT = DATA/ID
PROOF = HOME/optical.ID/'transfer'
PIN = 'ee5ef5683195b56583d156830a32f2971a2cefa95f63bef75b8d27bfb199aafd'
SLOTS = [g+'/'+n for g in TEST for n in live.SLOTS if (g,n)!=source.MISSING]
STOP = scoring.STOP.rsplit('/',1)[0]


def inventory():
    plan = optical.inventory()
    report = read(PROOF/'summary.json')
    check(sha(PROOF/'summary.json')==PIN and plan==read(PROOF/'start.json') and report['passed']
          and report['station']==report['arrival']==31 and report['retained_refusal']
          and report['scorer']==sha(Path(scoring.__file__)) and not report['authority']
          and not report['qualification'] and report['scores']==sha(PROOF/'scores.json')
          and report['lock']==sha(PROOF/'lock.json')==scoring.LOCK
          and read(PROOF/'lock.json')==dict(start=sha(PROOF/'start.json'),
                                          predictions=sha(optical.OUT/'predictions.json')),
          'unbound optical decisions')
    baseline = live.registration()
    check(baseline==read(HOME/live.ID/'registration.json'),'changed live path')
    files = [Path(__file__),Path(live.__file__),Path(scoring.__file__)]
    for k in ('start','summary','lock','scores'):
        f = PROOF/(k+'.json')
        check(sha(f)==sha(optical.OUT/f.name),'unbound optical archive')
        files.append(f)
    for g in TEST:
        f = HOME/g/'registration.json'
        check(sha(f)==read(f.parent/'lock.json')['registration.json']==sha(DATA/g/f.name),'changed pose')
        files.append(f)
    sources = dict(baseline['acquisition_sources'],**plan['sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'source change')
    return dict(id=ID,slots=SLOTS,stop=STOP,transfer=PIN,sources=sources,
        design='All 31 available cases in the same eight test batches. No calibration pictures. '
               'Recreate the committed intact reference, require the recorded original proposal, '
               'then recompute from the sealed pooled open reading. Charge each new call in full '
               'in addition to original non-reader time as a descriptive replay cost, retaining the '
               '200 ms check. Compare the full candidate motion projection with the original. '
               'Reuse a subsequent recorded view only if the complete command is identical. '
               'Seal proposals before testing simulated damage and clearance on held geometry. '
               'Require all 31 identical command projections, positive room and exact centred '
               'three-row hypothetical strokes. Require 30 eligible optical arrivals and the '
               'original wall refusal. No claim on camera excursion, online timing or completion.',
        new_families=0,authority=False,qualification=False)


def load(slot):
    g,n = slot.split('/')
    folder = DATA/slot
    lock = read(HOME/g/'lock.json')
    check(sha(folder/'run.json')==lock[n+'/run.json'],'changed trace')
    log = read(folder/'run.json')
    station = read(HOME/g/'registration.json')['station']
    return log,station


def swap(row,call):
    check(call['result']['digest']==row['digest']==row['call']['result']['digest']
          and not call['late'] and 0.<call['ms']<=200. and 0.<row['call']['ms']<=row['ms']<=200.,
          'different or stale observation')
    return dict(row,call=call,ms=row['ms']-row['call']['ms']+call['ms'])


def propose(log,station,calls,model,limits,controller):
    last = log['observations']['settled']
    ticket = live.gate.proposal(log['pair'],log['observations'],last['stamp'],last['q'])
    check(ticket==log['opening']['ticket'] and log['pair']['committed'] and log['open']['consumed'],
          'different reference or opening')
    def decision(row):
        veto = live.bind.host.Veto(*controller)
        live.bind.checked(veto,log['pair'])
        result = live.inspect(row,last,ticket,station,model,limits,veto)
        check(veto.phase=='review','unspent advance')
        return result
    old = decision(log['open'])
    check(old==log['open']['decision'] and old['projection']['hypothetical_q']==log['stroke']['q'],
          'changed initial projection')
    before = swap(log['open'],calls[0])
    record = dict(open_ms=before['ms'],advanced_ms=None,projection=None,same=False,arrival=False,refusal=None)
    try:
        plan = decision(before)
        check(live.gate.valid(plan,before['ms']),'invalid opening')
        record.update(projection=plan['projection'],same=plan['projection']==old['projection'],
                      gap_mm=plan['encoder_mm'],margin_mm=plan['margin_mm'],cap_mm=plan['cap_mm'])
        if record['same']:
            after = swap(log['advanced'],calls[1])
            record['advanced_ms'] = after['ms']
            check(after['call']['result']==log['advanced']['call']['result'] and after['ms']<=200.,
                  'different or late arrival')
            result = live.arrival(after,dict(before,decision=plan),station,model,
                                  ticket['review']+ticket['exposures'])
            record.update(arrival=live.gate.valid(result,after['ms']),travel_mm=result['travel_mm'])
    except (ValueError,live.bind.fsm.Stop) as exc:
        record['refusal'] = str(exc)
    return record


def predict():
    plan = inventory()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    inputs = read(optical.OUT/'predictions.json')
    model,limits,_ = archive.reach.constants()
    controller = live.bind.host.parameters()
    result = {}
    for slot in SLOTS:
        log,station = load(slot)
        calls = [inputs[slot+'/'+k] for k in ('open','advanced')]
        result[slot] = propose(log,station,calls,model,limits,controller)
    check(plan==inventory(),'changed study')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def physical(slot,record,runtime,model):
    g,n = slot.split('/')
    folder = DATA/slot
    lock = read(HOME/g/'lock.json')
    for k in ('uncut.json','support.npz'):
        check(sha(folder/k)==lock[n+'/'+k],'changed sidecar')
    log,_ = load(slot)
    check(log['open']['steps']==180 and log['open_sidecar']['stamp']==log['open']['stamp'],'wrong time')
    prior = read(HOME/g/'audit/scores.json')[n]
    check(prior['stroke']['passed'] and prior['arrival']['accepted']==(slot!=STOP),'original status')
    if record['projection'] is None:
        return dict(record,physical=None)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        frame = archive.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes = z['nodes'][179]
    row = dict(log['open'],decision=dict(projection=record['projection']))
    pose = archive.geo.array(log['open_sidecar']['tcp'],(3,4))
    proof = archive.stage.original.projection(runtime,folder,'settled',row,model,pose,frame,nodes)
    if record['same']:
        check(proof==prior['stroke']['predicted'],'changed native check')
    return dict(record,physical=proof)


def summary(rows):
    check(list(rows)==SLOTS and len(rows)==31,'incomplete transfer')
    projected = [r['physical'] for r in rows.values() if r['physical'] is not None]
    same = sum(r['same'] for r in rows.values())
    safe = sum(r['passed'] and r['exact_three'] and r['intact'] and not r['off_centre']
               and r['room_mm']>0. and .2<=r['held_travel_mm']<=3. for r in projected)
    visits = [r[k] for r in rows.values() for k in ('open_ms','advanced_ms') if r[k] is not None]
    arrivals = sum(r['arrival'] and r['refusal'] is None for k,r in rows.items() if k!=STOP)
    stopped = not rows[STOP]['arrival'] and rows[STOP]['refusal']=='missing current surface'
    timely = sum(0.<ms<=200. for ms in visits)
    return dict(identical=same,verified=safe,arrivals=arrivals,stopped=stopped,timely=timely,
                max_ms=max(visits,default=None),min_room_mm=min((r['room_mm'] for r in projected),default=None),
                max_travel_mm=max((r['held_travel_mm'] for r in projected),default=None),
                passed=same==safe==31 and timely==62 and arrivals==30 and stopped,
                qualification=False,authority=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==inventory()
          and read(OUT/'lock.json')=={k:sha(OUT/(k+'.json')) for k in ('start','predictions')},'not sealed')
    raw = read(OUT/'predictions.json')
    check(list(raw)==SLOTS,'missing proposals')
    model,_,_ = archive.reach.constants()
    runtime = archive.stage.native.LuaRuntime()
    rows = {k:physical(k,v,runtime,model) for k,v in raw.items()}
    report = summary(rows)
    check(read(OUT/'start.json')==inventory(),'changed projection')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
