"""Compare pre-existing calibrated tool cues on third staged shots. No opening permission."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_hold_components as support
import phase4_relative_cues_replay as cue
import phase4_closed_pair_replay as metal
import phase4_third_shared_replay as prior
import phase4_wall_live as live
import phase4_staged_metal as optical
from phase4_early_wall_replay import (ROOT,HOME,DATA,first,load_slot,read,sha,emit,check,lock,replay,
                                       chain,sensor,SLOTS)

ID = 'phase4_third_metal_v1'
OUT = DATA/ID
STUDIES = support.TRIALS+['phase4_visual_resume_v14']
PINS = ('2d301e891b3201313512bba8955355ed485b52b84db6c813944123f06012f285','a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b')
KEYS = chain.tags(2)[:4]
MODES = ('raw','distal','flank')
SHIFTS = (0.,.15,.25,.35)
FITS = (HOME/metal.ID/'fit.json',HOME/cue.ID/'fit.json')


def plan():
    base = HOME/support.ID
    check(sha(base/'summary.json')==PINS[0] and read(base/'start.json')==support.plan()
          and [sha(p) for p in FITS]==['be2b2efa8f74bbc2ed84a5405ef603cde9c0fbce34cec78606935090da5fa5c7',
                                     '3a491f604ecdb5ce23f1815c8948b74a5d4f253cc26a43e3d57e0d8d22f87358'],
          'different development calibration')
    check(read(FITS[0])['metal']['bias_mm']==cue.METAL_MM and
          not set(STUDIES).intersection([*cue.FIT,metal.TRAINING]),'overlapping training')
    modules = (optical,optical.cues,optical.planar,optical.window,live,live.method,live.visible,
               live.visible.centre,chain,chain.path,chain.adjustment,prior,prior.native,replay,sensor,
               cue,metal,support,optical.cues.rim,chain.control.stage,
               sys.modules[chain.control.stage.alignment.__module__],
               sys.modules[load_slot.__module__],sys.modules['phase4_surface_channel'])
    files = [Path(__file__),*FITS,base/'summary.json',*(Path(m.__file__) for m in modules)]
    for name in STUDIES:
        root = HOME/name
        r = read(root/'resume/summary.json')
        check(r['physical']==sha(root/'lock.json') and r['scores']==sha(root/'resume/scores.json')
              and (name!=STUDIES[-1] or sha(root/'resume/summary.json')==PINS[1]),'different source')
        files.extend(root/(k+'.json') for k in ('lock','resume/summary','resume/scores'))
    return dict(id=ID,trials=STUDIES,slots=SLOTS,keys=list(KEYS),modes=list(MODES),shifts=list(SHIFTS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective after inspecting V14 first optical refusal. Include V2-V14 all slots, '
               'two staged third exposures if both consumed. Reconstruct actual V14 wall heading, '
               'registered centring, reference and all six exposures. Only vary the axial tool '
               'estimate. Compare original, existing distal calibration and a disjoint flank band '
               'with the original relative offset. Require both calibrated estimates and their '
               'two-scale consistency for joint approval. Preserve original tip and raw clearance, '
               '0.40 mm position gates on both estimates, encoder, orientation, travel and targets. '
               'Shift material and optical targets together by 0, 0.15, 0.25 and 0.35 mm toward '
               'the blade. Independently check geometric starts at both frames and verify original '
               'unshifted proposals against the frozen final staged mesh. Separately report '
               'plus and minus 0.05 mm transverse endpoint stress tests, never use them to move. '
               'Require complete paired '
               'support, both lower axial tip MAEs, at least one gain without any lost raw approvals, '
               'zero invalid starts approved and exact frozen sweeps on every gain. Measure hinge '
               'occlusion but never infer a hidden pivot. No new motion, completion or qualification.')


def inputs(name,slot,model,constants):
    folder,files,d,station = load_slot(name,slot)
    c = d['cycles'].get('2',{})
    if 'near' not in c or not all(d.get(k,{}).get('consumed') for k in KEYS):
        return None
    R,t = np.array(station['cam_R']),np.array(station['cam_t'])
    group = read(FITS[1])['groups']['3_staged']
    excluded = set(read(FITS[1])['ids'])|{v['digest'] for v in read(FITS[0])['metal']['examples'].values()}
    shots = {}
    for k in KEYS:
        image = c['images'][k]
        o = chain.path.observe(image,d[k],station,model,'near')
        with patch.dict(replay.old.host.packet.VIEWS,work=optical.window.VIEW):
            packet = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for v in packet:
            v.flags.writeable = False
        h = replay.old.optics.fingerprint(packet)
        check(h==o['digest'] and h not in excluded and o['prefix']==5 and
              c['hold'][k]['timing']['functional'],'unbound staged optical input')
        try:
            wall = sensor.measure(packet,constants)
        except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError):
            wall = None
        frame = image['result']
        check('direction_wall' not in frame or frame['direction_wall']==wall,'different wall direction')
        frame['direction_wall'] = wall
        if k not in KEYS[2:]:
            continue
        row = shots[k] = dict(digest=h,correction=dict(raw=0.))
        try:
            m = optical.measure(packet,constants)
            revised = optical.axial(m,cue.METAL_MM,group)
        except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError) as exc:
            row.update(error=str(exc))
            continue
        check(chain.distance(R@m['tip']+t,o['tip'])<1.e-6 and
              np.allclose(R@m['v'],o['v'],rtol=0.,atol=1.e-8),'different blade')
        row.update(evidence=m,comparison=revised)
        row['correction'].update({s:revised[s] for s in MODES[1:]})
    return d,station,shots


def attempt(d,station,shots,model,limits,mode,shift):
    original = chain.path.pair
    def pair(*args):
        views = original(*args)
        out = []
        for o in views:
            v = o['v']
            item = dict(o,front=o['front']-.001*shift*v,target=o['target']-.001*shift*v)
            if o['digest'] in shots:
                rec = shots[o['digest']]
                check(mode in rec['correction'],'unavailable blade')
                pose = model.pose(o['q'])
                pose[:,3] = o['tip']
                check(chain.clearance(model,pose,item['front'],v)>=.40,'original clearance')
                item['tip'] = o['tip']+.001*rec['correction'][mode]*v
                check(chain.distance(item['tip'],model.pose(o['q'])[:,3])<=.40,'different blade position')
            out.append(item)
        return tuple(out)
    try:
        with patch.object(chain.path,'pair',pair):
            proof = live.prepare(d,2,station,model,limits)
    except ValueError as exc:
        return dict(ok=False,reason=str(exc))
    return dict(ok=True,end=proof['end_q'])


def predict_one(name,slot,model,limits,constants):
    entry = inputs(name,slot,model,constants)
    if entry is None:
        return {}
    d,station,shots = entry
    index = {r['digest']:r for r in shots.values()}
    check(len(index)==2,'repeated staged frame')
    try:
        baseline = live.prepare(d,2,station,model,limits)
    except ValueError:
        baseline = None
    tests = []
    for shift in SHIFTS:
        decisions = {m:attempt(d,station,index,model,limits,m,shift) for m in MODES}
        ends = [v['end'] for v in decisions.values() if v['ok']]
        check(all(x==ends[0] for x in ends),'different centred motion')
        tests.append(dict(shift=shift,decisions=decisions))
    raw = tests[0]['decisions']['raw']
    check(raw['ok']==(baseline is not None) and
          (not raw['ok'] or raw['end']==baseline['end_q']),'different unmodified decision')
    if name==STUDIES[-1]:
        check(baseline==d['cycles']['2'].get('proof'),'changed V14 verdict')
    return dict(shots=shots,tests=tests)


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    model,limits,_ = first.reach.constants()
    constants = first.archive.constants()
    rows = {n+'/'+s:predict_one(n,s,model,limits,constants) for n in STUDIES for s in SLOTS}
    check(info==plan(),'changed setup')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,item,model,runtime):
    name,slot = key.split('/')
    folder,files,d,station = load_slot(name,slot)
    cycle = d['cycles'].get('2',{})
    eligible = 'near' in cycle and all(d.get(k,{}).get('consumed') for k in KEYS)
    check(bool(item)==eligible,'missing pair')
    if not item:
        return {}
    check(all(sha(folder/k)==files[slot+'/'+k] for k in ('result.json','support.npz','uncut.json','final.json')),
          'changed topology or geometry')
    base,edges = prior.network(folder,read(folder/'result.json'),d)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes,u,v = z['nodes'],z['u'],z['v']
    choice = cycle['near']['candidates'][-1]
    start,end = [model.pose(np.array(choice[k])) for k in ('start_q','hypothetical_q')]
    tests = [dict(r,valid=True) for r in item['tests']]
    for tag,r in item['shots'].items():
        o = chain.path.observe(cycle['images'][tag],d[tag],station,model,'near')
        check(o['digest']==r['digest'] and np.allclose(o['q'],choice['start_q'],rtol=0.,atol=1.e-6),
              'changed closed pose')
        step = d[tag]['steps']
        mesh = nodes[step-1]
        mid = mesh[5,11:13].mean(0)
        pose = model.pose(o['q'])
        r.update(step=step,actual_gap_mm=float(1000.*((mid-pose[:,3])@v)),
                 raw_gap_mm=float(1000.*((o['front']-o['tip'])@o['v'])),errors={})
        for mode,mm in r['correction'].items():
            revised = o['tip']+.001*mm*o['v']
            r['errors'][mode] = float(1000.*((revised-pose[:,3])@v))
        for trial in tests:
            anchor = mid-.001*trial['shift']*v
            guard = chain.adjustment.orientation(dict(axes=[u,v]),anchor,model,pose,end)
            trial['valid'] = bool(trial['valid'] and guard['ok'])
            if not trial['shift']:
                r['geometry'] = guard['start']
    check([r['step'] for r in item['shots'].values()]==[390,391],'not final third stage')
    nominal = [v['end'] for v in tests[0]['decisions'].values() if v['ok']]
    preview = None
    if nominal:
        final = model.pose(np.array(nominal[0]))
        initial = prior.native.sweep(runtime,model,start,mesh,edges)
        cut = prior.native.sweep(runtime,model,final,mesh,edges)
        room = min(chain.clearance(model,final,x,v) for x in mesh[7,11:13])-.30
        aligned = all(chain.control.stage.alignment(model,p,mid,u,v)['admissible'] and
                      prior.old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,final))
        exact = prior.native.exact(cut,7)
        intact = np.array_equal(initial,edges.ravel())
        offsets = []
        for mm in (-.05,.05):
            lateral = final.copy()
            lateral[:,3] += .001*mm*u
            loss = prior.native.sweep(runtime,model,lateral,mesh,edges)
            offsets.append(dict(prior.native.describe(loss,base),mm=mm,
                                exact=bool(prior.native.exact(loss,7))))
        preview = dict(prior.native.describe(cut,base),intact=bool(intact),exact=bool(exact),
                       aligned=bool(aligned),room_mm=room,offsets=offsets,
                       ok=bool(aligned and room>0. and intact and exact))
    return dict(shots=item['shots'],tests=tests,preview=preview)


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in STUDIES for s in SLOTS],'missing attempt')
    pairs = [v for v in rows.values() if v]
    stats = {mode:dict(accepted=0,gained=0,lost=0,false_accepts=0,wrong_gains=0)
             for mode in (*MODES,'joint')}
    bad = 0
    for pair in pairs:
        shots = list(pair['shots'].values())
        check(list(pair['shots'])==list(KEYS[2:]) and
              [t['shift'] for t in pair['tests']]==list(SHIFTS),'incomplete comparison')
        for t in pair['tests']:
            check(list(t['decisions'])==list(MODES) and type(t['valid']) is bool,'invalid arm or label')
            decisions = {m:r['ok'] for m,r in t['decisions'].items()}
            decisions['joint'] = decisions['distal'] and decisions['flank'] and all(
                r['comparison']['consistent'] for r in shots)
            bad += int(not t['valid'])
            for mode,ok in decisions.items():
                s = stats[mode]
                s['false_accepts'] += int(ok and not t['valid'])
                if t['shift']==0.:
                    gained = ok and not decisions['raw']
                    s['accepted'] += int(ok)
                    s['gained'] += int(gained)
                    s['lost'] += int(not ok and decisions['raw'])
                    s['wrong_gains'] += int(gained and not pair['preview']['ok'])
    views = [s for pair in pairs for s in pair['shots'].values()]
    check(len(set(r['digest'] for r in views))==len(views)==2*len(pairs) and views,'duplicate or no images')
    for mode in MODES:
        errors = [abs(r['errors'][mode]) for r in views if mode in r['errors']]
        stats[mode].update(measured=len(errors),mae_mm=float(np.mean(errors)) if errors else None,
                           maximum_mm=max(errors,default=None))
    joint = stats['joint']
    passing = all(stats[k]['measured']==len(views) and stats[k]['mae_mm']<stats['raw']['mae_mm']
                  for k in MODES[1:]) and joint['gained']>0 and not (
                  joint['lost'] or joint['false_accepts'] or joint['wrong_gains'])
    previews = [p['preview'] for p in pairs if p['preview']]
    grouped = {}
    for slot in SLOTS:
        group = [v for key,r in rows.items() if r and key.endswith('/'+slot) for v in r['shots'].values()]
        grouped[slot] = {}
        for mode in MODES:
            z = [abs(r['errors'][mode]) for r in group if mode in r['errors']]
            grouped[slot][mode] = dict(measured=len(z),mae_mm=float(np.mean(z)) if z else None)
    return dict(slots=len(rows),pairs=len(pairs),invalid=bad,stats=stats,eligible=bool(bad and passing),
                by_mount=grouped,offset_exact=sum(r['exact'] for p in previews for r in p['offsets']),
                consistent=sum(bool(r.get('comparison',{}).get('consistent')) for r in views),
                occluded=sum(r.get('evidence',{}).get('hinge',{}).get('state')=='foreground' for r in views),
                previews=len(previews),correct=sum(p['ok'] for p in previews),
                new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed predictions')
    model,runtime = first.reach.constants()[0],prior.old.stage.native.LuaRuntime()
    data = read(OUT/'predictions.json')
    with chdir(OUT):
        rows = {k:grade(k,v,model,runtime) for k,v in data.items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
