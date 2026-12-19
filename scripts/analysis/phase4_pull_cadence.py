"""Matched native dynamics under different timings of previously executed bilateral requests."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_contact_checkpoint as lab
from phase4_contact_checkpoint import HOME,ROOT,DATA,ARMS,INDEX,read,sha,emit,check
import phase4_exchange_error as previous

ID = 'phase4_pull_cadence_v1'
OUT = DATA/ID
PARENT = 'dff3cc3b1a5fc60b6a7a2ff47b65bbacc9f4d6ccef0a7a00cb2420260dab65c8'
STRIP = '7a68ef109a171d2fbb52ae307eca41dada7550ec4c09f1f7313eccdc63d42cbd'
WINDOW = slice(4,8)
STATIONS = {'left':(1,14),'right':(9,22),'full':(1,22)}
# Index zero holds the preceding pose. Repeated numbers are holds, never extra travel.
ORDER = {'original':((1,2,3),(1,2,3)), 'early':((0,1,2,3),(0,1,2,3)),
         'middle':((1,2,2,3),(1,2,2,3)), 'late':((1,2,3,3),(1,2,3,3)),
         'left_lead':((1,2,3,3),(0,1,2,3)), 'right_lead':((0,1,2,3),(1,2,3,3))}
MODES = (*ORDER,'settle','uniform')


def schedule():
    result = {}
    for group,pin in previous.PINS.items():
        p = HOME/group/'recovery'
        report = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and report['scores']==sha(p/'scores.json')
              and report['physical']==sha(p.parent/'lock.json'),'different control')
        for slot,row in read(p/'scores.json').items():
            rec = row['recovery']
            if not rec['injected']:
                continue
            events = rec['events']
            steps = [x['tick'] for x in rec['shots']]
            check(steps in ([414,439,464],[414,439,464,483],[414,439,464,483,484])
                  and rec['end']==steps[-1] and rec['updates']==(2 if len(steps)==3 else 3)
                  and len(events)==2*rec['movement']['verified_pairs'] and
                  [round(v['step_m']*1.e6) for v in events[10::2]]==
                  [150]*8+([100]*3 if len(steps)>3 else []),'different executed history')
            starts = [v['start'] for v in events[10::2]]
            check(all(v['end']==v['start']+6 and v['readback'] and v['accepted']
                      and v['last']-v['first']==6 for v in events[10:]),'different readback')
            result[group+'/'+slot] = dict(steps=steps,starts=starts)
    check(len(result)==4,'expected four injected controls')
    return result


def plan():
    p = HOME/previous.ID
    s = HOME/'phase4_visible_strip_v1'
    check(sha(p/'summary.json')==PARENT and read(p/'start.json')==previous.plan()
          and sha(s/'summary.json')==STRIP and not read(s/'summary.json')['eligible'],'different context')
    paths = [Path(__file__),Path(lab.__file__),lab.LUA,Path(lab.policy.__file__),Path(lab.policy.geometry.__file__),
             Path(lab.simtools.__file__),Path(lab.specimen.__file__),Path(previous.__file__),
             ROOT/'scripts/tests/test_lua_safety.py',lab.specimen.TISSUE/'tissue.lua',
             lab.specimen.TISSUE/'bilateral_contact_v1.lua']
    return dict(id=ID,physics=lab.PHYSICS,parents=[PARENT,STRIP],cases=schedule(),modes=list(MODES),
        order={k:[list(x) for x in v] for k,v in ORDER.items()},
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Isolated exploratory mechanics only. Replay all four matched 1.5 mm bilateral '
               'relaxations and only the requests actually executed. Do not append a refused pull. '
               'First require every original contact, retained set, drift and node through the last '
               'recovery exposure, tolerance 1e-6 mm. Preserve the entire disturbance and first exposure. '
               'Compare one extra two-tick hold per active waypoint, before, after the second or after '
               'the third microstep, left or right one microstep ahead, all extra ticks accumulated at '
               'the end of each active request, and four equal moves. Preserve end poses, commanded path '
               'and the 164 tick pause budget. Uniform uses interpolated translations with nearest '
               'measured attitudes. All alternatives are prescribed poses, no IK or control validation. '
               'Stop on original contact alarm. Measure RMS out-of-plane displacement of rows 4..7, '
               'columns 1..3 against the second park on first exposure after 1.2 mm in four histories '
               'and after 1.5 mm in three. Report right, centre, actual spans, alarms, worst slip, '
               'minimum deep and continuously retained counts and duplicates. For further consideration '
               'a profile must finish every original prefix without alarm, preserve at least the original '
               'minimum deep and retained counts on each side, preserve both local and full span classes '
               'at every exposure, reduce left RMS at both checkpoints in every available pair and '
               'not increase right or centre RMS at full return. Do not change solver or optics. '
               'The smaller criterion is a morphology hypothesis, not a visual confirmation.')


def sequence(tcp,config,mode):
    """Map the actual shutter ticks to their counterparts, keeping uncommanded periods."""
    check(mode in MODES,'invalid cadence')
    steps,starts = config['steps'],config['starts']
    timeline,indices = [],[]
    start_set = set(starts)
    tick,owed = INDEX+1,0
    while tick<steps[-1]:
        if tick in start_set:
            poses = tcp[[tick-1,tick,tick+2,tick+4]]
            check(np.array_equal(tcp[tick:tick+6:2],tcp[tick+1:tick+6:2]),'not a two-tick command')
            if mode=='uniform':
                grid = poses[[1,2,2,3]].copy()
                grid[:,:,:,3] = np.linspace(poses[0,:,:,3],poses[-1,:,:,3],5)[1:]
            else:
                order = ORDER['original' if mode=='settle' else mode]
                grid = np.stack([poses[list(seq),i] for i,seq in enumerate(order)],axis=1)
            check(np.array_equal(grid[-1],poses[-1]),'different waypoint')
            timeline.extend(np.repeat(grid,2,axis=0))
            tick += 6
            owed += 2 if mode=='settle' else 0
        else:
            if tick+1 in steps and owed:
                timeline.extend([tcp[tick-1]]*owed)
                owed = 0
            timeline.append(tcp[tick])
            tick += 1
        if tick in steps:
            indices.append(len(timeline))
    x = np.array(timeline)
    check(indices==[t-353+(0 if mode=='original' else 2*sum(v<t for v in starts)) for t in steps]
          and len(x)==indices[-1]<=164 and np.array_equal(x[:61],tcp[353:414])
          and np.array_equal(x[np.array(indices)-1],tcp[np.array(steps)-1]),'different stimulus or endpoint')
    if mode=='original':
        check(np.array_equal(x,tcp[353:steps[-1]]),'different original motor path')
    return x,indices


def spans(anchor,current):
    result = {}
    for key,columns in STATIONS.items():
        def length(f):
            return 1000.*np.linalg.norm(f[WINDOW,columns[1]]-f[WINDOW,columns[0]],axis=1)
        a,b = length(anchor),length(current)
        check(np.isfinite([a,b]).all(),'invalid span')
        e = float(np.median(a-b))
        mad = float(np.median(abs(a-b-e)))
        result[key] = dict(mm=e,mad=mad,action='dispersion' if mad>.15 else
            'would_pull' if e>.12 else 'overstretch_veto' if e<-.12 else 'in_band')
    return result


def geometry(world,xyz):
    unit = np.cross(world.u,world.v)
    unit /= np.linalg.norm(unit)
    z = 1000.*((xyz-world.x[INDEX])@unit)
    def rms(i,j):
        return float(np.sqrt(np.mean(z[WINDOW,i:j]**2)))
    return dict(rms_mm=[rms(1,4),rms(10,14),rms(20,23)],spans=spans(world.x[143],xyz))


def simulate(world,config,mode):
    poses,indices = sequence(world.tcp,config,mode)
    samples,observed = [],[]
    deviation = 0.
    for item,xyz in world.simulate(poses):
        step = item['step']
        if mode=='original':
            i = INDEX+step
            expected = world.record['monitor'][i]
            deviation = max(deviation,float(1000.*np.linalg.norm(xyz-world.x[i],axis=2).max()))
            for arm in ARMS:
                m = item[arm]
                check(sorted(m['active'])==sorted(x['node'] for x in expected['contacts'][arm])
                      and m['retained']==sorted(expected['health'][arm]['retained'])
                      and abs(m['drift_mm']-expected['health'][arm]['drift_mm'])<1.e-6,
                      'unmatched original contacts')
        samples.append(dict(step=step,alarms=item['alarms'],strain=item['strain'],
            deep=[item[a]['deep'] for a in ARMS],kept=[len(item[a]['retained']) for a in ARMS],
            drift_mm=[item[a]['drift_mm'] for a in ARMS]))
        if step in indices:
            observed.append(dict(step=step,observation=indices.index(step),**geometry(world,xyz)))
    if mode=='original':
        check(len(poses)==len(samples) and not samples[-1]['alarms'] and deviation<1.e-6,'incorrect baseline')
    return dict(indices=indices,observed=observed,trace=samples,maximum_error_mm=deviation if mode=='original' else None)


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'traces.json').exists(),'unregistered profiles')
    runtime = lab.LuaRuntime()
    worlds,records = {},{}
    for key,c in spec['cases'].items():
        world = worlds[key] = lab.Replay(key,runtime)
        states = world.x[INDEX-1:INDEX+1].tobytes()+world.start.tobytes()
        original = simulate(world,c,'original')
        records[key] = dict(origin=sha256(states).hexdigest(),profiles=dict(original=original))
        print(key,'original',original['maximum_error_mm'],flush=True)
    for mode in MODES[1:]:
        for key,world in worlds.items():
            records[key]['profiles'][mode] = simulate(world,spec['cases'][key],mode)
        print(mode,flush=True)
    check(plan()==spec,'changed replay')
    emit(OUT/'traces.json',records)
    emit(OUT/'lock.json',lock())
    print('seal',sha(OUT/'lock.json'),flush=True)


def lock():
    return {k:sha(OUT/(k+'.json')) for k in ('start','traces')}


def measure(raw,c,mode):
    rows,indices,views = raw['trace'],raw['indices'],raw['observed']
    expected = [t-353+(0 if mode=='original' else 2*sum(v<t for v in c['starts'])) for t in c['steps']]
    check(indices==expected and indices[-1]<=164 and 0<len(rows)<=indices[-1] and
          (len(rows)==indices[-1] or rows[-1]['alarms']) and
          [x['step'] for x in views]==[n for n in indices if n<=len(rows)] and
          [x['observation'] for x in views]==list(range(len(views))),'incomplete evidence')
    for i,x in enumerate(rows):
        check(x['step']==i+1 and (not x['alarms'] or i+1==len(rows)) and
              np.isfinite([x['drift_mm'],x['deep'],x['kept']]).all() and
              (x['alarms'] or (min(x['deep'])>=2 and min(x['kept'])>=3 and max(x['drift_mm'])<.15)),
              'unreported contact alarm')
    if mode=='original':
        check(raw['maximum_error_mm']<1.e-6 and not rows[-1]['alarms'],'unmatched recorded control')
    for v in views:
        check(len(v['rms_mm'])==3 and np.isfinite(v['rms_mm']).all() and min(v['rms_mm'])>=0.
              and list(v['spans'])==list(STATIONS),'missing section')
        for s in v['spans'].values():
            e = s['mm']
            check(np.isfinite([e,s['mad']]).all() and s['mad']>=0. and
                  s['action']==('dispersion' if s['mad']>.15 else 'would_pull' if e>.12
                                else 'overstretch_veto' if e<-.12 else 'in_band'),'different span class')
    def extremes(k,fn):
        return [fn(x[k][i] for x in rows) for i in (0,1)]
    return dict(steps=len(rows),alarms=rows[-1]['alarms'],observed=views,maximum_error_mm=raw['maximum_error_mm'],
        min_deep=extremes('deep',min),min_kept=extremes('kept',min),max_drift_mm=extremes('drift_mm',max))


def compare(v,ref):
    done = not v['alarms'] and len(v['observed'])==len(ref['observed'])
    kept = all(a>=b for k in ('min_deep','min_kept') for a,b in zip(v[k],ref[k],strict=True))
    different = [[i,k] for i,x in enumerate(v['observed']) for k in STATIONS
                 if x['spans'][k]['action']!=ref['observed'][i]['spans'][k]['action']]
    def rms(item,i):
        return item['observed'][i]['rms_mm']
    two = bool(done and rms(v,2)[0]<rms(ref,2)[0])
    full = other = None
    if len(ref['observed'])>=4:
        full = bool(done and rms(v,3)[0]<rms(ref,3)[0])
        other = bool(done and all(rms(v,3)[j]<=rms(ref,3)[j] for j in (1,2)))
    return dict(complete=done,retained=kept,changed=different,less_after_two=two,
                less_after_three=full,other_not_worse=other)


def summarize(rows,spec):
    check(list(rows)==list(spec['cases']),'missing condition')
    profiles = {}
    for mode in MODES:
        results = []
        for key,g in rows.items():
            check(list(g['profiles'])==list(MODES) and len(g['origin'])==64,'omitted profile')
            v = g['profiles'][mode]
            ref = g['profiles']['original']
            check(v['observed'][0]==ref['observed'][0] and (v['alarms'] or
                  len(v['observed'])==len(spec['cases'][key]['steps'])),'wrong starting point')
            results.append(compare(v,ref))
        stats = {k:sum(x[k] is True for x in results)
                 for k in ('complete','retained','less_after_two','less_after_three','other_not_worse')}
        profiles[mode] = dict(stats,changed=sum(len(x['changed']) for x in results),
            changed_cases=sum(bool(x['changed']) for x in results))
    eligible = [k for k,v in profiles.items() if v['complete']==v['retained']==v['less_after_two']==4
               and v['less_after_three']==v['other_not_worse']==3 and not v['changed']]
    return dict(origins=len({r['origin'] for r in rows.values()}),comparisons=len(rows)*len(MODES),
                profiles=profiles,eligible=eligible,authority=False,new_trials=0,qualification=False)


def score(pin):
    spec = plan()
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock() and read(OUT/'start.json')==spec
          and not (OUT/'scores.json').exists(),'different replay')
    traces = read(OUT/'traces.json')
    rows = {k:dict(origin=r['origin'],profiles={m:measure(v,spec['cases'][k],m)
            for m,v in r['profiles'].items()}) for k,r in traces.items()}
    report = summarize(rows,spec)
    check(read(OUT/'lock.json')==lock() and plan()==spec,'changed traces')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--start']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected replay seal')
        score(sys.argv[2])
