"""Same-support sensitivity of the original post-park HD gate to out-of-plane displacement."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_transverse_hold as study
from phase4_transverse_hold import ROOT,HOME,DATA,SLOTS,check,read,sha,emit,lock,span,physical,optical
import phase4_second_reserve as reserve

ID = 'phase4_return_projection_v1'
OUT = DATA/ID
GROUPS = {'phase4_relax_probe_v9':'621a0b6e4a31250cb8f682de6a8c65b39c0c7a71a9383f0df08bd847fe6e18c8',
          'phase4_relax_probe_v10':'e76ce2d9311e24848729f25baea66332d9c9afdb20279d675e4946129b20b12e'}
MODES = ('hd','axis','chord')
SHIFTS = (0.,-.35,-.25,-.15,-.10,.10,.15,.25,.35)
KEYS = [group+'/'+slot for group in GROUPS for slot in SLOTS]


def plan():
    for name,pin in GROUPS.items():
        p = HOME/name/'recovery'
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==s['scores']
              and sha(p/'lock.json')==s['lock'] and sha(p.parent/'lock.json')==s['physical']
              and sha(p.parent/'registration.json')==read(p.parent/'lock.json')['registration.json'],
              'unverified trial')
    paths = [Path(__file__),Path(optical.__file__),Path(physical.__file__),Path(reserve.policy.__file__),
             ROOT/'scripts/task/phase4_hold_adjacent.py']
    return dict(id=ID,groups=GROUPS,shifts=list(SHIFTS),methods=list(MODES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Post hoc. Every post-park HD pair of V9 and V10, including missing. Keep measured '
               'depth and identical HD support. Compare norm and two loaded transverse axes. For '
               'sensitivity only, displace measured outer points along the optical axis of width '
               'in both directions, then apply the same scalar to the corresponding physical column '
               'along the material axis after optical lock. Never create depth or more visible rows. '
               'Report incorrect normal, missed overstretch and false pull separately. Synthetic '
               'coordinate tests do not model rendering, recognition or mechanical motion. Log '
               'mechanical duplication and compare the selected second proposal to the unmodified '
               'proposal in all four new trials. No authority or change to the veto.')


def translated(x,u,amount):
    y = np.array(x,float,copy=True)
    check(y.shape==(4,4,3) and np.isfinite(y).all() and amount in SHIFTS,'invalid optical test')
    valid = y[:,0,2]>0.
    y[valid,0] += .001*amount*optical.unit(u)
    check((y[valid,0,2]>0.).all(),'lost visibility')
    return y


def alternatives(a,b,u,chord):
    return dict(hd=span(dict(facts=dict(xyz=a)),dict(facts=dict(xyz=b))),
                axis=optical.span(a,b,u),chord=optical.span(a,b,chord))


def predict_one(event):
    r = event['reply']
    receipt = r['current']['transverse']
    old = r['current']['baseline']
    a,b = (item['facts']['xyz'] for item in (r,old))
    axis,chord = receipt['u'],receipt['chord']
    cases = []
    for mm in SHIFTS:
        values = alternatives(a,translated(b,axis,mm),axis,chord)
        check(all(m['rows']==values['hd']['rows'] for m in values.values()),'different optical support')
        cases.append(dict(mm=mm,values=values))
    check(cases[0]['values']['hd']==old['measurement'],'different original HD measure')
    return dict(ids=event['ids'],cases=cases)


def forecast(group,slot,constants):
    if group!='phase4_relax_probe_v10':
        return None
    f,_,d,station = reserve.stage.load_slot(group,slot)
    args = (d['observations']['settled'],d['continuation']['plan'],
            [d['landmarks'][k] for k in reserve.control.NEAR],[d[k] for k in reserve.control.NEAR],
            station,*constants,read(f.parent/'registration.json')['binding']['settings'])
    item = reserve.policy.candidates(*args)
    choice = item['plans']['first']
    check(choice['proposal']==d['adjustment']['proposal'],'different live second plan')
    return dict(retreat_mm=choice['retreat_mm'],approach=item['approach'],
                unchanged=choice['proposal']==item['plans']['baseline']['proposal'])


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    raw = {}
    constants = reserve.first.reach.constants()
    for name in GROUPS:
        p = DATA/name/'recovery'
        check(lock(p)==read(HOME/name/'recovery/lock.json'),'unsealed optical records')
        events = read(p/'predictions.json')
        check(list(events)==list(SLOTS),'changed cohort')
        for slot,shots in events.items():
            entries = {tag:predict_one(e) for tag,e in shots.items()}
            raw[name+'/'+slot] = dict(planner=forecast(name,slot,constants),entries=entries)
    check(plan()==spec,'changed source')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    check(list(raw)==KEYS,'missing cohort')
    rows = {}
    for key,item in raw.items():
        name,slot = key.split('/')
        root = HOME/name
        shots = read(root/'recovery/scores.json')[slot]['recovery']['shots']
        check(list(item['entries'])==['recovery_'+str(i) for i in range(len(shots))],'lost exposure')
        folder = DATA/key
        files = read(root/'lock.json')
        check(all(sha(folder/v)==files[slot+'/'+v] for v in ('run.json','support.npz')),'changed trial')
        d = read(folder/'run.json')
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            nodes,u = z['nodes'],z['u']
        digest = sha256(np.ascontiguousarray(nodes).tobytes()).hexdigest()
        entries = {}
        rows[key] = dict(planner=item['planner'],nodes_sha256=digest,entries=entries)
        for (tag,pred),s in zip(item['entries'].items(),shots,strict=True):
            check(pred['ids']==d[tag]['event']['ids'] and s['tick']==d[tag]['before']['tick']
                  and [t['mm'] for t in pred['cases']]==list(SHIFTS)
                  and pred['cases'][0]['values']['hd']==s['hd'],'unbound HD support')
            tests = []
            entries[tag] = dict(tick=s['tick'],tests=tests)
            for trial in pred['cases']:
                at = nodes[s['tick']-1].copy()
                at[4:8,1] += .001*trial['mm']*u
                result = {}
                for method in MODES:
                    m = trial['values'][method]
                    truth = physical.grade(m,nodes[143],at)
                    if method=='hd' and not trial['mm']:
                        check(truth==s['hd_physical'],'changed physical label')
                    result[method] = dict(action=m['action'],estimate=m['e_out_mm'],rows=m['rows'],
                        actual=truth and truth['width_deficit_mm'],expected=truth and truth['action'])
                tests.append(dict(mm=trial['mm'],results=result))
    return rows


def summarize(rows):
    check(list(rows)==KEYS,'wrong sources')
    frames = [e for row in rows.values() for e in row['entries'].values()]
    def compare(changed,method):
        all_reads = [t['results'][method] for f in frames for t in f['tests'] if bool(t['mm'])==changed]
        good = [r for r in all_reads if r['expected']]
        errors = [abs(r['estimate']-r['actual']) for r in good]
        return dict(n=len(all_reads),measured=len(good),correct=sum(r['action']==r['expected'] for r in good),
            false_normal=sum(r['action']=='in_band' and r['expected']!='in_band' for r in good),
            missed_veto=sum(r['action'] in ('in_band','would_pull') and r['expected']=='overstretch_veto'
                            for r in good),
            false_pull=sum(r['action']=='would_pull' and r['expected']!='would_pull' for r in good),
            wrong_veto=sum(r['action']=='overstretch_veto' and r['expected']!='overstretch_veto' for r in good),
            mae_mm=float(np.mean(errors)) if errors else None)
    plans = [r['planner'] for r in rows.values() if r['planner']]
    return dict(original={m:compare(False,m) for m in MODES},synthetic={m:compare(True,m) for m in MODES},
        episodes=len(rows),distinct_material_histories=len({r['nodes_sha256'] for r in rows.values()}),
        second_plans=len(plans),changed=sum(not p['unchanged'] for p in plans),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
