"""Native-raster same-ray support in all fixed post-park V9 to V11 observations."""
from pathlib import Path
import sys

import numpy as np

import phase4_recovery_noise as parent
from phase4_recovery_noise import ROOT,HOME,DATA,SLOTS,KEYS,read,check,sha,emit,lock,physical
from phase4_recovery_reentry import GROUPS,images,photo
from phase4_return_projection import SHIFTS,translated,span
import phase4_paired_depth as optical
import phase4_return_projection as control

ID = 'phase4_paired_surface_v1'
OUT = DATA/ID
PIN = 'c235bf01bae49b0ac959bde9e2f59753e522ee0754b612b4d2a9091d1bb39738'
COLUMNS = dict(outer=(0,),inner=(2,),both=(0,2))
OPTIONS = {f'{mode}_{scale}_{name}':(mode,str(scale),cols) for scale in optical.SCALES
           for mode in optical.MODES for name,cols in COLUMNS.items()}
METHODS = ['hd',*OPTIONS]


def plan():
    p = HOME/parent.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==parent.plan()
          and read(p/'lock.json')['start']==sha(p/'start.json')
          and s==dict(parent.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and s['original']['total']==37 and s['original']['wrong']==4,'unbound depth diagnostic')
    paths = [Path(m.__file__) for m in (optical,parent,physical,control,images)]
    paths += [Path(__file__),ROOT/'scripts/learn/s1b_planes_v4.py',ROOT/'scripts/vision/phase4_plain_read.py',
              ROOT/'scripts/task/phase4_hold_adjacent.py']
    return dict(id=ID,groups=GROUPS,parent=PIN,methods=METHODS,shifts=list(SHIFTS),
        sources={f.relative_to(ROOT).as_posix():sha(f) for f in paths},
        design='Development comparison after inspecting the V11 refusals. Keep all V9 to V11 slots '
               'and all original HD rays and rows. Preserve missingness. At native resolution compare '
               'independent vs common valid relative pixel offsets with the same inverse-depth estimator '
               'at its original angular radius and at half that radius. Refit outer, inner or both. '
               'No selected row deletion. Report depth-difference sensitivity across four disjoint '
               'pixel phases separately from paired accuracy. Freeze original and signed displacement '
               'predictions before grading material. Same synthetic column displacements as the earlier '
               'projection check. Require complete retained coverage, fewer actual errors, no newly '
               'introduced false normal, false pull or missed veto, and no reduction of synthetic '
               'accuracy before considering transfer. No change to control or qualification.')


def width(xyz):
    return span(*(dict(facts=dict(xyz=x)) for x in xyz))


def methods(a,b,rows,records):
    yield 'hd',(a,b)
    for k,(mode,scale,cols) in OPTIONS.items():
        yield k,optical.replace(a,b,rows,records[scale],mode,cols) if rows else None


def predict_one(event,pair):
    r = event['reply']
    old = r['current']['baseline']
    hd = old['measurement']
    a,b = [x['facts']['xyz'] for x in (r,old)]
    rows = hd['rows']
    check(width((a,b))==hd,'different direct HD reading')
    records = optical.measure(pair,a,b,rows,images.K) if rows else {}
    cases = {}
    for k,xyz in methods(a,b,rows,records):
        if xyz is None:
            cases[k] = None
            continue
        samples = []
        for mm in SHIFTS:
            v = width((xyz[0],translated(xyz[1],r['current']['transverse']['u'],mm)))
            check(v['rows']==rows,'changed row support')
            samples.append(v)
        cases[k] = samples
    return dict(ids=event['ids'],records=records,cases=cases)


def predict():
    spec = plan()
    check(not OUT.exists(),'already evaluated')
    raw = {}
    for key in KEYS:
        p,files,d,events = images.history(key)
        group = raw[key] = {}
        if not events:
            continue
        digest = d['observations']['arrival']['digest']
        a = photo(p,files,'arrival',digest)[:2]
        for tag,event in events.items():
            check(event['reply']['current']['transverse']['ids']==[digest,d[tag]['digest']],
                  'changed optical pair')
            b = photo(p,files,tag,d[tag]['digest'])[:2]
            group[tag] = predict_one(event,(a,b))
    check(spec==plan(),'different comparison')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    check(list(raw)==KEYS,'changed population')
    rows = {}
    for key,items in raw.items():
        p,files,d,events = images.history(key)
        shots = read(HOME/p.parent.name/'recovery/scores.json')[p.name]['recovery']['shots']
        check(list(items)==list(events) and len(shots)==len(items) and
              sha(p/'support.npz')==files[p.name+'/support.npz'],'different input')
        with np.load(p/'support.npz',allow_pickle=False) as f:
            nodes,u = f['nodes'],f['u']
        group = rows[key] = {}
        for (tag,item),shot in zip(items.items(),shots,strict=True):
            tick = shot['tick']
            cases = item['cases']
            check(list(cases)==METHODS and tick==d[tag]['before']['tick'] and
                  item['ids']==events[tag]['ids'] and cases['hd'][0]==shot['hd'],'changed exposure')
            data = group[tag] = dict(tick=tick,rows=shot['hd']['rows'],tests=[],records=item['records'])
            for j,mm in enumerate(SHIFTS):
                moved = nodes[tick-1].copy()
                moved[4:8,1] += .001*mm*u
                truth = physical.grade(cases['hd'][j],nodes[143],moved)
                if not j:
                    check(truth==shot['hd_physical'],'wrong original label')
                values = {}
                for name,batch in cases.items():
                    if batch is None:
                        continue
                    m = batch[j]
                    test = physical.grade(m,nodes[143],moved)
                    check(m['rows']==data['rows'] and ((test is None and truth is None)
                          or (test and truth and test['width_deficit_mm']==truth['width_deficit_mm']
                              and test['action']==truth['action'])),'different endpoints')
                    values[name] = [m['action'],m['e_out_mm']]
                data['tests'].append(dict(mm=mm,expected=truth and truth['action'],
                        actual=truth and truth['width_deficit_mm'],values=values))
    return rows


def risk(action,expected):
    return dict(false_normal=action=='in_band' and action!=expected,
                false_pull=action=='would_pull' and action!=expected,
                missed_veto=action in ('in_band','would_pull') and expected=='overstretch_veto')


def compare(samples,method):
    kept = [x for x in samples if x['expected'] and method in x['values']]
    def action(x,k):
        return x['values'][k][0]
    errors = [abs(x['actual']-x['values'][method][1]) for x in kept]
    decisions = [risk(action(x,method),x['expected']) for x in kept]
    base = [risk(action(x,'hd'),x['expected']) for x in kept]
    return dict(total=len(samples),missing=sum(not x['expected'] for x in samples),
        measured=len(kept),correct=sum(action(x,method)==x['expected'] for x in kept),
        new_risks=sum(any(r[k] and not b[k] for k in r) for r,b in zip(decisions,base,strict=True)),
        mae_mm=float(np.mean(errors)) if errors else None,
        **{k:sum(x[k] for x in decisions) for k in risk(None,None)})


def summarize(rows):
    check(list(rows)==KEYS,'incomplete cohort')
    frames = [v for slot in rows.values() for v in slot.values()]
    check(len(frames)==37 and all([t['mm'] for t in x['tests']]==list(SHIFTS) for x in frames)
          and sum(bool(x['rows']) for x in frames)==19,'different rows')
    scores = {}
    for target,synthetic in (('observed',False),('shifted',True)):
        samples = [t for x in frames for t in x['tests'] if bool(t['mm'])==synthetic]
        scores[target] = {m:compare(samples,m) for m in METHODS}
    a,b = scores.values()
    eligible = [m for m in OPTIONS if a[m]['correct']>a['hd']['correct']
        and b[m]['correct']>=b['hd']['correct'] and all(r[m]['measured']==r['hd']['measured']
        and r[m]['new_risks']==0 for r in (a,b))]
    return dict(scores,eligible=eligible,real_trajectories_added=0,authority=False,qualification=False)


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
