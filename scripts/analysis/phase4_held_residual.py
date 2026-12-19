"""Retrospective static-endpoint challenge. Keep original and reset reference results separate."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_parked_motion as previous
from phase4_parked_motion import base,peak,eye,dual,read,emit,sha,ROOT,HOME,DATA,lock,xyz,check

ID = 'phase4_held_residual_v1'
OUT = DATA/ID
PIN = 'e9cc393902eeea3bdf636bfdf58d50d6ce86c0803414e07bf8c52fa7a88b6bf6'
PINS = {
    'phase4_return_isolated_v1/phase4_return_views_a_v1':'510e82aa50ba52dff386488aa8fd30284c12f70fc80a935a061ecd358b64ba53',
    'phase4_return_isolated_v1/phase4_return_views_b_v1':'7b819c8ef818cc6c16556b0dbfd7173e428048f7b3c1976999a114f36bf711c7',
    'phase4_bank_challenge_v1':'b4f424e0fb9252e8530c61c2a96fe8000a3258f4b24d081415fbf142ebe63bdf',
    'phase4_peak_return_v1':'1a589d5f42426a706236a786499f9d3e1e9b36e617708a1a01307246d01a959d',
    'phase4_support_crossover_v1':'dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539'}
HD = ('second_park','recovery_3','recovery_4')
WIDE = ('field_reference','field_4')
TIMES = (353,382,383)
PAIRS = ((0,1),(0,2),(1,2))


def plan():
    root = previous.OUT
    check(read(root/'start.json')==previous.plan() and sha(root/'summary.json')==PIN==
          sha(HOME/previous.ID/'summary.json') and sha(root/'scores.json')==read(root/'summary.json')['scores']
          and read(root/'lock.json')==lock(root),'changed optical calibration')
    groups = {}
    for g,pin in PINS.items():
        h,p = HOME/g,DATA/g
        s = read(h/'field/summary.json')
        check(sha(h/'field/summary.json')==pin==sha(p/'field/summary.json')
              and sha(h/'field/scores.json')==s['scores']==sha(p/'field/scores.json')
              and sha(h/'lock.json')==s['physical']==sha(p/'lock.json'),'unverified endpoint evidence')
        groups[g] = s['physical']
    files = [Path(__file__),*(Path(m.__file__) for m in (base,eye,previous,peak,base.material))]
    return dict(id=ID,prior=PIN,parents=PINS,physical=groups,slots=list(dual.SLOTS),
        hd=list(HD),wide=list(WIDE),times=list(TIMES),methods=list(eye.MODES),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        qualification=False,authority=False,independent_trials=0,
        design='Five previously inspected experiments, all twenty second-park histories. Compare '
        'three frozen registrations on each. Starting from 353 estimate the current position at '
        '382 and 383, or restart registration at 382 without transporting the initial points. '
        'The last is a deliberate negative control. Require identical physical TCPs over the final '
        'interval. For each method compare the 383 local estimate and both consecutive labels, '
        'with and without the optical movement veto at 382 relative to 353. There is no wide '
        'image at 383. Report any apparent quiet despite local or either side or global width '
        'abnormality separately. Measure the interval as well as all earlier motion. No override, '
        'cut or use of mechanical information for predictions.')


def observe(g,n,cache):
    root = DATA/g
    files = read(root/'lock.json')
    d = read(dual.evidence(root/n,files,'run.json'))
    fixed = d[HD[0]]
    check([d[k]['steps'] for k in HD]==list(TIMES) and d['observations']['arrival']['steps']==144 and
          all(fixed['q']==d[k]['arms']['psm2']['q'] and fixed['jaws']==d[k]['arms']['psm2']['joints']
              ==[0.,0.] for k in HD[1:]),'moved or open cutter')
    for k,h in zip(WIDE,HD[:2],strict=True):
        instant = d[k]['instant']
        check(instant['tick']==d[h]['steps'] and instant['stamp']==d[h]['stamp'] and
              instant['closed'] and instant['parked'] and instant['closures']==2,'wrong wide instant')
    anchor = xyz(d['hold']['arrival']['reply'])
    source = d['hold'][HD[0]]['reply']['current']
    reference = xyz(source)
    m = eye.measure(anchor,reference)
    check(m['action']==source['measurement']['action']=='in_band' and m['rows']==source['measurement']['rows']
          and abs(m['mm']-source['measurement']['e_out_mm'])<1.e-8,'changed loaded origin')
    def frame(k):
        return dual.image(root/n,files,k,d[k]['digest'])
    images = [frame(k) for k in HD]
    seq = []
    for i,j in PAIRS:
        ids = [d[HD[k]]['digest'] for k in (i,j)]
        key = (*ids,anchor.tobytes(),reference.tobytes())
        if key not in cache:
            cache[key] = base.worker(anchor,reference,images[i],images[j])
        value = cache[key]
        base.validate(value,anchor,reference,ids)
        seq.append(dict(tick=TIMES[j],origin=TIMES[i],tag=HD[j],observation=value))
    u = np.asarray(d['observations']['arrival']['call']['result']['u'],float)
    wide = previous.evidence(frame(WIDE[0]),frame(WIDE[1]),u)
    check(wide['images']==[d[k]['digest'] for k in WIDE],'different wide photographs')
    return dict(start=TIMES[0],seq=seq,wide=wide,anchor=anchor.tolist(),near=reference.tolist())


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows,cache = {},{}
    for g in PINS:
        rows[g] = {n:observe(g,n,cache) for n in dual.SLOTS}
        print('replayed',g,len(cache),flush=True)
    check(cfg==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def tests(states,stationary):
    check(len(states)==3 and type(stationary) is bool and all(x in
          ('in_band','would_pull','overstretch_veto','unresolved') for x in states),'invalid state')
    first,end,reset = [k=='in_band' for k in states]
    return dict(reset=reset,original=end,consecutive=first and end,with_wide=first and end and stationary)


def grade(g,n,case):
    check([(q['origin'],q['tick']) for q in case['seq']]==[(TIMES[i],TIMES[j]) for i,j in PAIRS],
          'changed interval')
    wide = case['wide']
    check(peak.screen(wide['pairs'],np.array(wide['axis']))['bracket']==wide['bracket'] and
          wide['negative_controls']==4 and not wide['authority'],'changed earlier optical veto')
    first,last,reset = base.grade(g,n,case)
    check(first['images'][0]==last['images'][0] and reset['images']==[first['images'][1],last['images'][1]]
          and last['geometry']==reset['geometry'] and last['local']==reset['local'],'wrong negative control')
    files = read(DATA/g/'lock.json')
    with np.load(dual.evidence(DATA/g/n,files,'support.npz'),allow_pickle=False) as f:
        tcp,nodes = f['tcp'],f['nodes']
    check(len(nodes)==len(tcp)>=383 and np.array_equal(tcp[381],tcp[382]),'moving terminal pair')
    path = tcp[352:383]
    drift = np.linalg.norm(path[:,:,:,3]-path[0,:,:,3],axis=2)*1000.
    held = np.linalg.norm(nodes[382,4:8][:,[1,14]]-nodes[381,4:8][:,[1,14]],axis=2)*1000.
    def normal(row):
        return row['local']['action']=='in_band' and all(x['action']=='in_band' for x in row['spans'].values())
    methods = {}
    for mode in eye.MODES:
        readings = [x['methods'][mode] for x in (first,last,reset)]
        states = [x['state'] for x in readings]
        methods[mode] = dict(states=states,mm=[x['mm'] for x in readings],tests=tests(states,wide['bracket']))
    return dict(images=[*first['images'],last['images'][1]],wide_images=wide['images'],wide=wide['bracket'],
        history=sha256(path.tobytes()+nodes[352:383].tobytes()+nodes[143].tobytes()).hexdigest(),
        earlier_max_mm=float(drift.max()),remaining_mm=float(drift[-1].max()),held_max_mm=float(held.max()),
        local=last['local'],loaded=last['spans'],normal=normal(last),initial_normal=normal(first),methods=methods)


def metrics(rows):
    def count(selected):
        return dict(n=len(selected),normal=sum(x['normal'] for x in selected),
            anomaly=sum(not x['normal'] for x in selected),
            local_anomaly=sum(x['local']['action']!='in_band' for x in selected))
    summary = dict(total=count(rows),wide=count([x for x in rows if x['wide']]),
        same_class=sum(x['normal']==x['initial_normal'] for x in rows))
    for m in eye.MODES:
        summary[m] = {k:count([x for x in rows if x['methods'][m]['tests'][k]])
                      for k in ('reset','original','consecutive','with_wide')}
    return summary


def summarize(rows):
    check(list(rows)==list(PINS) and all(list(table)==list(dual.SLOTS) for table in rows.values()),
          'missing endpoint')
    seq = [x for table in rows.values() for x in table.values()]
    unique = {}
    for x in seq:
        check(len(set(x['images']+x['wide_images']))==5 and list(x['methods'])==list(eye.MODES)
              and x['normal']==(x['local']['action']=='in_band' and
                  all(y['action']=='in_band' for y in x['loaded'].values()))
              and all(tests(v['states'],x['wide'])==v['tests'] for v in x['methods'].values())
              and 0.<=x['remaining_mm']<=x['earlier_max_mm'],'inconsistent terminal')
        key = (*x['images'],*x['wide_images'],x['history'])
        check(unique.setdefault(key,x)==x,'changed duplicate')
    return dict(views=metrics(seq),unique=metrics(list(unique.values())),histories=len({x['history'] for x in seq}),
        max_material_shift_mm=max(x['held_max_mm'] for x in seq),
        groups={g:metrics(list(v.values())) for g,v in rows.items()},authority=False,qualification=False,
        independent_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and not (OUT/'scores.json').exists(),'unverified optical evidence')
    rows = {g:{n:grade(g,n,q) for n,q in table.items()} for g,table in read(OUT/'predictions.json').items()}
    result = summarize(rows)
    check(cfg==plan() and read(OUT/'lock.json')==lock(OUT),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    predict() if args.predict else score(args.score)
