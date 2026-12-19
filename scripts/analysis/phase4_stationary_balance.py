"""Cross-check both actual grasper positions and repeated material histories, after optical locking."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_stationary_support_confirmation as paired
from phase4_stationary_support_confirmation import ROOT,HOME,DATA,LIVE,study,check,sha,read
from phase4_stationary_support_audit import prior,eye,SLOTS,NEW,emit

ID = 'phase4_stationary_balance_v1'
OUT = DATA/ID
GROUPS = (*prior.GROUPS,NEW,LIVE)
HISTORY = HOME/prior.ID
FRESH = DATA/LIVE/'dual'


def plan():
    paired.transfer()
    check(sha(HISTORY/'summary.json')==study.PINS[prior.ID] and
          sha(HISTORY/'scores.json')==read(HISTORY/'summary.json')['scores'],
          'unverified past exposures')
    cfg = read(paired.PROTOCOL)
    sources = (Path(__file__),Path(study.__file__),Path(paired.__file__),Path(prior.material.__file__),
               Path(eye.__file__),paired.PROTOCOL)
    return dict(id=ID,series=list(GROUPS),slots=list(SLOTS),calibration=cfg['calibration'],
        historical=paired.HISTORY,paired_protocol=paired.PIN,physical={
            k:sha(HOME/k/'lock.json') for k in GROUPS[:-1]},
        inputs={q.relative_to(ROOT).as_posix():sha(q) for q in sources},
        design='Secondary descriptive audit. For every historical and new synchronous instant, '
        'use the same loaded material checks and parked whole change, plus both projected tool '
        'changes within the original 0.12 mm band. Compare the frozen local, width and joint evidence. '
        'Report exclusions due to movement of either tool, repeated material triplets, paired '
        'views and distinct material triplets absent from previous series. A triplet is not an '
        'independent trial. No new control or parameter adjustment.')


INITIAL = '4bfc9b5e9bc3d3ef200d1abcd373fa35905d0b24fff80f328d8445cca35c4b12'


def corrected():
    check(sha(OUT/'start.json')==INITIAL,'changed original registration')
    original = read(OUT/'start.json')
    spec = plan()
    key = Path(__file__).relative_to(ROOT).as_posix()
    check(dict(original,inputs=dict(original['inputs'],**{key:sha(Path(__file__))}))==spec,
          'protocol amendment must not change the study')
    return dict(original=INITIAL,plan=spec,
                correction='Read the existing visual seal key start, which is not a filename.')


def start():
    spec = corrected()
    check(not (FRESH/'scores.json').exists(),'post-score registration')
    check(not (OUT/'checked.json').exists(),'repeated amendment')
    emit(OUT/'checked.json',spec)
    print('seal',sha(OUT/'checked.json'),flush=True)


def displacement(tcp,u,base,t):
    check(0<base<t<=len(tcp) and tcp.shape[1:]==(2,3,4) and u.shape==(3,)
          and abs(np.linalg.norm(u)-1.)<1.e-6,'invalid bilateral sample')
    x = 1000.*((tcp[t-1,:,:,3]-tcp[base-1,:,:,3])@u)*[1.,-1.]
    check(np.isfinite(x).all(),'nonfinite motion')
    return x.tolist()


def inspect(group,name,raw,rows,manifest):
    live = group==LIVE
    origin = 353 if live else raw['origin']
    label = 'rows' if live else 'frames'
    source = DATA/group
    trace = source/name/'support.npz'
    check(sha(source/'lock.json')==manifest and sha(trace)==read(source/'lock.json')[name+'/support.npz'],
          'unbound support data')
    with np.load(trace,allow_pickle=False) as f:
        nodes,tcp,u = f['nodes'],f['tcp'],f['u']
    check(origin==(463 if group==NEW else 353) and len(nodes)==len(tcp),'wrong starting pose')
    records = []
    for i,(x,y) in enumerate(zip(raw[label],rows,strict=True)):
        t = x['tick']
        a,b,c = nodes[[143,origin-1,t-1]]
        history = sha256(np.stack([a,b,c]).tobytes()).hexdigest()
        pair = x['images'] if live else raw['images'][3+i*2:5+i*2]
        d = displacement(tcp,u,origin,t)
        relative,absolute = prior.material.spans(b,c),prior.material.spans(a,c)
        check(history==x['geometry' if live else 'history'] and t==y['tick'] and len(pair)==2
              and pair[0]==y['images'][1] and relative==x['relative'] and
              absolute==x['loaded' if live else 'absolute'] and (not live or d==x['inward_mm']),
              'different material, pose or image')
        proof = study.validate(y,relative,absolute,d)
        check(y['reference']==(proof['reference'] if live else all(
              v for k,v in proof['required'].items() if k!='arms')),'different stationary score')
        moved = [abs(mm)>.12 for mm in d]
        records.append(dict(tick=t,history=history,views=pair,arms=d,moved=moved,
            quiet_change=proof['required']['full_change'],chords=all(proof['required'][k] for k in
            ('full','left','right')),reference=proof['reference'],consistent=y['consistent']))
    return records


def metrics(items):
    for x in items:
        check(x['moved']==[abs(v)>.12 for v in x['arms']] and len(x['moved'])==2 and
              x['reference']==(x['chords'] and x['quiet_change'] and not any(x['moved'])),
              'changed bilateral reference')
    widths = [x for x in items if x['quiet_change']]
    moving = [x for x in widths if any(x['moved'])]
    methods = {}
    for m in eye.METHODS:
        hits = [x for x in items if x['consistent'][m]]
        correct = sum(x['reference'] for x in hits)
        methods[m] = dict(true=correct,false=len(hits)-correct,missed=sum(x['reference'] for x in items)-correct,
                          moving_accepted=sum(any(x['moved']) for x in hits))
    return dict(n=len(items),unique_material=len({x['history'] for x in items}),
        unique_pairs=len({tuple(x['views']) for x in items}),quiet_change=len(widths),
        moving_despite_quiet=len(moving),single_moving=sum(sum(x['moved'])==1 for x in moving),
        excluded_by_arms=sum(x['chords'] for x in moving),normal=sum(x['reference'] for x in items),
        methods=methods)


def summarize(rows):
    check(list(rows)==list(GROUPS) and all(list(items)==list(SLOTS) for items in rows.values()),
          'missing series')
    def flatten(groups):
        return [x for k in groups for records in rows[k].values() for x in records]
    old = flatten(GROUPS[:-1])
    new = flatten([LIVE])
    past = {x['history'] for x in old}
    images = {tuple(x['views']) for x in old}
    calib = read(paired.PROTOCOL)['calibration']
    seen = {x['history'] for x in flatten(calib)}
    check(len(old)==104 and len(flatten(calib))==77 and new,'missing exposures')
    return dict(history=metrics(old),current=metrics(new),
        repeated_material=sum(x['history'] in past for x in new),
        repeated_pairs=sum(tuple(x['views']) in images for x in new),
        unseen_material=metrics([x for x in new if x['history'] not in past]),
        outside_calibration=metrics([x for x in old+new if x['history'] not in seen]),
        groups={g:metrics(flatten([g])) for g in GROUPS},
        authority=False,independent_trials=0,qualification=False)


def score(pin,secondary):
    u = study.OUT
    manifest = read(OUT/'checked.json')['plan']
    evidence = read(u/'summary.json')
    check(sha(OUT/'checked.json')==pin and read(OUT/'checked.json')==corrected()
          and sha(u/'summary.json')==secondary
          and sha(u/'scores.json')==evidence['scores'] and sha(FRESH/'summary.json')==evidence['paired']
          and sha(FRESH/'scores.json')==read(FRESH/'summary.json')['scores']
          and sha(FRESH/'lock.json')==read(FRESH/'summary.json')['lock']
          and sha(FRESH/'start.json')==read(FRESH/'lock.json')['start']
          and not (OUT/'scores.json').exists(),'unsealed study')
    source = read(HISTORY/'scores.json')
    source[LIVE] = read(FRESH/'scores.json')
    labels = read(u/'scores.json')
    locks = dict(manifest['physical'])
    locks[LIVE] = read(FRESH/'start.json')['physical']
    rows = {k:{n:inspect(k,n,source[k][n],labels[k][n],locks[k]) for n in SLOTS} for k in GROUPS}
    summary = summarize(rows)
    check(manifest==plan() and sha(u/'summary.json')==secondary,'changed evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,start=INITIAL,checked=pin,stationary=secondary,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--score',nargs=2)
    opt = parser.parse_args()
    if opt.start:
        start()
    else:
        score(*opt.score)
