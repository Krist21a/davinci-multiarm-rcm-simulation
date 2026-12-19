"""Trace conflicting HD endpoints on shared rows without using retrospective truth to choose a view."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_static_retry_audit as retry
import phase4_still_pair_audit as still
from phase4_static_retry_audit import (previous,HD,dual,extra_names,exp,flow,prior,detector,
                                       DATA,HOME,ROOT,read,emit,sha,check,SLOTS,lock)

ID = 'phase4_outer_identity_v1'
OUT = DATA/ID
PINS = {retry.ID+'/review_v2':'a0ac415213ad1ff96d751547329adfa587dca87d526c6a9a3580c58779642849',
        still.ID+'/review':'dfd73a36c97decfc49de215b880c193ec0f5f52e1adc3258597b1e5482527a51',
        previous.ID+'/review':'9b017b60cce0bf2a06d843e183cb625872a3f3b60b69c36bdf0bf16943c706e1'}
METHODS = ('surface','tracked')


def plan():
    physical = {}
    for k,pin in PINS.items():
        p,q = HOME/k,DATA/k
        report = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(q/'summary.json') and
              report['scores']==sha(p/'scores.json')==sha(q/'scores.json') and
              report['lock']==sha(q/'lock.json') and lock(q)==read(q/'lock.json'),'changed optical study')
        group = k.split('/')[0]
        if group==previous.ID:
            physical.update({group+'/'+b:s for b,s in report['physical'].items()})
        else:
            physical[group] = report['physical']
    check(list(physical)==[retry.ID,still.ID,*(previous.ID+'/'+k for k in previous.BRANCHES)] and
          all(sha(DATA/g/'lock.json')==pin==sha(HOME/g/'lock.json') for g,pin in physical.items())
          and sha(flow.WORKER)==flow.PIN,'different histories or worker')
    files = [Path(__file__),flow.WORKER,flow.CALIBRATED,*(Path(m.__file__) for m in
             (previous,prior,detector,detector.primary,retry,still,flow,still.attribution,dual))]
    return dict(id=ID,physical=physical,parents=PINS,slots=list(SLOTS),methods=list(METHODS),
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},authority=False,qualification=False,
        independent_trials=0,design='Retrospective exploratory attribution. Keep all 18 static retry views, '
        '4 consecutive near-reference reviews and 24 recovered stage challenge views. The first two '
        'datasets have been inspected for common-row discrepancies. Recompute the four challenge '
        'branches from pixels with the original third-confirm anchor. On identical HD frames compare '
        'the two original methods only when both report at least three rows for columns 1 and 14. '
        'Decompose the original median gap into their median difference on common rows and the residual '
        'due to row choice. Never classify from the intersection. Compare relative outer-point motion '
        'from the loaded view, signed width changes, and distance from the last confirmed view against '
        'the same rows after sealing. Report repeated frames and unique material transitions separately. '
        'Nearer to the prior point is a diagnostic only. Do not replace any reading or overrule a veto.')


def xyz(item):
    x = np.array(item['facts']['xyz'],float)
    check(x.shape==(4,4,3) and np.isfinite(x).all(),'invalid optical endpoint')
    return x[:,[0,2]]*1000.


def distance(x):
    return np.linalg.norm(x[:,1]-x[:,0],axis=1)


def separate(a,b):
    common = sorted(a.keys()&b.keys())
    check(len(a)>=3 and len(b)>=3 and len(common)>=2 and
          set(a)|set(b)<=set(range(4,8)),'insufficient common rows')
    def gap(left,right):
        return float(np.median([a[i] for i in left])-np.median([b[i] for i in right]))
    original,same = gap(a,b),gap(common,common)
    return dict(rows=common,gap_mm=original,shared_mm=same,selection_mm=original-same)


def extract(event,near,tick,digest):
    check(event['ids'][1]==digest and event['ids'][0]!=digest,'unpaired HD frame')
    base = dict(tick=tick,image=digest,source=event['ids'][0],original=prior.evidence(event),
                available=False)
    if 'supplement' not in event:
        return base
    s = event['supplement']
    anchor = event['initial_reply']
    readings = [s['independent'],s['spans']['initial']['measurement']]
    points = [s['direct'],s['spans']['initial']]
    check(all(detector.primary.span(anchor,q)==m for m,q in zip(readings,points,strict=True)),
          'changed widths')
    if not all(m['pair']==[1,14] and len(m['rows'])>=3 for m in readings):
        return base
    loaded,ref = xyz(anchor),xyz(near)
    candidates = [xyz(p) for p in points]
    vectors = [distance(loaded)-distance(x) for x in candidates]
    values = [{r:float(v[r-4]) for r in m['rows']} for m,v in zip(readings,vectors,strict=True)]
    split = separate(*values)
    check(abs(split['gap_mm']-readings[0]['e_out_mm']+readings[1]['e_out_mm'])<1.e-8,'median mismatch')
    shared = []
    for row in split['rows']:
        i = row-4
        a,b = (x[i] for x in candidates)
        check(np.array_equal(a[1],b[1]) and min(a[0,2],a[1,2],b[0,2])>0.,'different inner endpoint')
        shifts = ([float(np.linalg.norm(q[0]-ref[i,0])) for q in (a,b)] if ref[i,0,2]>0 else None)
        shared.append(dict(row=row,gap_mm=float(np.linalg.norm(a[0]-b[0])),near_mm=shifts,
            change_mm=[v[row] for v in values],outer_mm=[(q[0]-loaded[i,0]).tolist() for q in (a,b)]))
    return dict(base,available=True,split=split,shared=shared,methods=readings)


def identity(folder,files,d,key):
    packet = d['observations'][key] if key=='arrival' else d[key]
    x = dual.image(folder,files,key,packet['digest'])
    view = detector.source.select(x[:2],detector.source.axes(detector.CHOICE))
    return detector.source.sensor.optics.fingerprint(view)


def archived(g,n):
    root = DATA/g/n
    files = read(root.parent/'lock.json')
    d = read(dual.evidence(root,files,'run.json'))
    near = d['cycles']['2']['hold']['third_confirm']['reply']['current']
    source = identity(root,files,d,'arrival')
    def item(key,evt,tick):
        check(evt['ids'][0]==source and
              d[key]['sha256']==files[n+'/'+key+'.npz'] and d['third_confirm']['steps']==500,
              'changed temporal origin')
        return extract(evt,near,tick,identity(root,files,d,key))
    if g==still.ID:
        return [item(t,d['still']['views'][t]['transfer'],d[t]['steps']) for t in still.KEYS]
    seq = []
    for i,tag in enumerate(HD):
        h = d['static_retry'][tag]
        keys = [tag,*(a for a,b in extra_names(i))]
        seq.extend(item(k,x['event'],h['tick']) for k,x in zip(keys,[h['initial'],*h['fresh']],strict=True))
    return seq


def replay(ask,g,n,original):
    folder = DATA/g/n
    files = read(folder.parent/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    def image(k):
        item = d['observations'][k] if k=='arrival' else d[k]
        return dual.image(folder,files,k,item['digest'])
    origin,loaded = exp.adjacent.PRIMARY(ask,None,image('arrival'))
    check(loaded['reply']==d['hold']['arrival']['reply'] and d['third_confirm']['steps']==500,
          'wrong loading frame')
    near = d['cycles']['2']['hold']['third_confirm']['reply']['current']
    prev = detector.source.select(image('third_confirm')[:2],detector.source.axes(detector.CHOICE))
    seq = []
    for tag in HD:
        _,_,event = detector.read(ask,origin,prev,image(tag),True)
        x = extract(event,near,d[tag]['steps'],identity(folder,files,d,tag))
        check(x['original']==original[tag]['previous'] and x['tick']==original[tag]['tick']
              and x['source']==loaded['ids'][0],'different challenge replay')
        seq.append(x)
    return seq


def predict():
    cfg = plan()
    rows = {g:{n:archived(g,n) for n in SLOTS} for g in (retry.ID,still.ID)}
    check(not OUT.exists(),'already registered')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    old = read(previous.REPORT/'predictions.json')
    hd = exp.hd
    with (exp.wall.development(),patch.object(hd.hold,'WORKER',flow.CALIBRATED),flow.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for branch in previous.BRANCHES:
            g = previous.ID+'/'+branch
            rows[g] = {n:replay(ask,g,n,old[branch][n]) for n in SLOTS}
            print('replayed',branch,flush=True)
    check(plan()==cfg and sum(len(w) for r in rows.values() for w in r.values())==46,'missing optical input')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def errors(z,actual):
    result = []
    for item in z['shared']:
        i = item['row']-4
        truth = actual[:,i]
        displacement = truth[1,0]-truth[0,0]
        change = float(distance(truth)[0]-distance(truth)[1])
        err = np.linalg.norm(np.asarray(item['outer_mm'])-displacement,axis=1)
        delta = np.asarray(item['change_mm'])-change
        result.append(dict(row=item['row'],actual_change_mm=change,actual_outer_mm=displacement.tolist(),
            outer_error_mm=err.tolist(),width_error_mm=delta.tolist(),near_mm=item['near_mm'],
            gap_mm=item['gap_mm']))
    return result


def grade(g,n,seq):
    root = DATA/g
    files = read(root/'lock.json')
    rotation,centre = still.attribution.depth.prior.previous.work.sensor.validate_camera(
        read(root/'registration.json')['station'])
    with np.load(dual.evidence(root/n,files,'support.npz'),allow_pickle=False) as z:
        nodes,tcp,u = z['nodes'],z['tcp'],z['u']
    rows = []
    for x in seq:
        tick = x['tick']
        frames = nodes[[143,tick-1]]
        actual = 1000.*((frames[:,4:8][:,:,[1,14]]-centre)@rotation)
        widths = distance(actual[0])-distance(actual[1])
        state = sha256(frames.tobytes()).hexdigest()
        arms = 1000.*((tcp[tick-1,:,:,3]-tcp[499,:,:,3])@u)*[-1.,1.]
        item = dict(tick=tick,image=x['image'],geometry=state,arms_mm=arms.tolist(),available=x['available'],
                    original=x['original']['accepted'])
        if x['available']:
            item.update(split=x['split'],errors=errors(x,actual),readings=[])
            for m in x['methods']:
                same = widths[np.array(m['rows'])-4]
                mm = float(np.median(same))
                mad = float(np.median(abs(same-mm)))
                label = ('dispersion' if mad>.15 else 'would_pull' if mm>.12 else
                         'overstretch_veto' if mm<-.12 else 'in_band')
                item['readings'].append(dict(rows=m['rows'],action=m['action'],mm=m['e_out_mm'],
                    actual=label,actual_mm=mm,abs_error_mm=abs(m['e_out_mm']-mm)))
        rows.append(item)
    return rows


def stats(seq):
    seen = [x for x in seq if x['available']]
    pairs = [p for x in seen for p in x['errors']]
    valid = [p for p in pairs if p['near_mm'] is not None and p['near_mm'][0]!=p['near_mm'][1]]
    def median(v):
        q = list(v)
        return float(np.median(q)) if q else None
    def metrics(pts):
        return dict(n=len(pts),median_gap_mm=median(p['gap_mm'] for p in pts),
            displacement_median_mm=[median(p['outer_error_mm'][i] for p in pts) for i in (0,1)],
            width_median_abs_mm=[median(abs(p['width_error_mm'][i]) for p in pts) for i in (0,1)],
            tracked_better=sum(p['outer_error_mm'][1]<p['outer_error_mm'][0] for p in pts))
    methods = {}
    for i,label in enumerate(METHODS):
        v = [x['readings'][i] for x in seen]
        methods[label] = dict(correct=sum(p['action']==p['actual'] for p in v),
            false_quiet=sum(p['action']=='in_band' and p['actual']!='in_band' for p in v),
            abnormal=sum(p['actual']!='in_band' for p in v),
            median_abs_mm=median(p['abs_error_mm'] for p in v))
    return dict(n=len(seq),available=len(seen),images=len({x['image'] for x in seq}),
        states=len({x['geometry'] for x in seq}),metrics=metrics(pairs),methods=methods,
        common_dominant=sum(abs(x['split']['shared_mm'])>abs(x['split']['selection_mm']) for x in seen),
        original_gap_mm=median(abs(x['split']['gap_mm']) for x in seen),
        shared_gap_mm=median(abs(x['split']['shared_mm']) for x in seen),
        selection_gap_mm=median(abs(x['split']['selection_mm']) for x in seen),
        comparable_near=len(valid),near_better=sum(int(np.argmin(p['near_mm'])==np.argmin(
            p['outer_error_mm'])) for p in valid if p['outer_error_mm'][0]!=p['outer_error_mm'][1]),
        by_row={str(i):metrics([p for p in pairs if p['row']==i]) for i in range(4,8)})


def summarize(rows,params):
    check(list(rows)==list(params['physical']) and all(list(group)==list(SLOTS) for group in rows.values()),
          'missing study')
    all_rows = []
    groups = {}
    for g,table in rows.items():
        expected = ([515,516] if g==still.ID else [t for t in previous.TIMES
                    for _ in range(3 if g==retry.ID else 1)])
        for seq in table.values():
            check([x['tick'] for x in seq]==expected and len({x['image'] for x in seq})==len(seq),
                  'missing exposure')
            for x in seq:
                if x['available']:
                    a,b = x['readings']
                    v = x['split']
                    check(v['rows']==sorted(set(a['rows'])&set(b['rows']))==[p['row'] for p in x['errors']]
                          and 2<=len(v['rows'])<=4 and abs(a['mm']-b['mm']-v['gap_mm'])<1.e-8
                          and abs(v['gap_mm']-v['selection_mm']-v['shared_mm'])<1.e-8,
                          'inconsistent decomposition')
        seq = [v for q in table.values() for v in q]
        groups[g] = stats(seq)
        all_rows.extend(seq)
    unique = {}
    for x in all_rows:
        k = (x['image'],x['geometry'])
        check(unique.setdefault(k,x)==x,'inconsistent duplicate')
    check(len(all_rows)==46,'unexpected sample size')
    return dict(views=stats(all_rows),unique=stats(list(unique.values())),groups=groups,
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    params = plan()
    check(read(OUT/'start.json')==params and sha(OUT/'lock.json')==pin and
          read(OUT/'lock.json')==lock(OUT) and not (OUT/'scores.json').exists(),'unsealed observations')
    rows = {g:{n:grade(g,n,seq) for n,seq in table.items()}
            for g,table in read(OUT/'predictions.json').items()}
    result = summarize(rows,params)
    check(plan()==params and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.predict:
        predict()
    else:
        score(args.score)
