"""From a single wide shutter, predict the right occluder on independent physical ECM views."""
from pathlib import Path
import sys

import numpy as np

import phase4_grip_sightlines as prior
from phase4_grip_sightlines import (ROOT,HOME,DATA,SLOTS,ARMS,read,sha,emit,check,lock,PARENT,
                                      optical,possible,patch,count)
import phase4_parallax_edge as eye
from phase4_narrow_observer import fingerprint

ID = 'phase4_parallax_screen_v1'
OUT = DATA/ID
PIN = '1c79c33c2af93e27aa1b995e289d9544e213c327d386c216826a7df120216f9f'
BASE = 'phase4_hold_transport_v1'
GROUPS = {'phase4_hold_stations_v1':'1274393f3badf9d35d506c19110e1f8734352c36ec2a2d76cf12081fff71f614',
          'phase4_station_offsets_v1':'695cb22e700141991070a73b2f3d1be53bf13de01c9357e3fc781b2ab1657710'}
RIG = ROOT/'config/instruments/rcm_config.json'
PLAN = ROOT/'config/endoscope/ecm_plan.json'
PROTO = ROOT/'config/learn/markerless_stage2_s2c_v3_7.json'
KEYS = [g+'/'+s for g in [*GROUPS,PARENT] for s in SLOTS]


def rig():
    arm, = [a for a in read(RIG) if a['arm']=='ecm']
    return arm,np.array(read(PLAN)['camera_frame_world'])


def plan():
    p = HOME/prior.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==prior.plan()
          and s==dict(prior.summarize(read(p/'scores.json')),scores=sha(p/'scores.json'),lock=sha(p/'lock.json'))
          and not s['opportunities'],'changed full visibility audit')
    cfg = read(PROTO)
    check(sha(PROTO)=='35d91400dfe1b4fb034c34b3d3c5a10a2548bc76533e229c880bd0d887d36408'
          and cfg['ecm_work']==list(eye.HOME) and cfg['camera_box_deg']==eye.BOUNDS.tolist()
          and cfg['camera']['max_updates']==3 and cfg['camera']['max_step_deg']==eye.ANGLE
          and cfg['camera']['edge_margin_px']==64,'different limits')
    check(sha(HOME/BASE/'lock.json')=='74a13fd582f6cf112b91bd38107e437f692db71b4bbbbc35fed6aa2c0eff102a',
          'changed calibration history')
    sources = [Path(__file__),Path(prior.__file__),Path(eye.__file__),RIG,PLAN,PROTO,
               ROOT/'scripts/vision/phase4_narrow_observer.py']
    for g,pin in GROUPS.items():
        p = HOME/g
        q = p/'observer'
        s = read(q/'summary.json')
        a = read(q/'start.json')
        ref = read(q/'physical.json')
        check(sha(q/'summary.json')==pin and sha(q/'physical.json')==s['mechanics']
              and sha(q/'lock.json')==s['lock'] and sha(q/'scores.json')==s['scores']
              and sha(q/'start.json')==read(q/'lock.json')['start']
              and a['lock']==sha(p/'lock.json') and a['registration']==sha(p/'registration.json')
              and s['physical'] and ref['passed'] and all(ref['records'][k]['passed'] and
              all(z['exact'] for z in ref['records'][k]['exact'].values()) for k in SLOTS),
              'unmatched station history')
        spec = read(p/'registration.json')['sweep']
        check(a['plan']==spec and spec['prior']==sha(HOME/BASE/'lock.json')
              and spec['poses'][0]==list(eye.HOME) and len(spec['poses'])==16,'unexpected views')
    return dict(id=ID,parent=PIN,groups=GROUPS,slots=list(SLOTS),levels=list(eye.LEVELS),
        sources={f.relative_to(ROOT).as_posix():sha(f) for f in sources},
        design='Post hoc after inspecting one home depth profile and the earlier full audit. Use only '
          'the original arrival optical chart and one 70 degree home shutter. Predict the apparent '
          'right foreground edge on four transverse lines via local depth and calibrated RCM parallax. '
          'All 16 views in both historical station sweeps, four slots each. Validate on 120 non-home '
          'views. Compare with zero parallax, errors and worst-level gain of the best predicted view. '
          'Use frozen common stops with their independently verified, identical pre-cut state. '
          'Separately forecast the 72 directions every five degrees at the original V16 second park '
          'with one step out and one back. Three outward steps alone are a diagnostic upper search, '
          'never a returnable excursion. Compare predicted change with actual field motions. '
          'No action input, no data after the first frame in prediction, no qualification. '
          'After sealing forecasts, remeasure actual images, lock image summaries before any material '
          'or support check. Check visibility of actual columns 14..22 and retained contact regions, '
          'the original 0.5 mm search radius and 5 mm depth rule. Report the rightmost column with '
          'at least three possible rows without requiring all intermediate columns. Missing edges '
          'stay unresolved. Require p95 edge error <=0.5 mm and improvement over the static model '
          'on complete non-home coverage to support a directional trial, never authority.')


def file(group,slot,name):
    root = DATA/group
    path = root/slot/name
    check(sha(root/'lock.json')==sha(HOME/group/'lock.json') and
          sha(path)==read(HOME/group/'lock.json')[slot+'/'+name],'wrong input')
    return path


def photo(group,slot,name,digest):
    with np.load(file(group,slot,name),allow_pickle=False) as z:
        check(z.files==['rgb','depth','valid'],'unexpected image')
        arrays = tuple(z[k] for k in z.files)
    check(fingerprint(arrays)==digest and np.array_equal(arrays[1]>0.,arrays[2])
          and arrays[1].shape==eye.SIZE[::-1],'wrong optical shutter')
    return arrays


def anchor(group,slot):
    base = BASE if group in GROUPS else PARENT
    r = read(file(base,slot,'run.json'))['observations']['arrival']
    loaded = r['call']['result']
    check(loaded['observed'] and loaded['bound'] and loaded['digest']==r['digest']
          and r['stamp']==r['shutter']['stamp'] and r['steps']==144,'different optical frame')
    return eye.lines(*(loaded[k] for k in ('front_m','u','v')))


def history(group,slot):
    log = read(file(group,slot,'run.json'))
    if group in GROUPS:
        item = log['stops']['arrival']
        frames = item['stations']
        check(item['steps']==144 and [v['pose'] for v in frames]==read(HOME/group/'registration.json')['sweep']['poses']
              and len(frames)==16,'altered station list')
        return [(i,item['steps'],item['stamp'],v['pose'],np.array(v['cam_R']),np.array(v['cam_t']),
                 'sweep/'+v['wide']['file'],v['wide']['digest']) for i,v in enumerate(frames)]
    rows = []
    for i,tag in enumerate(prior.FIELDS):
        a = log[tag]
        tick,R,t,f = prior.prior.camera(log,tag,list(eye.SIZE[::-1]))
        check(abs(f-eye.F)<.001,'changed lens')
        rows.append((i,tick,a['instant']['stamp'],list(a['instant']['ecm']),R,t,tag+'.npz',a['digest']))
    return rows


def observed_rig(q,R,t):
    A,b = eye.pose(q,*rig())
    check(np.max(abs(A-R))<1.e-7 and np.max(abs(b-t))<1.e-7,'uncalibrated ECM')
    return A,b


def predict_one(key):
    group,slot = key.split('/')
    chart = anchor(group,slot)
    log = read(file(group,slot,'run.json'))
    if group in GROUPS:
        spec = read(HOME/group/'registration.json')['sweep']
        meta = log['stops']['arrival']['stations'][0]['wide']
        check(meta['file']=='00_arrival_wide.npz','not home')
        img = photo(group,slot,'sweep/'+meta['file'],meta['digest'])
        return dict(digest=meta['digest'],old=eye.evaluate(img[1],chart,*rig(),spec['poses']))
    rec = log['field_reference']
    check(rec['instant']['tick']==353 and list(rec['instant']['ecm'])==list(eye.HOME),'wrong field')
    img = photo(group,slot,'field_reference.npz',rec['digest'])
    return dict(digest=rec['digest'],**{k:eye.evaluate(img[1],chart,*rig(),list(eye.grid(n)))
                for k,n in [('roundtrip',1),('outbound',3)]})


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {k:predict_one(k) for k in KEYS}
    check(info==plan(),'changed protocol')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def remeasure(key,pred):
    group,slot = key.split('/')
    chart = anchor(group,slot)
    station = eye.pose(eye.HOME,*rig())
    images = history(group,slot)
    check(images[0][-1]==pred['digest'] and images[0][3]==list(eye.HOME),'different home image')
    if group in GROUPS:
        model = pred['old']
    else:
        # Measured field poses are never supplied to the ranked polar search.
        z = photo(group,slot,images[0][-2],pred['digest'])[1]
        model = eye.evaluate(z,chart,*rig(),[q[3] for q in images])
    outputs = []
    for (index,tick,stamp,q,R,t,path,digest),v in zip(images,model['readings'],strict=True):
        check(v['q']==q,'different view')
        observed_rig(q,R,t)
        rgb,z,ok = photo(group,slot,path,digest)
        here = (chart@station[0].T+station[1]-t)@R
        measured = eye.edges(eye.measure(z,here))
        check(index!=0 or measured==model['initial'],'home changed')
        outputs.append(dict(index=index,tick=tick,stamp=stamp,observed=measured,
            digest=digest,summary=optical(rgb,z,ok)[0],**v))
    return outputs


def replay(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan() and not (OUT/'images.json').exists(),'wrong prediction seal')
    pred = read(OUT/'predictions.json')
    check(list(pred)==KEYS,'omitted case')
    images = {k:remeasure(k,v) for k,v in pred.items()}
    emit(OUT/'images.json',images)
    emit(OUT/'images_lock.json',dict(predictions=pin,images=sha(OUT/'images.json')))
    print('seal',sha(OUT/'images_lock.json'),flush=True)


def grade(key,images,pred):
    group,slot = key.split('/')
    with np.load(file(group,slot,'support.npz'),allow_pickle=False) as data:
        nodes = data['nodes']
    monitor = read(file(group,slot,'result.json'))['monitor']
    check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes).all(),'wrong step count')
    if group in GROUPS:
        with np.load(file(BASE,slot,'support.npz'),allow_pickle=False) as data:
            check(np.array_equal(data['nodes'],nodes),'different calibration state')
    results = []
    for rec,exposure in zip(images,history(group,slot),strict=True):
        i,tick,stamp,q,R,t,path,digest = exposure
        m = monitor[tick-1]
        check((i,tick,stamp,q,digest)==tuple(rec[k] for k in ('index','tick','stamp','q','digest'))
              and m['time_s']==stamp and m['step_before']==tick-1,'unmatched support')
        obs,label,z = optical(*photo(group,slot,path,digest))
        check(rec['summary']==obs,'different optical labels')
        xyz = (nodes[tick-1]-t)@R
        def bracket(pts,kind):
            return count([patch(label,z,p,eye.F,kind) for p in pts])
        sides = {}
        for j,arm in enumerate(ARMS):
            state = m['health'][arm]
            ids = state['retained']
            check(state['state']=='stable' and len(set(ids))==len(ids)>0 and min(ids)>=0 and max(ids)<336,
                  'unreliable contact')
            sides[arm] = dict(outer=bracket(xyz[4:8,(1,22)[j]],1),footprint=bracket(xyz.reshape(-1,3)[ids],2))
        cols = [bracket(xyz[4:8,c],1)['possible'] for c in range(14,23)]
        results.append(dict(index=i,tick=tick,q=q,edge=rec['edge'],observed=rec['observed'],
                            candidates=cols,**sides))
    summary = {}
    for name in ('old','roundtrip','outbound'):
        if name not in pred:
            continue
        choices = pred[name]
        selected = eye.ranked(choices)
        check(selected is not None,'no observable edge')
        row = choices['readings'][selected['index']]
        if name=='roundtrip':
            eye.excursion(row['q'])
        summary[name] = dict(selected,**row,initial=choices['initial'],
                             count=len(choices['readings']),missing=sum(r['edge'] is None for r in choices['readings']))
    return dict(views=results,ranked=summary)


def stats(samples):
    errors,static,exposed = [],[],[]
    for a,b in samples:
        if b['observed'] is not None and b['edge'] is not None:
            errors.extend(np.abs(np.subtract(b['edge'],b['observed'])))
            static.extend(np.abs(np.subtract(a['observed'],b['observed'])))
        exposed.append(max([i+14 for i,n in enumerate(b['candidates']) if n>=3],default=0))
    def summary(data):
        return np.percentile(data,[50,95,100]).tolist() if data else None
    return dict(images=len(samples),complete=len(errors)//len(eye.LEVELS),error_mm=summary(errors),
        static_mm=summary(static),both=sum(all(possible(v[a]) for a in ARMS) for _,v in samples),
        right=sum(possible(v[ARMS[1]]) for _,v in samples),
        all_hidden=sum(v[ARMS[1]]['outer']['blocked']==4 for _,v in samples),
        visible_columns={str(n):exposed.count(n) for n in sorted(set(exposed))})


def summarize(rows):
    check(list(rows)==KEYS,'different population')
    groups = {'sweeps':[],'away':[],'field':[],'selected':[]}
    requests = {}
    for key,r in rows.items():
        field = key.split('/')[0]==PARENT
        photos = r['views']
        check([v['index'] for v in photos]==list(range(5 if field else 16))
              and photos[0]['q']==list(eye.HOME) and photos[0]['observed']==photos[0]['edge']
              and all(len(v['candidates'])==9 and v['candidates'][-1]==v['psm3']['outer']['possible']
                      for v in photos),'incomplete station data')
        items = [(photos[0],v) for v in photos]
        if field:
            groups['field'].extend(items)
            goals = r['ranked']
            for name,n in (('roundtrip',1),('outbound',3)):
                v = goals[name]
                check(v['count']==72 and v['q']==list(eye.grid(n))[v['index']]
                      and v['worst_mm']==float(np.min(np.subtract(v['edge'],v['initial']))),'unbound direction')
            requests[key] = goals
        else:
            selected = r['ranked']['old']
            check(photos[selected['index']]['q']==selected['q'],'wrong selection')
            groups['sweeps'].extend(items)
            groups['away'].extend(items[1:])
            groups['selected'].append(items[selected['index']])
    groups = {k:stats(v) for k,v in groups.items()}
    r = groups['away']
    eligible = bool(r['complete']==r['images']==120 and r['error_mm'][1]<=.5
                    and r['error_mm'][1]<r['static_mm'][1])
    return dict(groups=groups,requests=requests,directional_screen=eligible,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'images_lock.json')==pin and read(OUT/'images_lock.json')==
          dict(predictions=sha(OUT/'lock.json'),images=sha(OUT/'images.json'))
          and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==plan()
          and not (OUT/'scores.json').exists(),'different vision record')
    predictions = read(OUT/'predictions.json')
    photos = read(OUT/'images.json')
    check(list(predictions)==list(photos)==KEYS,'incomplete acquisition')
    rows = {k:grade(k,photos[k],predictions[k]) for k in KEYS}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=sha(OUT/'lock.json'),measurements=pin,scores=sha(OUT/'scores.json')))
    print(result['groups'],result['directional_screen'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1] in ('--replay','--score'),'expected --predict, --replay or --score')
        (replay if sys.argv[1]=='--replay' else score)(sys.argv[2])
