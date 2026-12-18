"""Reproduce all direct reads in five development batches before altering flow input alone."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_self_flow as earlier
from phase4_hold_self_flow import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,base,io,source,
                                  SHAPE,CHOICE,physical,evaluate,frame)
import phase4_recovery_reentry as family

ID = 'phase4_flow_depth_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_flow_depth_worker.py'
PINS = dict(family.GROUPS,phase4_support_resume_v2='456bdc10682496bb4c2c39139abea3950640ecad311ac9d8ab41473aa8a62293',
            phase4_inner_paired_v1='47dcd334387dad51ebfd1ca5cb0de9a416ffe26385101e865e95ad0048725443')
KEYS = [n+'/'+s for n in PINS for s in SLOTS]
MODES = ('current','native','calibrated','filtered')
OPERATING = {g:'calibrated' if g in family.GROUPS else 'native' for g in PINS}
SECTIONS = ('entry','second','pause','late')


def plan():
    files = [Path(__file__),WORKER,Path(earlier.__file__),Path(source.__file__),Path(physical.__file__),
             Path(family.__file__),ROOT/'scripts/task/phase4_hold_adjacent.py']
    files.extend(ROOT/p for p in earlier.plan()['sources'] if p.startswith('scripts/'))
    files.extend([ROOT/'scripts/vision/phase4_hold_contour_fit.py',HOME/'phase4_hold_visible_v2/profile.json',
                  WORKER.with_name('phase4_hold_calibrated_worker.py')])
    for n,pin in PINS.items():
        p = HOME/n
        q = p/'recovery'
        s = read(q/'summary.json')
        check(sha(q/'summary.json')==pin and sha(q/'scores.json')==s['scores']
              and sha(q/'lock.json')==s['lock'] and sha(p/'lock.json')==s['physical']
              and sha(p/'registration.json')==read(p/'lock.json')['registration.json']
              and not s['qualification'],'unbound source')
        if n=='phase4_inner_paired_v1':
            check(s['matched']==4 and s['paired_effect'] and not s['independent_trials'],'changed pair')
    files.extend([ROOT/'scripts/task/phase4_return_wall.py',WORKER.with_name('phase4_hold_wall_worker.py')])
    return dict(id=ID,parents=PINS,modes=list(MODES),sections=list(SECTIONS),operating=OPERATING,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Post hoc, all direct comparisons, including original missing and refused cases. '
               'Use the longer paired execution instead of the duplicated V1 prefix. Keep raw '
               'visibility, segmentation, landmark pixels, detector, depth used in lifting and '
               'all decision gates. The failed baseline replication exposed the wall reader overriding '
               'zero-motion calibration. Check uncalibrated, calibrated and flow-only filtered '
               'variants separately. Change only optical-flow network input by a 3x3 depth median '
               'at fully observed windows spanning at most 3 mm, including self-field subtraction. '
               'Require exact current reproduction and rejection of every missing-depth control. '
               'Report both all direct readings and transitions from existing final decisions. '
               'To advance require fewer missing entry reads, more correct reads overall, no '
               'loss of a correct read, no new false pull, missed veto or false normal. Missing '
               'is never correct. No decision authority, new motion, true overstretch challenge or qualification.')


def events(d):
    rows = {}
    for key,record in d['hold'].items():
        f = d['observations'].get(key,d.get(key))
        rows[key] = ('entry' if key in d['observations'] else 'second',record,f)
    for key in d.get('recovery',{}).get('observed',[]):
        f = d[key]
        rows[key] = 'pause',f['event'],f
    for cycle in d['cycles'].values():
        for key,record in cycle['hold'].items():
            check(key not in rows,'duplicate late tag')
            rows[key] = 'late',record,d[key]
    check(list(rows)[:2]==['arrival','confirm'] and rows['arrival'][2]['steps']==144,
          'missing loaded source')
    return rows


def direct(event,group):
    reply = event.get('initial_reply',event['reply'])
    if group=='pause':
        reply = dict(reply,current=reply['current']['baseline'])
    return reply


def compare(ask,pair):
    item = earlier.compare(ask,pair)
    item['filtered']['alignment'] = CHOICE
    return item


def absent(ask,pair):
    item = compare(ask,pair)
    for m in MODES[1:]:
        check((item[m]['current'] or item[m])['measurement']['action']=='missing','missing depth accepted')
    return True


def verify(item):
    earlier.verify(item)
    traces = item['trace']
    earlier.verify(dict(native=item['calibrated'],calibrated=item['filtered'],
        trace=None if traces is None else dict(native=traces['calibrated'],calibrated=traces['filtered'])))


def replay(ask,key):
    p,files,d = base.history(key)
    records = {}
    for tag,(group,event,f) in events(d).items():
        now = frame(p,files,tag,f)
        if tag=='arrival':
            ref = now
        ids = [source.sensor.optics.fingerprint(a) for a in (ref,now)]
        check(ids==event['ids'],'different direct pair '+key+'/'+tag)
        result = compare(ask,(ref,now))
        check(result[OPERATING[p.parent.name]]==direct(event,group),'different direct reading '+key+'/'+tag)
        verify(result)
        records[tag] = dict(result,ids=ids)
        if tag=='confirm':
            zero = np.zeros_like(ref[1])
            controls = [absent(ask,((ref[0],zero),now)),absent(ask,(ref,(now[0],zero)))]
    return dict(records=records,controls=controls)


def predict():
    spec = plan()
    check(not OUT.exists(),'already evaluated')
    outputs = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),io.channel(
            source.sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        blank = np.zeros((*SHAPE,3),np.uint8)
        zero = np.zeros(SHAPE,np.float32)
        absent(ask,((blank,zero),(blank+1,zero)))
        for key in KEYS:
            outputs[key] = replay(ask,key)
            print(key,len(outputs[key]['records']),flush=True)
    check(plan()==spec,'changed inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    emit(OUT/'predictions.json',outputs)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    check(list(raw)==KEYS,'different studies')
    rows = {}
    for key,packet in raw.items():
        p,files,d = base.history(key)
        series = events(d)
        check(list(packet['records'])==list(series) and packet['controls']==[True,True],
              'missing records or depth controls')
        for name in ('support.npz','result.json'):
            check(sha(p/name)==files[p.name+'/'+name],'changed geometry')
        with np.load(p/'support.npz',allow_pickle=False) as pack:
            nodes = pack['nodes']
        monitor = read(p/'result.json')['monitor']
        check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes).all(),'bad material')
        group = rows[key] = {}
        for tag,(section,event,f) in series.items():
            i = f['steps']-1
            item = packet['records'][tag]
            check(143<=i<len(nodes) and monitor[i]['time_s']==f['stamp']
                  and item['ids']==event['ids'] and item[OPERATING[p.parent.name]]==direct(event,section),'unbound direct')
            verify(item)
            measurements = {m:evaluate(item[m],nodes[143],nodes[i]) for m in MODES[1:]}
            chosen = event['reply']['current'] or event['reply']
            m = chosen['measurement']
            final = physical.grade(m,nodes[143],nodes[i])
            counts = [item[m].get('filter',{}).get('cycle') for m in MODES[1:]]
            group[tag] = dict(measurements,section=section,tick=i+1,cycle=counts,
                              current=measurements[OPERATING[p.parent.name]],
                              distinct=item['native']!=item['calibrated'],
                              final=dict(action=m['action'],actual=final))
    return rows


def correct(value):
    return bool(value['actual'] and value['actual']['agrees'])


def risk(item):
    v = item['actual']
    return dict(false_normal=bool(v and not v['agrees'] and item['action']=='in_band'),
        missed_veto=bool(v and v['action']=='overstretch_veto' and item['action'] in ('in_band','would_pull')),
        false_pull=bool(v and not v['agrees'] and item['action']=='would_pull'))


def summarize(rows):
    check(list(rows)==KEYS and all(list(v)[:2]==['arrival','confirm'] for v in rows.values()),
          'incomplete histories')
    all_rows = [x for v in rows.values() for x in v.values()]
    by_section = {}
    for section in (*SECTIONS,'all'):
        subset = [x for x in all_rows if section=='all' or x['section']==section]
        group = by_section[section] = dict(n=len(subset))
        for method in (*MODES,'final'):
            values = [x[method] for x in subset]
            group[method] = dict(correct=sum(map(correct,values)),counts=dict(Counter(x['action'] for x in values)),
                 **{k:sum(risk(x)[k] for x in values) for k in risk(values[0])})
        for source_name in ('current','final'):
            group[source_name].update(improved=sum(correct(x['filtered']) and not correct(x[source_name]) for x in subset),
                   lost=sum(not correct(x['filtered']) and correct(x[source_name]) for x in subset),
                   added_risk=sum(any(v and not risk(x[source_name])[k] for k,v in risk(x['filtered']).items())
                                  for x in subset))
    def missing(m):
        return by_section['entry'][m]['counts'].get('missing',0)
    a = by_section['all']
    eligible = all(missing('filtered')<missing(m) and a['filtered']['correct']>a[m]['correct']
                   and not a[m]['lost'] and not a[m]['added_risk'] for m in ('current','final'))
    distinct = {g:sum(v['distinct'] for k,r in rows.items() if k.startswith(g+'/') for v in r.values()) for g in PINS}
    return dict(sections=by_section,distinct=distinct,episodes=len(rows),depth_controls=2*len(rows),eligible=eligible,
                authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed inputs')
    scores = grade(read(OUT/'predictions.json'))
    result = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,scores=sha(OUT/'scores.json'),lock=pin))
    print(result['sections']['all'],result['eligible'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
