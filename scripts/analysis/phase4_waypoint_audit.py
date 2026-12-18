"""Optical-only ramp replay, followed by independent shutter, motion and material checks."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_waypoint_observer as passive
from phase4_waypoint_observer import check,previous
from phase4_hold_adjacent import span
import phase4_post_hold as physical

audit = previous.audit
live,old = audit.live,audit.old
RECOVERY = audit.recovery
SHUTTER,LENS = old.shutter.validate,audit.session.s.session


def sequence(d):
    passive_keys = d.get('waypoints',[])
    active_keys = d.get('recovery',{}).get('observed',[])
    n = len(passive_keys)
    check(n<=passive.PASSIVE and n+len(active_keys)<=passive.BUDGET
          and passive_keys==['waypoint_'+str(i+1) for i in range(n)]
          and active_keys==['recovery_'+str(i+n) for i in range(len(active_keys))]
          and (not active_keys or n in (0,passive.PASSIVE))
          and set(passive_keys+active_keys)=={k for k in d if k.startswith(('waypoint_','recovery_'))},
          'missing or changed camera sequence')
    return passive_keys,active_keys


def cumulative(history):
    """Never reset the reference, bridge a loss or take a median of different material rows."""
    missing = dict(action='missing',usable=False,pair=None,rows=[],e_out_mm=None,MAD_out_mm=None,
                   ref_mm=[],cur_mm=[])
    if not history or any(m['action'] in ('missing','dispersion') for m in history):
        return missing
    common = sorted(set.intersection(*(set(m['rows']) for m in history)))
    if len(common)<3:
        return missing
    check(all(m['pair']==[1,14] and m['usable'] for m in history),'changed support pair')
    ref = np.array([history[0]['ref_mm'][history[0]['rows'].index(i)] for i in common])
    now = ref.copy()
    for m in history:
        indices = [m['rows'].index(i) for i in common]
        now -= np.asarray(m['ref_mm'])[indices]-np.asarray(m['cur_mm'])[indices]
        if not np.isfinite(now).all() or np.any((now<8.)|(now>18.)):
            return missing
        delta = ref-now
        value = float(np.median(delta))
        mad = float(np.median(abs(delta-value)))
        decision = physical.action(value,mad)
        if decision=='dispersion':
            return missing
    return dict(action=decision,usable=True,pair=[1,14],rows=common,e_out_mm=value,MAD_out_mm=mad,
                ref_mm=ref.tolist(),cur_mm=now.tolist())


def one(folder,files,ask):
    d = previous.read(folder/'run.json')
    steps,keys = sequence(d)
    result = dict(live={},measurements={})
    if not steps and not keys:
        return result

    def frame(tag):
        name = folder.name+'/'+tag+'.npz'
        pixels = old.frame(folder,tag,files[name])
        row = d['observations'][tag] if tag=='arrival' else d[tag]
        check(old.optics.fingerprint(pixels)==row['digest'] and np.array_equal(pixels[1]>0,pixels[2]),
              'wrong recovery pixels')
        for a in pixels:
            a.flags.writeable = False
        return pixels

    def read(ref,pixels):
        _,event = live.measurement(ask,ref,pixels)
        reply = event['reply']
        m = reply['current']['measurement']
        check(m==span(reply,reply['current']),'different width')
        return event

    ref,base = live.measurement(ask,None,frame('arrival'))
    check(base['reply']==d['hold']['arrival']['reply'] and base['ids']==d['hold']['arrival']['ids'],
          'wrong optical reference')
    parked = frame('second_park')
    direct = read(ref,parked)
    saved = d['hold']['second_park']
    check(direct['ids']==saved['ids'] and direct['reply']==saved.get('initial_reply',saved['reply']),
          'different return')
    # The corrected online span may have been independently bridged at the park.
    start = saved['reply']['current']['measurement']
    check(start==span(saved['reply'],saved['reply']['current']) and start['action']=='in_band',
          'not at accepted return')
    chain = [start]
    grid = live.source.axes(live.CHOICE)
    prior = live.source.select(parked[:2],grid)
    for tag in steps+keys:
        pixels = frame(tag)
        a,b = read(ref,pixels),read(prior,pixels)
        if tag in keys:
            result['live'][tag] = a
        check(a['ids'][1]==b['ids'][1] and a['ids'][0]==base['ids'][0],'wrong optical pair')
        chain.append(b['reply']['current']['measurement'])
        result['measurements'][tag] = dict(direct=a,adjacent=b,integrated=cumulative(chain))
        prior = live.source.select(pixels[:2],grid)
    return result


def score_measurements(d,packets,nodes):
    steps,keys = sequence(d)
    check(list(packets)==steps+keys,'missing replay')
    rows = {}
    last = 352
    digest = d.get('hold',{}).get('second_park',{}).get('ids',[None,None])[1]
    for tag,item in packets.items():
        i = d[tag]['before']['tick']-1
        a,b = item['direct'],item['adjacent']
        check(a['ids'][0]==d['hold']['arrival']['ids'][0] and b['ids']==[digest,a['ids'][1]]
              and len(set(a['ids']+b['ids']))==3 and last<i<len(nodes),'different ramp pair')
        digest = a['ids'][1]
        def width(index):
            x = nodes[index,4:8]
            return 1000.*np.linalg.norm(x[:,1]-x[:,14],axis=1)
        def measure(m,origin):
            truth = physical.grade(m,nodes[origin],nodes[i])
            return dict(action=m['action'],mm=m['e_out_mm'],rows=m['rows'],truth=truth)
        def observe(event,origin):
            v = event['reply']
            return dict(measure(v['current']['measurement'],origin),filters=v['filter'])
        delta = width(143)-width(i)
        actual = float(np.median(delta))
        rows[tag] = dict(tick=i+1,actual_mm=actual,actual_action=physical.action(
            actual,float(np.median(abs(delta-actual)))),direct=observe(a,143),adjacent=observe(b,last),
            integrated=measure(item['integrated'],143))
        last = i
    return rows


def recovery(d,r,repeated,nodes,tcp,u,case):
    steps,keys = sequence(d)
    source = d.get('recovery',{})
    events = source.get('events',[])
    n = len(steps)
    check(n==sum(e['step_m']<0 and e['readback'] and e['kind']==audit.ARMS[-1] for e in events)
          and list(repeated['live'])==keys,'missing waypoint readback')
    if 'fixture_end' in source:
        check(2*n==source['fixture_end'],'unobserved motion')
    for j,tag in enumerate(steps,1):
        f = d[tag]
        tick = 353+12*j
        stamp = r['monitor'][tick-1]['time_s']
        cam = d['third']['sensor']
        expected = asdict(audit.optical.Instant(j,tick,stamp,cam,True,True,2))
        pair = events[2*j-2:2*j]
        check(f['before']==f['after']==expected and f['stamp']==stamp and f['steps']==tick
              and f['consumed'] is False and len(pair)==2 and f['capture_ms']>0.
              and f['arms']['psm2']==d['third']['guards'][-1]['arms']['psm2']
              and all(v['accepted'] and v['readback'] and v['end']==tick and v['last']==12*j
                      and v['step_m']==-.0003 for v in pair),'unbound passive shot')
        SHUTTER(f['shutter'],cam,stamp,20+j,'work')
        LENS(f['lens'],20+j)
    check(len({d[t]['digest'] for t in steps+keys})==len(steps)+len(keys),'reused recovery image')

    def shutter(shot,cam,stamp,serial,role):
        check(21<=serial<=20+len(keys) and role=='work','wrong relative shutter')
        SHUTTER(shot,cam,stamp,serial+n,role)

    def lens(info,serial):
        LENS(info,serial+n)

    # The V7 grader enumerates live frames. Check their actual shutter serials after the passive prefix.
    with patch.object(old.shutter,'validate',shutter),patch.object(audit.session.s,'session',lens):
        result = RECOVERY(d,r,repeated['live'],nodes,tcp,u,case)
    return dict(result,passive=n,ramp_views=score_measurements(d,repeated['measurements'],nodes))


def summarize(rows,batch):
    report = previous.summarize(rows,batch)
    views = [v for r in rows.values() for tag,v in r['recovery']['ramp_views'].items()
             if tag.startswith('waypoint_')]
    check(len(views)==sum(r['recovery']['passive'] for r in rows.values()),'different waypoint count')
    def stats(method):
        entries = [v[method] for v in views]
        return dict(actions=dict(Counter(v['action'] for v in entries)),
                    matched=sum(bool(v['truth'] and v['truth']['agrees']) for v in entries))
    return dict(report,waypoint_count=len(views),waypoint_results={k:stats(k) for k in
        ('direct','adjacent','integrated')},waypoint_audit=previous.sha(Path(__file__)))
