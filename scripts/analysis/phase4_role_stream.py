"""Separate the live role clocks from independent optical replay and closed WORK motion."""
import math
from statistics import median
from unittest.mock import patch

import phase4_first_stage_audit_v2 as work
import phase4_hold_transport_audit as transport
import phase4_station_roles as roles
from phase4_station_roles import (ROLES,SLOTS,read,sha,emit,check,sensor,visibility,pair,series,aggregate,
                                  host,grade_read)
from phase4_hold_stations import timely


def calibrated_motion(exp,pin):
    original = work.original.mechanics
    def mechanics(folder,log,result,batch):
        # Each allowed terminal stop has its own measured, preregistered home pose.
        order = list(log['observations'])
        check(order and order==list(exp.old.control.ORDER[:len(order)]) and batch['station']==exp.CAL['initial'],
              'unregistered terminal pose')
        target = exp.expected(order[-1])
        check(log['station_audit']==target,'terminal pose mismatch')
        return original(folder,log,result,dict(batch,station=target))
    with patch.object(work.control,'Sequence',exp.Calibrated),patch.object(work.original,'mechanics',mechanics):
        work.score(exp,pin)


def profile(exp,meta,stop,num):
    reply = meta['shutter']
    exp.camera.validate(reply,stop['sensor'],stop['stamp'],num)
    parts = meta['parts_ns']
    check(len(parts)==4 and all(type(p) is int and p>0 for p in parts)
          and sum(parts)*1.e-6==meta['acquisition_ms'],'uncounted acquisition time')
    ns = {k:v*1.e-6 for k,v in zip(('issue','capture','conversion','binding'),parts,strict=True)}
    return dict(ms=meta['acquisition_ms'],host=ns,
                sensor={k:1000.*v for k,v in reply['seconds'].items()})


def entry_equal(a,b):
    def content(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms')}
    return (content(a['row'])==content(b['row']) and a['narrow']['result']==b['narrow']['result']
            and all(a[k]==b[k] for k in ('input_sha','stamp','wide_digest','committed')))


def one(exp,name,plan,lens,selection):
    offline = roles.one(exp,name,plan,lens,selection)
    track,first,detail = roles.frames(exp,name,plan)
    source = read(exp.REPORT/(name+'.json'))
    log = read(exp.OUT/name/'run.json')
    stops = log['stops']
    motions = log['observations']
    check(list(stops)==[t for t in motions if t in ROLES] and list(stops)==list(track)
          and bool(stops) and log['restored'] is True,'wrong role history')
    rows = {}
    nr = 0
    entry = None
    for tag,stop in stops.items():
        row = motions[tag]
        known = exp.CAL['stops'][tag]
        check(stop['stamp']==row['stamp'] and stop['steps']==row['steps'] and stop['sensor']==row['shutter']['sensor']
              and stop['jaws']==row['jaws'] and stop['q']==row['q'] and ('entry' in stop)==(tag=='arrival')
              and known['home']==dict(cam_R=stop['return_R'],cam_t=stop['return_t'])
              and stop['return_ms']>0.,'mismatched WORK or home pose')
        exposures = {}
        overhead = stop['return_ms']
        for view,(index,lenses) in zip(stop['stations'],exp.order(tag),strict=True):
            check(known['views'][index-1]=={k:view[k] for k in ('cam_R','cam_t')}
                  and view['command_ms']>0. and view['guards_ms']>0.,'unregistered view')
            overhead += view['command_ms']+view['guards_ms']
            for kind in lenses:
                check(exp.camera.KEYS[nr]==(tag,index,kind),'shutter order')
                nr += 1
                key = 'hold' if index==1 else kind
                exposures[key] = profile(exp,view[kind],stop,nr)
                overhead += exposures[key]['ms']
        live = stop['hold']
        matched = transport.agrees(live,source['rows'][tag],[v[0] for v in pair(track,tag)])
        item = visibility.inspect(live['current'] or live)
        overhead += live['ms']
        if tag=='arrival':
            e = stop['entry']
            check(0.<=e['prep_ms']<=e['wide_ms'] and e['full_ms']>=e['total_ms']
                  and math.isfinite(e['full_ms']),'unaccounted READ')
            entry = grade_read(e,first,detail,selection)
            entry.update(matched=entry_equal(e,source['entry']),full_ms=e['full_ms'])
            overhead += e['full_ms']
        check(math.isfinite(stop['elapsed_ms']) and stop['elapsed_ms']>=overhead,
              'partial visit timing')
        rows[tag] = dict(ms=live['ms'],action=item['action'],error=item['error'],mad=item['mad'],
                         rows=item['rows'],staging=live.get('staging') is not None,
                         matched=matched,exposures=exposures,elapsed_ms=stop['elapsed_ms'],
                         return_ms=stop['return_ms'],unassigned_ms=stop['elapsed_ms']-overhead)
    live = dict(series(rows),rows=rows,entry=entry,control_ms=offline['control_ms'])
    return dict(live=live,replay=offline)


def stats(values):
    seq = list(values)
    return dict(count=len(seq),median_ms=median(seq) if seq else None,maximum_ms=max(seq,default=None),
                timely=sum(timely(v) for v in seq))


def clocks(rows,key):
    shots = [r['exposures'][key] for r in rows if key in r['exposures']]
    result = stats(s['ms'] for s in shots)
    for group in ('host','sensor'):
        result[group] = {k:stats(s[group][k] for s in shots) for k in (shots[0][group] if shots else ())}
    return result


def summarize(cfg,data,motion,baseline):
    check(list(data)==SLOTS and len(SLOTS)==4,'incomplete batch')
    pose = dict(hold=cfg['poses'][1],entry=cfg['poses'][2])
    live,replay = [aggregate({n:r[k] for n,r in data.items()},pose) for k in ('live','replay')]
    rows = [v for rec in data.values() for v in rec['live']['rows'].values()]
    entry = [r['live']['entry'] for r in data.values() if r['live']['entry'] is not None]
    profiles = {k:clocks(rows,k) for k in ('hold','wide','narrow')}
    matched = sum(v['matched'] for v in rows)
    paired = sum(q['matched'] for q in entry)
    visits = stats(v['elapsed_ms'] for v in rows)
    optical = (matched==live['holds']==replay['holds']==32 and paired==len(entry)==4
               and all(r['both'] and r['near']==16 and r['under_200_pair']==4 for r in (live,replay)))
    acquired = (all(profiles[k]['count']==profiles[k]['timely']==n for k,n in
                    (('hold',32),('wide',4),('narrow',4))) and profiles['narrow']['median_ms']<baseline)
    valid = (motion['passed'] and motion['shots']==motion['replayed']==motion['timely']==36
             and motion['support_steps']==828 and motion['static_passed']==8 and not motion['closures'])
    return dict(live=live,replay=replay,matched=matched,matched_pairs=paired,profiles=profiles,
                visits=visits,prior_narrow_ms=baseline,work_ok=valid,optical_ok=optical,acquisition_ok=acquired,
                passed=valid and optical and acquired and visits['timely']==32,
                motion_scope='closed WORK only',qualification=False,authority=False,new_families=0)


def run(exp,pin,score):
    plan = roles.verify_outputs(exp,pin) if score else roles.verified(exp,pin)
    lens = sensor.color.Response(plan['plan']['response'],.30)
    with patch.object(visibility.first,'packet',visibility.packet):
        if not score:
            return roles.predict(exp,plan,lens)
        _,selection = host.parameters()
        scores = {n:one(exp,n,plan,lens,selection) for n in SLOTS}
    calibrated_motion(exp,plan['lock'])
    motion = exp.OUT/'audit/summary.json'
    check(sha(exp.OUT/'audit/scores.json')==read(motion)['scores'] and read(motion)['lock']==plan['lock'],
          'different WORK score')
    prior = read(exp.REPLAY/'physical.json')['times']['narrow']['median_ms']
    report = summarize(plan['plan'],scores,read(motion),prior)
    check(roles.verify_outputs(exp,pin)==plan,'changed while grading')
    out = exp.REPORT
    emit(out/'scores.json',scores)
    emit(out/'summary.json',dict(report,lock=pin,scores=sha(out/'scores.json'),motion=sha(motion)))
    print({k:v for k,v in report.items() if k not in ('live','replay','profiles')},flush=True)
    print('acquisition',{k:(v['count'],v['timely'],v['median_ms']) for k,v in report['profiles'].items()},
          'near',report['live']['near'],'paired',report['live']['paired'],flush=True)
