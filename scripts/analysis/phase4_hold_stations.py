"""Post-seal attribution of the same fixed pose to both HOLD and entry availability."""
from argparse import ArgumentParser
from collections import Counter
import math
from unittest.mock import patch

import phase4_station_observe as sensor
from phase4_station_observe import (OUT,REPORT,SLOTS,ROLES,read,emit,check,sha,rig,host,review,
                                    visibility,pair,LENS,optics)
import phase4_station_physical as physical

NEAR = ROLES[3:7]


def timely(*times):
    check(all(type(t) in (float,int) and math.isfinite(t) and t>=0. for t in times),'invalid timing')
    return max(times)<=200.


def grade_read(item,frame,arrays,selection):
    meta,_ = frame
    wide = item['row']
    call = item['narrow']
    obs = call['result']
    check((wide['state'],wide['epoch'],wide['tick'])==('READ',0,1)
          and item['stamp']==meta['stamp'] and item['wide_digest']==meta['digest']
          and item['committed'] is False and obs['initial'] is True and not obs['previous_supported']
          and obs['digest']==optics.fingerprint(arrays) and obs['digest']!=meta['digest']
          and item['wide_ms']>=item['transfer_reply_ms'] and item['narrow_ms']>=call['ms']
          and item['total_ms']+1.e-6>=item['wide_ms']+item['narrow_ms'],'unpaired READ evidence')
    wide_time = timely(item['wide_ms'],item['transfer_reply_ms'],wide['wall_ms'])
    narrow_time = timely(call['ms'],item['narrow_ms']) and not call['late']
    expected = review.optics.decide(obs,selection)
    check(all(obs[k]==v for k,v in expected.items()),'changed narrow verdict')
    wide_ok = (wide['action']==wide['raw_action']==wide['certificate']=='UNCUT'
               and wide['s_hat_mm'] is None and wide['interval_mm'] is None)
    narrow_ok = (obs['decision']==obs['wall']=='UNCUT' and obs['prefix']==0 and obs['bound'] is True
                 and obs['mm'] is None and obs.get('bounds_mm') is None and type(obs['features']) is list
                 and len(obs['features'])==16 and all(math.isfinite(x) for x in obs['features']))
    return dict(wide=wide['action'],reason=wide['reason'],wide_ok=wide_ok,narrow=obs['decision'],
                narrow_ok=narrow_ok,wall=obs['wall'],prefix=obs['prefix'],wide_ms=item['wide_ms'],
                narrow_ms=item['narrow_ms'],total_ms=item['total_ms'],wide_time=wide_time,narrow_time=narrow_time,
                combined=timely(item['total_ms']),passed=wide_ok and narrow_ok and wide_time and narrow_time)


def series(rows):
    check(list(rows)==list(ROLES[:len(rows)]),'skipped HOLD')
    stopped = None
    counted = []
    for tag,event in rows.items():
        ok = timely(event['ms']) and event['action']=='in_band'
        if tag!='reference' and stopped is None:
            if ok:
                counted.append(tag)
            else:
                stopped = tag
    return dict(complete=len(counted)==len(ROLES)-1,continuing=counted,first_break=stopped)


def one(item,frames,narrow,selection):
    events = item['rows']
    check(list(events)==list(frames) and (item['entry'] is None)==('arrival' not in frames)
          and (item['negative'] is None)==('arrival' not in frames),'incomplete observation')
    rows = {}
    for tag,event in events.items():
        visibility.check(event,pair(frames,tag),LENS)
        if event['current'] is not None:
            origin = events['arrival']
            check(event['ids'][0]==origin['ids'][0] and event['measurement']==origin['measurement']
                  and event['facts']==origin['facts'],'HOLD reference changed')
        result = visibility.inspect(event['current'] or event)
        rows[tag] = dict(action=result['action'],ms=event['ms'],staging=event.get('staging') is not None,
                         rows=result['rows'],error=result['error'],mad=result['mad'],depth=result['by_column'])
    chain = series(rows)
    control = entry = None
    if 'arrival' in events:
        neg = item['negative']
        visibility.check(neg,[frames['arrival']],LENS,True)
        check(neg['ids']!=events['arrival']['ids'] and neg['measurement']['action']=='missing'
              and neg['staging'] is None and not neg['facts']['lifted'],'absent depth not rejected')
        control = neg['ms']
        entry = grade_read(item['entry'],frames['arrival'],narrow,selection)
    return dict(chain,rows=rows,control_ms=control,entry=entry)


def aggregate(groups,pose):
    check(list(groups)==SLOTS,'missing history')
    runs = list(groups.values())
    for rec in runs:
        check(all(rec[k]==v for k,v in series(rec['rows']).items()),'continued after refusal')
        for row in rec['rows'].values():
            if row['action']=='in_band':
                check(len(row['rows'])>=3 and abs(row['error'])<=.12 and 0.<=row['mad']<=.15,'invalid span')
    ready = [r['rows']['reference'] for r in runs if 'reference' in r['rows']]
    controls = [r['control_ms'] for r in runs if r['control_ms'] is not None]
    entry = [r['entry'] for r in runs if r['entry'] is not None]
    calls = [v['ms'] for r in runs for v in r['rows'].values()]
    current = [r['rows'][k] for r in runs for k in NEAR if k in r['rows']]
    in_band = [sum(k in r['rows'] and r['rows'][k]['action']=='in_band' for r in runs) for k in ROLES]
    continuing = [sum(k in r['continuing'] for r in runs) for k in ROLES[1:]]
    completed = sum(r['complete'] for r in runs)
    timely_hold = sum(timely(x) for x in calls)
    timely_controls = sum(timely(x) for x in controls)
    matched = sum(r['passed'] for r in entry)
    hold_ok = completed==4 and timely_hold==len(calls)==32 and timely_controls==len(controls)==4
    entry_ok = matched==len(entry)==4
    return dict(pose=pose,holds=len(calls),controls=len(controls),timely_hold=timely_hold,
                timely_controls=timely_controls,max_hold_ms=max(controls+calls,default=None),
                staging=sum(r['staging'] for r in ready),in_band=in_band,continuing=continuing,
                near=sum(in_band[3:7]),near_actions=dict(Counter(x['action'] for x in current)),
                complete=completed,read=len(entry),wide=sum(e['wide_ok'] for e in entry),
                narrow=sum(e['narrow_ok'] for e in entry),paired=matched,
                read_reasons=dict(Counter(e['reason'] or e['wide'] for e in entry)),
                timely_wide=sum(e['wide_time'] for e in entry),timely_narrow=sum(e['narrow_time'] for e in entry),
                under_200_pair=sum(e['combined'] for e in entry),
                max_pair_ms=max((e['total_ms'] for e in entry),default=None),
                hold_ok=hold_ok,entry_ok=entry_ok,both=hold_ok and entry_ok)


def summarize(poses,scores,valid):
    check(len(poses)==16 and list(scores)==[str(i) for i in range(len(poses))],'incomplete station list')
    groups = [aggregate(scores[str(i)],pose) for i,pose in enumerate(poses)]
    candidates = [i for i,s in enumerate(groups) if s['both'] and valid]
    return dict(physical=valid,stations=groups,hold=[i for i,s in enumerate(groups) if s['hold_ok']],
                entry=[i for i,s in enumerate(groups) if s['entry_ok']],eligible=candidates,
                best_near=max(s['near'] for s in groups),best_complete=max(s['complete'] for s in groups),
                best_wide=max(s['wide'] for s in groups),best_pair=max(s['paired'] for s in groups),
                totally_readable=sum(s['paired'] for s in groups),
                late_hold=sum(s['holds']+s['controls']-s['timely_hold']-s['timely_controls'] for s in groups),
                late_read=sum(2*s['read']-s['timely_narrow']-s['timely_wide'] for s in groups),
                passed=bool(candidates),authority=False,online=False,new_families=0,qualification=False)


def score(pin):
    lock = read(REPORT/'lock.json')
    start = read(REPORT/'start.json')
    check(sha(REPORT/'lock.json')==pin and sha(REPORT/'start.json')==lock['start']
          and list(lock['files'])==[n+'.json' for n in SLOTS]
          and all(sha(REPORT/k)==v for k,v in lock['files'].items())
          and sensor.registration(start['lock'])==start,'changed predictions')
    raw = read(OUT/'lock.json')
    check(raw==rig.seal(),'different exposure or trajectory')
    batch = read(OUT/'registration.json')
    _,selection = host.parameters()
    poses = start['plan']['poses']
    records = {name:read(REPORT/(name+'.json')) for name in SLOTS}
    check(all(len(group)==len(poses) for group in records.values()),'missing predictions')
    scores = {}
    with patch.object(visibility.first,'packet',visibility.packet):
        for i in range(len(poses)):
            scores[str(i)] = {name:one(records[name][i],*sensor.images(start,raw,name,i),selection)
                              for name in SLOTS}
    evidence = physical.verify(batch)
    summary = summarize(poses,scores,evidence['passed'])
    emit(REPORT/'physical.json',evidence)
    emit(REPORT/'scores.json',scores)
    emit(REPORT/'summary.json',dict(summary,lock=pin,scores=sha(REPORT/'scores.json'),
                                     mechanics=sha(REPORT/'physical.json')))
    print({k:v for k,v in summary.items() if k!='stations'},flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.predict:
        sensor.predict(args.predict)
    else:
        score(args.score)
