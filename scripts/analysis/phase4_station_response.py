"""Recheck one fixed camera response per physical station, with blinded optical workers."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_station_offsets as live
from run_phase4_station_offsets import ROOT,HOME,DATA,SLOTS,sha,read,emit,check,audit
from phase4_hold_stations import sensor,ROLES,visibility,host,pair,optics

ID = 'phase4_station_response_v1'
OUT = DATA/ID
PRIOR = HOME/live.ID
PIN = '695cb22e700141991070a73b2f3d1be53bf13de01c9357e3fc781b2ab1657710'
SETTINGS = sensor.color.SETTINGS
INDICES = [5,8,9]


def registration():
    folder = PRIOR/'observer'
    summary = read(folder/'summary.json')
    start = read(folder/'start.json')
    lock = read(folder/'lock.json')
    cfg = read(live.SPEC)
    groups = summary['stations']
    check(sha(live.SPEC)==live.PIN and start['plan']==cfg and sha(folder/'summary.json')==PIN
          and summary['scores']==sha(folder/'scores.json') and summary['physical'] and not summary['passed']
          and summary['mechanics']==sha(folder/'physical.json') and summary['lock']==sha(folder/'lock.json')
          and lock['start']==sha(folder/'start.json') and start['lock']==sha(PRIOR/'lock.json')
          and start['registration']==sha(PRIOR/'registration.json')
          and all(sha(live.REPORT/k)==v for k,v in lock['files'].items())
          and len(SETTINGS)==12 and not summary['late_hold'] and not summary['late_read']
          and [i for i,g in enumerate(groups) if g['complete']==3 or g['paired']==3]==INDICES,
          'different station comparison')
    files = [Path(__file__),Path(live.__file__),live.SPEC,PRIOR/'lock.json',PRIOR/'registration.json',
             *(folder/(s+'.json') for s in ('start','lock','scores','summary','physical'))]
    check(all(sha(live.OUT/f.relative_to(PRIOR))==sha(f) for f in files[3:]),'changed archive')
    sources = dict(start['sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different optical sources')
    return dict(id=ID,sources=sources,prior=PIN,indices=INDICES,settings=SETTINGS,slots=SLOTS,
                poses=[cfg['poses'][i] for i in INDICES],mechanics=summary['mechanics'],motion=start['lock'],
                design='Same development cases only. Include every measured offset with 3/4 continuous '
                       'HOLD or paired entrance references. Same complete earlier 12 response curves, '
                       'one fixed mapping per wide camera across all stops and all cases. Independently '
                       'check both tasks at each fixed pose. Original narrow sensor, no change to any '
                       'depth, validity, visibility, flow or access to native labels. No per-case decisions, '
                       'alternative shutters, commits or motion. Include response transform in both clocks. '
                       'Report both readers separately and require their intersection at the same setting. '
                       'No online or independent qualification claim.',
                gates='Reproduce all native measurements, support facts, staging, crop and original READ '
                      'and narrow results except timers. Report all 4 cases and every first break. Preserve '
                      '32 physical HOLD observations, 4 absent-depth controls, 24 follow-ups, 4 wide and '
                      '4 narrow entry checks per setting. The previous optical and timing requirements '
                      'remain unchanged. No success after a refusal. A novel passing combination requires '
                      'a subsequent, separately registered confirmation.')


def frames(name,i):
    with patch.object(sensor,'OUT',live.OUT):
        return sensor.images(read(PRIOR/'observer/start.json'),read(PRIOR/'lock.json'),name,i)


def observed(ask,pipe,narrow,views,detail,lens):
    rows = {tag:visibility.first.observe(ask,pair(views,tag),lens) for tag in ROLES}
    negative = visibility.first.observe(ask,[views['arrival']],lens,True)
    meta,pixels = views['arrival']
    start = perf_counter_ns()
    wide = lens.sample(pixels,None)
    digest = optics.fingerprint(wide)
    prep = (perf_counter_ns()-start)*1.e-6
    check(wide[1] is pixels[1],'changed wide depth')
    entry = sensor.read_pair(pipe,narrow,(meta,wide),detail)
    entry.update(input_sha=digest,prep_ms=prep,wide_ms=entry['wide_ms']+prep,total_ms=entry['total_ms']+prep)
    return dict(rows=rows,negative=negative,entry=entry)


def acquire():
    design = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',design)
    files = {}
    models,selection = host.parameters()
    with (patch.object(visibility.first,'packet',visibility.packet),
          sensor.channel(sensor.ADAPTER.v.optical.PY,sensor.WORKER) as ask,
          sensor.ADAPTER.run.__globals__['channel']() as pipe,
          host.projected.channel(models,selection) as narrow):
        for name in SLOTS:
            payload = {}
            for i in INDICES:
                views,detail = frames(name,i)
                payload[str(i)] = [observed(ask,pipe,narrow,views,detail,sensor.color.Response(s,.30))
                                   for s in SETTINGS]
            f = OUT/(name+'.json')
            emit(f,payload)
            files[f.name] = sha(f)
            print('sealed',name,flush=True)
    check(registration()==design,'changed during prediction')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def unchanged(current,original):
    for tag,event in current['rows'].items():
        check(dict(event,ms=0)==dict(original['rows'][tag],ms=0),'native HOLD mismatch')
    check(dict(current['negative'],ms=0)==dict(original['negative'],ms=0),'changed missing-depth control')
    ref,test = original['entry'],current['entry']
    def nonclock(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms')}
    check(nonclock(ref['row'])==nonclock(test['row']) and ref['narrow']['result']==test['narrow']['result']
          and ref['stamp']==test['stamp'] and ref['wide_digest']==test['wide_digest'],'native READ mismatch')


def grade(name,selection):
    observed = read(OUT/(name+'.json'))
    original = read(live.REPORT/(name+'.json'))
    check(list(observed)==list(map(str,INDICES)),'missing view')
    results = {}
    for i in INDICES:
        views,detail = frames(name,i)
        items = observed[str(i)]
        unchanged(items[0],original[i])
        series = results[str(i)] = []
        for s,event in zip(SETTINGS,items,strict=True):
            lens = sensor.color.Response(s,.30)
            entry = event['entry']
            response = lens.sample(views['arrival'][1],None)
            check(entry['input_sha']==optics.fingerprint(response) and 0.<=entry['prep_ms']<=entry['wide_ms'],
                  'incorrect input response')
            with patch.object(audit,'LENS',lens):
                r = audit.one(event,views,detail,selection)
            series.append(dict(complete=r['complete'],first_break=r['first_break'],
                               continuing=r['continuing'],control_ms=r['control_ms'],entry=r['entry'],
                               rows={t:{k:v[k] for k in ('action','ms','error','mad','rows','staging')}
                                     for t,v in r['rows'].items()}))
    return results


def summarize(data):
    check(list(data)==SLOTS and all(list(q)==list(map(str,INDICES)) and all(len(v)==len(SETTINGS)
          for v in q.values()) for q in data.values()),'missing series')
    poses = read(live.SPEC)['poses']
    groups = []
    for i in INDICES:
        for j,s in enumerate(SETTINGS):
            runs = {name:row[str(i)][j] for name,row in data.items()}
            groups.append(dict(audit.aggregate(runs,poses[i]),index=i,response=j))
    best = {k:max(r[k] for r in groups) for k in ('complete','near','wide','narrow','paired')}
    return dict(best=best,hold=[[g['index'],g['response']] for g in groups if g['hold_ok']],
                entry=[[g['index'],g['response']] for g in groups if g['entry_ok']],
                both=[[g['index'],g['response']] for g in groups if g['both']],
                holds=sum(r['holds'] for r in groups),controls=sum(r['controls'] for r in groups),
                paired_reads=sum(r['read'] for r in groups),
                late=sum(r['holds']+r['controls']+2*r['read']-r['timely_hold']-r['timely_controls']
                         -r['timely_wide']-r['timely_narrow'] for r in groups),
                groups=groups,online=False,authority=False,qualification=False,new_families=0)


def score(pin):
    lock = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
          and registration()==read(OUT/'start.json') and list(lock['files'])==[n+'.json' for n in SLOTS]
          and all(sha(OUT/k)==v for k,v in lock['files'].items()),'unsealed diagnosis')
    _,selection = host.parameters()
    with patch.object(visibility.first,'packet',visibility.packet):
        data = {n:grade(n,selection) for n in SLOTS}
    stats = summarize(data)
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:v for k,v in stats.items() if k!='groups'})


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
