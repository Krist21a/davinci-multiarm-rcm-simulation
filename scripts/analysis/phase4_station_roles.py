"""Independent, post-seal audit of prespecified tracking and entry views."""
from time import perf_counter_ns
from unittest.mock import patch

from phase4_hold_stations import (physical,sensor,read,sha,emit,check,SLOTS,ROLES,
                                  visibility,pair,optics,host,series,grade_read,aggregate)


def verified(exp,pin):
    batch = read(exp.OUT/'registration.json')
    check(sha(exp.OUT/'lock.json')==pin and read(exp.OUT/'lock.json')==exp.seal()
          and exp.registration()==batch,'unsealed or changed physical record')
    return dict(id=exp.ID,lock=pin,registration=sha(exp.OUT/'registration.json'),
                plan=batch['sweep'],sources=batch['acquisition_sources'])


def assign(exp,tag,stop,cfg,seed):
    views = stop['stations']
    layout = exp.order(tag)
    check(len(views)==len(layout) and stop['steps']==cfg['steps'][ROLES.index(tag)],'missing station')
    for view,(i,lenses) in zip(views,layout,strict=True):
        check(view['index']==i and view['pose']==cfg['poses'][i] and view['entropy']==[seed,i]
              and tuple(k for k in view if k in ('wide','narrow'))==lenses,'wrong optical role')
        sensor.validate_camera(view)
    return views


def frames(exp,name,plan):
    cfg = plan['plan']
    folder = exp.OUT/name
    lock = read(exp.OUT/'lock.json')
    check(sha(folder/'run.json')==lock[name+'/run.json'],'changed log')
    log = read(folder/'run.json')
    stops = log['stops']
    check(list(stops)==list(ROLES[:len(stops)]) and log['seed']==cfg['seed_base']+SLOTS.index(name),
          'wrong sequence')
    track = {}
    first = detail = None
    with patch.object(sensor,'OUT',exp.OUT),patch.dict(sensor.packet.VIEWS,cfg['views']):
        for tag,stop in stops.items():
            views = assign(exp,tag,stop,cfg,log['seed'])
            for view in views:
                i = view['index']
                wide = sensor.load(folder,tag,i,'wide',view,lock)
                meta = dict(stamp=stop['stamp'],cam_R=view['cam_R'],cam_t=view['cam_t'],**view['wide'])
                if i==1:
                    track[tag] = meta,wide[:2]
                else:
                    first = meta,wide[:2]
                    detail = sensor.load(folder,tag,i,'narrow',view,lock)
    check(len({meta['digest'] for meta,_ in track.values()})==len(track)
          and (first is None)==('arrival' not in track),'missing or duplicate exposure')
    if first:
        check(first[0]['stamp']==track['arrival'][0]['stamp']
              and first[0]['digest'] not in {m['digest'] for m,_ in track.values()},'unpaired entrance')
    return track,first,detail


def predict(exp,plan,lens):
    folder = exp.REPORT
    folder.mkdir(exist_ok=False)
    emit(folder/'start.json',plan)
    files = {}
    models,selection = host.parameters()
    with (sensor.channel(sensor.ADAPTER.v.optical.PY,sensor.WORKER) as ask,
          sensor.ADAPTER.run.__globals__['channel']() as pipe,
          host.projected.channel(models,selection) as narrow):
        for name in SLOTS:
            track,first,detail = frames(exp,name,plan)
            rows = {t:visibility.first.observe(ask,pair(track,t),lens) for t in track}
            negative = entry = None
            if first:
                negative = visibility.first.observe(ask,[track['arrival']],lens,True)
                meta,pixels = first
                start = perf_counter_ns()
                wide = lens.sample(pixels,None)
                check(wide[1] is pixels[1],'depth changed')
                digest = optics.fingerprint(wide)
                prep = (perf_counter_ns()-start)*1.e-6
                entry = sensor.read_pair(pipe,narrow,(meta,wide),detail)
                entry.update(input_sha=digest,prep_ms=prep,wide_ms=entry['wide_ms']+prep,
                             total_ms=entry['total_ms']+prep)
            path = folder/(name+'.json')
            emit(path,dict(rows=rows,negative=negative,entry=entry))
            files[path.name] = sha(path)
    check(verified(exp,plan['lock'])==plan,'changed during prediction')
    emit(folder/'lock.json',dict(start=sha(folder/'start.json'),files=files))
    print('seal',sha(folder/'lock.json'),flush=True)


def one(exp,name,plan,lens,selection):
    track,first,detail = frames(exp,name,plan)
    item = read(exp.REPORT/(name+'.json'))
    events = item['rows']
    check(list(events)==list(track) and (item['entry'] is None)==(first is None)
          and (item['negative'] is None)==(first is None),'incomplete record')
    rows = {}
    for tag,event in events.items():
        visibility.check(event,pair(track,tag),lens)
        if event['current'] is not None:
            ref = events['arrival']
            check(event['ids'][0]==ref['ids'][0] and event['measurement']==ref['measurement']
                  and event['facts']==ref['facts'],'HOLD reference mismatch')
        v = visibility.inspect(event['current'] or event)
        rows[tag] = dict(action=v['action'],error=v['error'],mad=v['mad'],rows=v['rows'],
                         depth=v['by_column'],staging=event.get('staging') is not None,ms=event['ms'])
    control = entry = None
    if first:
        neg = item['negative']
        visibility.check(neg,[track['arrival']],lens,True)
        check(neg['ids']!=events['arrival']['ids'] and neg['measurement']['action']=='missing'
              and neg['staging'] is None and not neg['facts']['lifted'],'missing depth accepted')
        control = neg['ms']
        e = item['entry']
        check(e['input_sha']==optics.fingerprint(lens.sample(first[1],None))
              and 0.<=e['prep_ms']<=e['wide_ms'],'different entrance input')
        entry = grade_read(e,first,detail,selection)
    return dict(series(rows),rows=rows,control_ms=control,entry=entry)


def check_poses(stops,cfg,home,calibration):
    largest = returned = 0.
    seen = set()
    for tag,stop in stops.items():
        back = sensor.validate_camera(dict(cam_R=stop['return_R'],cam_t=stop['return_t']))
        returned = max(returned,physical.distance(home,back))
        expected = [1,2] if tag=='arrival' else [1]
        check([v['index'] for v in stop['stations']]==expected,'wrong camera route')
        for view in stop['stations']:
            index = view['index']
            seen.add(index)
            check(view['pose']==cfg['poses'][index],'wrong pose')
            largest = max(largest,physical.distance(calibration[index],sensor.validate_camera(view)))
    distinct = seen=={1,2} and all(physical.distance(calibration[i],calibration[j])>1.e-8
                                   for i,j in ((0,1),(0,2),(1,2)))
    return dict(max_matrix_delta=largest,max_return_delta=returned,distinct=distinct,
                stable=distinct and max(largest,returned)<=1.e-8)


def mechanics(exp):
    batch = read(exp.OUT/'registration.json')
    old = read(exp.light.PRIOR/'observer/physical.json')['stations']
    calibration = {i:sensor.validate_camera(old[k]) for i,k in enumerate(('0','5','9'))}
    with patch.multiple(physical,OUT=exp.OUT,stable_poses=check_poses):
        records = {name:physical.one(batch,name,calibration) for name in SLOTS}
    stops = [read(exp.OUT/n/'run.json')['stops'] for n in SLOTS if records[n]['outcome']=='completed']
    times = physical.timing(stops)
    return dict(records=records,times=times,passed=all(r['passed'] for r in records.values())
                and times['wide']['count']==36 and times['narrow']['count']==4 and times['storage']['count']==40)


def summarize(cfg,records,proof):
    report = aggregate(records,dict(hold=cfg['poses'][1],entry=cfg['poses'][2]))
    physical_ok = (proof['passed'] and list(proof['records'])==SLOTS
                   and all(r['passed'] and r['support']['steps']==207 for r in proof['records'].values()))
    passed = physical_ok and report['both'] and report['under_200_pair']==4
    return dict(report,physical=physical_ok,passed=passed,online=False,authority=False,qualification=False,
                new_families=0,closures=0,staging_authority=False)


def verify_outputs(exp,pin):
    folder = exp.REPORT
    lock = read(folder/'lock.json')
    plan = read(folder/'start.json')
    check(sha(folder/'lock.json')==pin and sha(folder/'start.json')==lock['start']
          and list(lock['files'])==[n+'.json' for n in SLOTS]
          and all(sha(folder/k)==v for k,v in lock['files'].items())
          and verified(exp,plan['lock'])==plan,'unsealed predictions')
    return plan


def run(exp,pin,score):
    plan = verify_outputs(exp,pin) if score else verified(exp,pin)
    lens = sensor.color.Response(plan['plan']['response'],.30)
    with patch.object(visibility.first,'packet',visibility.packet):
        if not score:
            return predict(exp,plan,lens)
        _,selection = host.parameters()
        results = {n:one(exp,n,plan,lens,selection) for n in SLOTS}
    proof = mechanics(exp)
    report = summarize(plan['plan'],results,proof)
    check(verify_outputs(exp,pin)==plan,'changed during audit')
    folder = exp.REPORT
    emit(folder/'physical.json',proof)
    emit(folder/'scores.json',results)
    emit(folder/'summary.json',dict(report,lock=pin,mechanics=sha(folder/'physical.json'),
                                    scores=sha(folder/'scores.json')))
    print(report,flush=True)
