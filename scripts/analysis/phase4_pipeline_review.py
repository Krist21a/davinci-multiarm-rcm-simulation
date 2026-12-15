"""Audit actual host intervals without inventing individual RPC times for the combined shutter."""
from statistics import median
from unittest.mock import patch

import phase4_work_pipeline as host
from run_phase4_camera_shutter import check

SLOTS = ('view_5','view_7')
TICKS = (38,144,160)
KEYS = tuple(f'{i:03d}_work' for i in range(9))


def compare(previous,current,index):
    """Require both independent replays, the paired input arrays and the poses to agree."""
    pair = current['paired']
    arrays = pair['equal']
    check(pair['serial'] == index+1 and pair['original_pixels'] == previous['pixels']
          and current['key'] == previous['key'] == KEYS[index]
          and set(arrays) == {'rgb','depth','valid'} and all(type(v) is bool for v in arrays.values())
          and all(arrays.values()) == (current['pixels'] == previous['pixels']),'unpaired WORK frame')
    a,b = current['guard']['ordinary'],current['guard']['packed']
    check(all(type(m['ns']) is int and m['ns'] > 0 for m in (a,b))
          and a['stamp'] == b['stamp'] == current['stamp'] and a['digest'] == b['digest']
          and len(bytes.fromhex(a['digest'])) == 32 and b['ns'] <= current['host_ns']['initial'],
          'different ordinary and packed guard inputs')
    return (all(arrays.values()) and previous['stamp'] == current['stamp']
            and previous['joints'] == current['joints']
            and previous['candidate'] == previous['reference'] == current['candidate'] == current['reference']
            and previous['timing']['signature'] == current['timing']['signature'])


def durations(values):
    check(len(values) == 18 and all(type(v) is int and v > 0 for v in values),'missing clock')
    return dict(first_ms=values[0]/1.e6,median_ms=median(values)/1.e6,max_ms=max(values)/1.e6,
                within_100=sum(v <= 100_000_000 for v in values),
                within_200=sum(v <= 200_000_000 for v in values))


def summarize(data,control,component):
    """The control is independently re-verified before use. Keep every candidate's own drift curve."""
    check(tuple(data) == tuple(control) == SLOTS and type(component) is bool,'wrong preparations')
    motion,covered,stable = [],[],[]
    grasps = {}
    windows = {str(t):dict(paused=0,continuous=0,overrun=0) for t in TICKS}
    linked,spatial,wrong,replayed = 0,0,0,0
    seen = set()
    frames,prior,packed,ordinary = [],[],[],[]
    for slot,item in data.items():
        old = control[slot]
        rows,shots = item['rows'],item['measurements']
        check(len(rows) == len(shots) == 9 and len(item['changes']) == 3
              and set(item['records']) == set(old['records'])
              and set(item['agreement']) == {'nodes','tcp','u','v','rest'},'incomplete preparation')
        support = item['support']
        grasps[slot] = {arm:{k:support[arm][k] for k in ('retained','min_deep_nodes','deepest_mm')}
                        for arm in ('psm1','psm3')}
        held = all(g['retained'] >= 3 and g['min_deep_nodes'] >= 2 and g['deepest_mm'] >= 2.5
                   for g in grasps[slot].values())
        motion.append(held and support['steps'] == 891 and support == old['support']
                      and item['steps_packed'] == 763
                      and item['same_usage'] is True and item['same_script'] is True
                      and all(v is True for v in (*item['agreement'].values(),*item['records'].values())))
        for i in (0,2):
            a,b = [rows[k]['material']['target_mm'] for k in (i,i+3)]
            covered.append(b >= .5 and b-a >= .3)
        stable.extend(c['stable'] is True and 0. <= c['change_mm'] < .05 for c in item['changes'])
        for i,(row,now,before) in enumerate(zip(rows,shots,old['measurements'],strict=True)):
            tick = TICKS[i%3]
            check((row['slot'],row['key'],row['tick'],row['index'],row['step']) ==
                  (slot,KEYS[i],tick,i//3,142+271*(i//3)+tick) and now['pixels'] not in seen,
                  'missing or repeated shutter')
            check(row['horizons']['lag'] == (now['host_ns']['total']+49_999_999)//50_000_000,
                  'horizon from a different exposure interval')
            seen.add(now['pixels'])
            host.validate_clock(now['host_ns'],now['timing'])
            linked += compare(before,now,i)
            spatial += bool(row['ok'])
            wrong += bool(row['compatible'] and not row['ok'])
            replayed += now['verified'] is True
            for name in windows[str(tick)]:
                windows[str(tick)][name] += bool(row['horizons'][name])
            frames.append(now)
            prior.append(before['host_ns']['total'])
            packed.append(now['guard']['packed']['ns'])
            ordinary.append(now['guard']['ordinary']['ns'])
    clocks = {key:durations([item['host_ns'][key] for item in frames]) for key in (*host.PHASES,'total')}
    memory = durations([item['timing']['ns']['wall'] for item in frames])
    gains = [a-b['host_ns']['total'] for a,b in zip(prior,frames,strict=True)]
    guards = sum(a < b for a,b in zip(packed,ordinary,strict=True))
    equivalent = all(motion) and linked == 18
    settled = (all(covered) and spatial == replayed == 18 and wrong == 0 and sum(stable) == 6
               and windows['160']['paused'] == windows['160']['continuous'] == 6)
    timely = clocks['total']['within_100'] == memory['within_100'] == 18
    passed = (component and equivalent and settled and timely and guards >= 15
              and median(packed) < median(ordinary))
    return dict(n=len(frames),coverage=covered,grasps=grasps,matched=linked,spatial=spatial,wrong=wrong,
                replayed=replayed,stable=sum(stable),windows=windows,identical_motion=sum(motion),
                equivalent=equivalent,settled=settled,timely=timely,guard_faster=guards,
                host_faster=sum(v > 0 for v in gains),median_host_saving_ms=median(gains)/1.e6,
                component_passed=component,clocks=clocks,in_memory=memory,passed=passed,
                status='INCONCLUSIVE' if not all(covered) else 'PASS' if passed else 'FAIL',
                qualification=False,new_families=0,online_control=False,motion_authority=False)


def score(start,verify,out,baseline):
    """Only a complete shadow lock enters independent optical replay and physical scoring."""
    check(verify() == start,'changed input lock')
    import phase4_mapped_work as old
    from phase4_mapped_work import (read,write,sha,paired,guard_audit,reference,previous,
                                    entry,cross,sag,recovery,trial)
    control = read(baseline/'scores.json')
    record = read(baseline/'summary.json')
    check(record['scores'] == sha(baseline/'scores.json')
          and all(record[k] == v for k,v in old.summarize(control).items())
          and all(sha(trial.OUT/k) == sha(trial.HOME/k)
                  for k in ('start.json','finish.json','shadow-lock.json')),'changed mapped control')
    component = out.parent/'phase4_camera_shutter_v1'/'summary.json'
    check(start['shutter'] == sha(component),'component comparison changed')
    audit = out/'audit'
    audit.mkdir(exist_ok=False)
    write(audit/'start.json',start)
    paths = dict(OUT=out,OPTICAL=audit/'optical',ESTIMATES=audit/'estimates')
    paths['OPTICAL'].mkdir()
    paths['ESTIMATES'].mkdir()
    constants,config = entry.archive.constants(),sag.reach.constants()
    with (patch.multiple(previous,**paths),patch.object(previous.live,'validate_clock',host.validate_clock),
          sag.direction.sensor.channel(*constants) as edge,cross.hold.sensor.channel(*constants) as blade):
        clocks = {s:previous.replay(s,edge,blade,config) for s in SLOTS}
    with (patch.multiple(reference,**paths),patch.object(entry,'support',recovery.support),
          patch.multiple(recovery,OUT=out,PROOF=trial.PROOF.parent)):
        data = {s:reference.assess(s,clocks[s],config) for s in SLOTS}
    with (patch.multiple(paired,control=trial,OUT=out),patch.multiple(guard_audit,native=trial,OUT=out),
          patch.object(reference.trial.camera,'validate_clock',host.validate_clock)):
        for slot,item in data.items():
            item['agreement'] = paired.paired_inputs(slot,clocks[slot])
            guard_audit.verify_records(slot,item)
            a,b = [read(p/slot/'result.json') for p in (trial.OUT,out)]
            item['same_usage'] = a['truth'] == b['truth']
            item['same_script'] = (a['controller_sha256'] == a['physics_sha256'] ==
                                   b['controller_sha256'] == b['physics_sha256'] ==
                                   read(trial.PROOF)['controllers']['monitored'])
            last = -1.
            for row,shot in zip(item['rows'],item['measurements'],strict=True):
                shot['verified'] = bool(reference.validate_row(row,shot,last))
                last = shot['stamp']
    result = summarize(data,control,read(component)['passed'])
    check(verify() == start and read(audit/'start.json') == start,'changed evidence')
    write(audit/'scores.json',data)
    write(audit/'summary.json',dict(result,start=sha(audit/'start.json'),scores=sha(audit/'scores.json')))
    print('passive result',sha(audit/'summary.json'),result['status'],flush=True)
