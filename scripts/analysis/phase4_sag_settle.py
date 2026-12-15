"""Quantify exposure age and sheet drift throughout each hypothetical 15-step approach."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_work_exposure as previous
from phase4_work_exposure import (entry, fast, sag, cross, read, sha, write, require, SLOTS, KEYS)
import run_phase4_sag_settle as trial
from run_phase4_sag_settle import OUT, HOME, base

AUDIT = OUT/'audit'
OPTICAL = AUDIT/'optical'
ESTIMATES = AUDIT/'estimates'
TICKS = (38,144,160)
LEVELS = (0,1000,0)


def registration(pin):
    lock = read(OUT/'shadow-lock.json')
    cfg = read(trial.SPEC)
    require(pin == sha(OUT/'shadow-lock.json') and lock == trial.verify(lock['capture'])
            and trial.PIN == sha(trial.SPEC) and tuple(cfg['hold_ticks']) == TICKS
            and tuple(cfg['levels_um']) == LEVELS and cfg['approach_ticks'] == 15
            and cfg['latency_ticks'] == 16 and cfg['limit_mm'] == .05 and cfg['dt_s'] == .05,
            'wrong settling study')
    return dict(lock=pin,capture=lock['capture'],plan=trial.PIN,analysis=sha(Path(__file__)),
                replay=sha(Path(previous.__file__)),previous=cfg['previous'])


def trajectory(log,track,tcp,frame):
    """Check every held and ramped sample, including the full post-observation interval."""
    holds,stops,commands = [log[k] for k in ('holds','stops','commands')]
    require(len(holds) == 3 and len(stops) == 9 and len(commands) == 160
            and len(track) == len(tcp) == 891 and holds[-1]['end']+16 == len(track),
            'incomplete support')
    start = holds[0]['begin']
    cursor = start
    timeline,levels,motion = [],[],[]
    for index,value in enumerate(LEVELS):
        if index:
            ramp = base.sweep(LEVELS[index-1],value)
            for c,setting in zip(commands[80*(index-1):80*index],ramp,strict=True):
                require(c['step'] == cursor and c['down_um'] == setting and tuple(c['q']) == base.ARMS
                        and all(sag.projection.array(q,(6,)).size == 6 for q in c['q'].values()),
                        'changed support command')
                timeline.append('sweep_'+str(index))
                levels.append(setting)
                cursor += 1
        begin = cursor
        end = begin+190
        require(holds[index] == dict(begin=begin,end=end,index=index,down_um=value),'wrong hold')
        for i,tick in enumerate(TICKS):
            which = index*3+i
            step = begin+tick-1
            require(stops[which] == dict(key=KEYS[which],tick=tick,index=index,step=step,down_um=value)
                    and step+31 <= end, 'missing horizon')
            timeline.extend(['entry_'+base.LEVELS[which]]*(step-cursor+1))
            cursor = step+1
        timeline.extend(['follow_'+str(index)]*(end-cursor+1))
        levels.extend([value]*191)
        cursor = end+1
        displacement = tcp[begin:cursor,:,:,3]-tcp[begin,:,:,3]
        motion.append(float(1000.*np.linalg.norm(displacement,axis=2).max()))
    active = track[start:cursor]
    require(start >= 128 and [p['phase'] for p in active] == timeline and len(timeline) == len(levels) == 733
            and max(motion) <= .020 and all(abs(p['time_s']-active[0]['time_s']-.05*i) < 1.e-8
                                            for i,p in enumerate(active)), 'wrong hold timing')
    applied = 1000.*(tcp[start:cursor,:,:,3]-tcp[start,:,:,3])
    residual = applied+.001*np.asarray(levels)[:,None,None]*frame[2]
    peak = float(np.linalg.norm(residual,axis=2).max())
    require(peak <= .020,'support command error')
    return dict(motion_steps=160,hold_steps=573,peak_delta_mm=peak,hold_delta_mm=motion)


def physical(slot):
    folder = OUT/slot
    record = read(OUT/'finish.json')['slots'][slot]
    with base.first.layout():
        frame,stats = entry.support(folder,slot,record)
    log,result = read(folder/'run.json'),read(folder/'result.json')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    track = result['tracking']
    require(log['mode'] == 'settling' and log['seed'] == read(trial.SPEC)['seed_base']+SLOTS.index(slot)
            and not result['decisions'] and all(p['closures'] == 0 and .04 <= p['strain'] <= .25 for p in track)
            and all(not any(result['checkpoints']['release_'+str(k)]['counts'].values()) for k in range(5))
            and all(np.array_equal(x[-1],nodes[0,-1]) for x in nodes),'changed sheet, closure, or grip')
    return frame,log,nodes,track,dict(**stats,**trajectory(log,track,tcp,frame))


def horizons(errors,ns,eligible):
    """Never resume from a later clock when evaluating how far this same exposure can drift."""
    require(type(ns) is int and ns > 0,'wrong clock')
    ticks = (ns+49_999_999)//50_000_000
    result = dict(lag=ticks,paused=False,continuous=False,overrun=ticks > 16)
    if errors is None:
        require(not eligible,'missing eligible position')
        return result
    curve = sag.projection.array(errors,(32,))
    require(curve.min() >= 0.,'negative drift')
    maximum = float(curve[:16].max())
    result.update(paused=bool(eligible and maximum < .05),paused_mm=maximum)
    if ticks <= 16:
        delayed = float(curve[:16+ticks].max())
        result.update(continuous=bool(eligible and delayed < .05),continuous_mm=delayed)
    return result


def difference(a,b):
    """Fixed sheet axes. Resolve true motion and change of the optical error independently."""
    actual = np.subtract(b['material']['local_mm'],a['material']['local_mm'])
    out = dict(moved_mm=float(np.linalg.norm(actual)),true_vector_mm=actual.tolist(),stable=False)
    if a['compatible'] and b['compatible']:
        residual = np.subtract(b['error_vector_mm'],a['error_vector_mm'])
        observed = actual+residual
        delta = float(np.linalg.norm(observed))
        out.update(change_mm=delta,observed_vector_mm=observed.tolist(),
                   residual_vector_mm=residual.tolist(),stable=bool(a['ok'] and b['ok'] and delta < .05))
    return out


def assess(slot,witnesses,config):
    frame,log,nodes,track,support = physical(slot)
    folder = OUT/slot
    initial = np.asarray(read(folder/'uncut.json'))
    images,estimates = [read(d/(slot+'.json')) for d in (OPTICAL,ESTIMATES)]
    rows = []
    for stop,m in zip(log['stops'],witnesses,strict=True):
        step,key = stop['step'],stop['key']
        photo,pred = images[key],estimates[key]
        require(abs(track[step]['time_s']-m['stamp']) < 1.e-8 and m['key'] == key
                and np.allclose(pred['joints'],estimates[KEYS[0]]['joints'],rtol=0.,atol=1.e-6),
                'different pose or exposure')
        if not photo['blade']['issue']:
            obs = photo['blade']['call']['observation']
            require(obs['uncut_hypothesis'] and len(obs['chart']['levels_px']) == 19,'different optical setup')
        row = cross.check.assess(config,folder,log,key,photo,pred,frame,initial)
        window = nodes[step:step+32]
        targets = 500.*(window[:,2,11]+window[:,3,12])-3.10*frame[1]
        errors = vector = None
        if pred['compatible']:
            q = sag.projection.array(pred['optical']['q'],(6,))
            position = 1000.*config[0].pose(q)[:,3]
            vector = ((position-targets[0])@frame.T).tolist()
            errors = np.linalg.norm(position-targets,axis=1).tolist()
        rows.append(dict(**row,index=stop['index'],tick=stop['tick'],step=step,
                         material=sag.material(nodes[step],frame),error_vector_mm=vector,
                         errors_mm=errors,drift_mm=np.linalg.norm(targets-targets[0],axis=1).tolist(),
                         horizons=horizons(errors,m['host_ns']['total'],row['ok'])))
    changes = [difference(rows[i],rows[i+1]) for i in (1,4,7)]
    return dict(support=support,measurements=witnesses,rows=rows,changes=changes)


def validate_row(row,m,last):
    ns,timing = m['host_ns'],m['timing']
    trial.camera.validate_clock(ns,timing)
    require(row['key'] == m['key'] and row['sha256'] == m['image'] and
            last < m['stamp'] == m['finished_stamp'] == timing['stamp'] and np.isfinite(m['stamp'])
            and m['pixels'] == timing['pixels'] == timing['image']
            and timing['compatible'] == row['compatible'] and timing['edge_ms'] == row['angle']['ms']
            and timing['blade_ms'] == row['blade_ms'] and len(m['reference_ms']) == 2,
            'changed shutter')
    errors = row['errors_mm']
    require((errors is not None) == row['compatible'] and row['horizons'] == horizons(
            errors,ns['total'],row['ok']),'different elapsed interval')
    drift = sag.projection.array(row['drift_mm'],(32,))
    require(drift[0] == 0. and min(drift) >= 0., 'invalid target displacement')
    if row['compatible']:
        delta = sag.projection.array(row['error_vector_mm'],(3,))
        curve = np.array(errors)
        require(abs(errors[0]-row['stage']['error_mm']) < 1.e-9
                and abs(np.linalg.norm(delta)-errors[0]) < 1.e-9
                and (np.abs(curve-errors[0]) <= drift+1.e-9).all()
                and (drift <= curve+errors[0]+1.e-9).all(), 'unbound error curve')
    return (m['candidate'] == m['reference'] and all(0. <= x <= 200. for x in
            [timing['edge_ms'],timing['blade_ms'],*m['reference_ms']]))


def summarize(data):
    require(list(data) == SLOTS,'different preparations')
    seen,images = set(),set()
    paired,covered,stages = [],{},[]
    grouped = {t:[] for t in TICKS}
    matched = wrong = correct = 0
    for slot,group in data.items():
        rows = group['rows']
        support = group['support']
        require(support['steps'] == 891 and support['hold_steps'] == 573
                and support['motion_steps'] == 160 and 0. <= support['peak_delta_mm'] <= .020
                and len(support['hold_delta_mm']) == 3 and max(support['hold_delta_mm']) <= .020
                and all(support[k]['retained'] >= 3 and support[k]['min_deep_nodes'] >= 2
                        and support[k]['deepest_mm'] >= 2.5 for k in base.ARMS), 'bad grip')
        require([(r['slot'],r['key'],r['tick'],r['index'],r['step']) for r in rows] ==
                [(slot,key,TICKS[i%3],i//3,142+271*(i//3)+TICKS[i%3])
                 for i,key in enumerate(KEYS)],'incomplete shots')
        last = -1.
        for row,m in zip(rows,group['measurements'],strict=True):
            matched += validate_row(row,m,last)
            last = m['stamp']
            seen.add(m['pixels'])
            images.add(m['image'])
            correct += row['ok']
            wrong += row['compatible'] and not row['ok']
            grouped[row['tick']].append(row['horizons'])
            measured = m['host_ns']
            stages.append(dict(measured,in_memory=m['timing']['ns']['wall'],
                               transfer=sum(measured[k] for k in ('render','rgb','depth'))))
        for i,change in zip((1,4,7),group['changes'],strict=True):
            require(change == difference(rows[i],rows[i+1])
                    and abs(rows[i]['drift_mm'][16]-change['moved_mm']) < 1.e-9, 'pair mismatch')
            paired.append(change)
        covered[slot] = {}
        for i in (0,2):
            a,b = [rows[j]['material']['target_mm'] for j in (i,i+3)]
            covered[slot][str(TICKS[i])] = bool(b >= .50 and b-a >= .30)
    require(len(images) == len(seen) == len(stages) == 18,'repeated or missing observation')
    windows = {}
    for tick,group in grouped.items():
        metrics = dict(n=len(group),overrun=sum(x['overrun'] for x in group))
        for name in ('paused','continuous'):
            metrics[name] = dict(held=sum(x[name] for x in group),
                                 maximum_mm=max((x[name+'_mm'] for x in group if name+'_mm' in x),default=None),
                                 gains=sum(x[name] and not y[name] for x,y in zip(group,grouped[38],strict=True)),
                                 losses=sum(y[name] and not x[name] for x,y in zip(group,grouped[38],strict=True)))
        windows[str(tick)] = metrics
    ms = {k:fast.prior.stats([v[k]/1.e6 for v in stages]) for k in stages[0]}
    stable = sum(x['stable'] for x in paired)
    total = sum(v['total'] <= 100_000_000 for v in stages)
    memory = sum(v['in_memory'] <= 100_000_000 for v in stages)
    coverage = all(all(item.values()) for item in covered.values())
    geometric = (coverage and correct == matched == 18 and wrong == 0 and stable == 6
                 and all(windows['160'][key]['held'] == 6 for key in ('paused','continuous')))
    passed = geometric and total == memory == 18
    return dict(n=18,spatial=correct,incorrect=wrong,matched=matched,stable=stable,
                max_change_mm=max((x['change_mm'] for x in paired if 'change_mm' in x),default=None),
                windows=windows,coverage=covered,settled=geometric,ms=ms,
                within_100ms=total,within_200ms=sum(v['total'] <= 200_000_000 for v in stages),
                memory_100ms=memory,first_ms=stages[0]['total']/1.e6,passed=passed,
                status='INCONCLUSIVE' if not coverage else 'PASS' if passed else 'FAIL')


def score(pin):
    start = registration(pin)
    AUDIT.mkdir(exist_ok=False)
    write(AUDIT/'start.json',start)
    OPTICAL.mkdir()
    ESTIMATES.mkdir()
    constants = entry.archive.constants()
    config = sag.reach.constants()
    with (patch.multiple(previous,OUT=OUT,OPTICAL=OPTICAL,ESTIMATES=ESTIMATES),
          sag.direction.sensor.channel(*constants) as edge,cross.hold.sensor.channel(*constants) as blade):
        clocks = {s:previous.replay(s,edge,blade,config) for s in SLOTS}
    data = {slot:assess(slot,clocks[slot],config) for slot in SLOTS}
    report = summarize(data)
    require(registration(pin) == start,'changed capture')
    write(AUDIT/'scores.json',data)
    write(AUDIT/'summary.json',dict(**report,start=sha(AUDIT/'start.json'),scores=sha(AUDIT/'scores.json'),
          new_families=0,live_observations=True,online_control=False,motion_authority=False,
          qualification=False,proposed_stage_executed=False))
    print(sha(AUDIT/'summary.json'),report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    score(parser.parse_args().pin)
