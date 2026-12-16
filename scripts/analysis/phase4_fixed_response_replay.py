"""Same-pixel, alternating-order comparison of the fixed tracking response."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_station_roles as trial
from run_phase4_station_roles import ROOT,HOME,DATA,ROLES,SLOTS,check,sha,read,emit
import phase4_station_roles as roles
import phase4_hold_crop_replay as base
from phase4_hold_crop_replay import visibility,offline,audit,METHODS
import phase4_fixed_response as direct

ID = 'phase4_fixed_response_v1'
OUT = DATA/ID
PRIOR = HOME/trial.ID
LENS = offline.color.Response(read(trial.SPEC)['response'],.30)


def registration():
    folder = PRIOR/'observer'
    proof = read(folder/'summary.json')
    lock = read(folder/'lock.json')
    start = read(folder/'start.json')
    files = [PRIOR/'registration.json',PRIOR/'lock.json',
             *(folder/(k+'.json') for k in ('start','lock','scores','summary','physical'))]
    check(sha(trial.SPEC)==trial.PIN and start['plan']==read(trial.SPEC)
          and proof['lock']==sha(folder/'lock.json') and proof['physical'] and proof['holds']==32
          and proof['controls']==4 and proof['scores']==sha(folder/'scores.json')
          and proof['mechanics']==sha(folder/'physical.json') and lock['start']==sha(folder/'start.json')
          and start['lock']==sha(PRIOR/'lock.json') and start['registration']==sha(PRIOR/'registration.json')
          and all(sha(trial.OUT/f.relative_to(PRIOR))==sha(f) for f in files)
          and all(sha(trial.REPORT/k)==v for k,v in lock['files'].items()),'unverified control')
    direct.verify(LENS)
    sources = dict(start['sources'])
    files.extend([Path(__file__),Path(direct.__file__),Path(base.native.__file__),Path(base.__file__),
                  Path(audit.__file__),base.source.WORKER])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed optical sources')
    return dict(id=ID,sources=sources,prior=sha(folder/'summary.json'),motion=start['lock'],slots=SLOTS,
                roles=list(ROLES),methods=list(METHODS),response=start['plan']['response'],
                design='All 32 assigned HOLD shots, even if a reader declined. Alternate method order by '
                       'case on the same live-format isolated worker. Reference always comes from arrival. '
                       'Time loaded native pixels, full digest, response, transfer, inference and staging. '
                       'Compare full native RGB mapping then crop versus direct immutable crop then the '
                       'same 256-entry RGB response. Never change depth, validity, holds or history.',
                gates='Reproduce all 64 original and direct measurements including failures, support facts, '
                      'processed pixel digests, staging, and reference binding. Require every call <=200 ms '
                      'and positive paired median gain across the 24 post-arrival tracking pairs. No '
                      'acquisition, control, timing credit beyond replay or new independent trajectories.')


def frames(name):
    folder = trial.OUT/name
    lock = read(PRIOR/'lock.json')
    path = folder/'run.json'
    check(sha(path)==lock[name+'/run.json'],'changed capture')
    log = read(path)
    cfg = read(trial.SPEC)
    check(list(log['stops'])==list(ROLES) and log['seed']==cfg['seed_base']+SLOTS.index(name),'wrong history')
    group = {}
    with patch.object(roles.sensor,'OUT',trial.OUT),patch.dict(roles.sensor.packet.VIEWS,cfg['views']):
        for tag,stop in log['stops'].items():
            v = roles.assign(trial,tag,stop,cfg,log['seed'])[0]
            arrays = roles.sensor.load(folder,tag,1,'wide',v,lock)
            for a in arrays:
                a.flags.writeable = False
            group[tag] = dict(v['wide'],stamp=stop['stamp'],cam_R=v['cam_R'],cam_t=v['cam_t']),arrays
    return group


def series(ask,group,mode):
    cache = direct.Session(LENS)
    full = {}
    events = {}
    check(mode in METHODS and list(group)==list(ROLES),'wrong sequence')
    for tag,(meta,arrays) in group.items():
        start = perf_counter_ns()
        if mode=='original':
            token = offline.optics.fingerprint(arrays)
            full[tag] = (dict(meta,sha256=token),arrays[:2])
            result = visibility.first.observe(ask,offline.pair(full,tag),LENS)
        else:
            result = cache.measure(tag,meta,arrays,ask,offline.host.K[2],visibility.stage)
        result['ms'] = (perf_counter_ns()-start)*1.e-6
        events[tag] = result
    return events


def grade(name):
    data = read(OUT/(name+'.json'))
    sealed = read(trial.REPORT/(name+'.json'))['rows']
    group = frames(name)
    expected = METHODS[::1 if SLOTS.index(name)%2==0 else -1]
    check(list(data)==list(expected) and all(list(g)==list(ROLES) for g in data.values())
          and list(sealed)==list(ROLES),'changed order')
    result = {}
    for tag,(meta,arrays) in group.items():
        row = sealed[tag]
        origins = [q[0] for q in offline.pair(group,tag)]
        result[tag] = dict(digest=meta['digest'],action=(row['current'] or row)['measurement']['action'])
        for mode in METHODS:
            event = data[mode][tag]
            result[tag][mode] = dict(ms=event['ms'],exact=audit.agrees(event,row,origins))
    return result


def run(pin=None):
    with patch.multiple(base,OUT=OUT,registration=registration,frames=frames,series=series,grade=grade):
        if pin is None:
            base.acquire()
        else:
            base.score(pin)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    run(cli.parse_args().lock)
