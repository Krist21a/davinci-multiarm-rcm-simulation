"""Passive WORK readback with exact full-table checks on both sides of a same-step comparison."""
from pathlib import Path
from unittest.mock import patch

import phase4_work_monitor as monitor
import run_phase4_native_work as native
from run_phase4_native_work import ROOT,DATA,KEYS,SLOTS,base,camera,control,read,sha,check

ID = 'phase4_guard_work_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'e576435b4eff86f8a30e8e4557e5130ffe72f2efd466c9ad710ee5f0a7013628'
HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
REFERENCE = native.HOME/'audit'
SNAPSHOT = ROOT/'validation/task/phase4_snapshot_v1/live.json'


def registration():
    cfg = read(SPEC)
    start,batch = native.registration()
    previous = read(REFERENCE/'summary.json')
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['paired_control'] == native.ID
          and sha(SNAPSHOT) == cfg['snapshot'] and read(SNAPSHOT)['exact']
          and sha(REFERENCE/'summary.json') == cfg['previous'] and previous['comparison']['passed']
          and previous['scores'] == sha(REFERENCE/'scores.json') and not previous['passed']
          and start == read(native.HOME/'start.json') and all(cfg[k] == v for k,v in
          start['protocol'].items() if k not in ('id','previous','paired_control','method','equivalence')),
          'wrong comparison')
    for file in [SPEC,Path(__file__),SNAPSHOT,Path(monitor.__file__),Path(monitor.snapshot.__file__),
                 monitor.snapshot.LUA,native.HOME/'start.json',native.HOME/'finish.json',
                 native.HOME/'shadow-lock.json',REFERENCE/'scores.json',REFERENCE/'summary.json',
                 ROOT/'scripts/analysis/phase4_native_work.py']:
        start['sources'][file.relative_to(ROOT).as_posix()] = sha(file)
    start['protocol'] = cfg
    return start,batch


class World(monitor.Synchronous,base.UNCUT.UncutWorld):
    pass


class Held(control.Settled):
    def handoff(self,data):
        w = self.w
        check(w.snapshots == 0 and len(self.raw) == 128,'monitor started early')
        with patch.object(w,'monitor_steps',True):
            super().handoff(data)
        check(len(self.raw) == 891 and w.snapshots == 763,'incomplete step monitoring')
        data['guard_steps'] = w.snapshots


class Capture(native.Capture):
    def __call__(self,t,log,role,rng,spec):
        comparison = monitor.Comparison(t.port)
        with patch.object(t.port,'safe',comparison.check_once):
            key = super().__call__(t,log,role,rng,spec)
        pair = comparison.reference(log['captures'][key]['stamp'])
        log.setdefault('guard_pairs',{})[key] = pair
        return key


def check_pairs(log):
    check(log['guard_steps'] == 763 and list(log['guard_pairs']) == KEYS
          and list(log['native_serials'].items()) == list(zip(KEYS,range(1,10))),
          'incomplete readback')
    for key,pair in log['guard_pairs'].items():
        values = [pair[k] for k in ('packed','ordinary')]
        check(set(pair) == {'packed','ordinary'} and all(
            m['stamp'] == log['captures'][key]['stamp'] and type(m['ns']) is int and m['ns'] > 0
            and len(m['digest']) == 64 and m['digest'] == pair['ordinary']['digest'] for m in values),
            'different monitor input')


def verify(pin):
    registered = registration()
    with patch.multiple(camera,OUT=OUT,registration=lambda:registered):
        lock = camera.verify(pin)
    for slot in SLOTS:
        check_pairs(read(OUT/slot/'run.json'))
    return lock


def run(args):
    registered = registration()
    with (patch.multiple(control,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,HOME=HOME,
                         Settled=Held,registration=lambda:registered),
          patch.object(camera,'PassiveCapture',Capture),patch.object(base.UNCUT,'UncutWorld',World),
          native.instruments()):
        control.run(args)
    check(verify(sha(OUT/'finish.json')) == read(OUT/'shadow-lock.json'),'changed seal')
    print('verified guard',sha(OUT/'shadow-lock.json'),flush=True)


if __name__ == '__main__':
    run(base.pilot.parser().parse_args())
