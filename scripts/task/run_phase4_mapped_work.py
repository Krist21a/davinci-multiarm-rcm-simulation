"""Combine registered fresh interlocks and full-size mapped readout on the passive bilateral jig."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_camera_local as bench
import run_phase4_guard_work as guard
from run_phase4_guard_work import ROOT,DATA,KEYS,SLOTS,base,camera,native,check,read,sha
import phase4_guard_recovery as recovery

ID = 'phase4_mapped_work_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'afa597ba7c45c656fd9e0facbd27afb32f1728f5fd0fdb88381ea474928d352a'
HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
CONTROL = guard.HOME/'verified'
PROOF = guard.HOME/'source_check/proof.json'
REGISTER = guard.registration
VERIFY = guard.verify


def registration():
    cfg = read(SPEC)
    start,batch = REGISTER()
    camera_plan = bench.registration()
    previous = read(CONTROL/'summary.json')
    report = read(bench.HOME/'summary.json')
    proof = recovery.verify_proof(read(PROOF))
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['paired_control'] == guard.ID
          and cfg['source_proof'] == sha(PROOF) and cfg['previous'] == sha(CONTROL/'summary.json')
          and previous['scores'] == sha(CONTROL/'scores.json') and previous['comparison']['passed']
          and previous['start'] == sha(CONTROL/'start.json') and not previous['passed']
          and proof == read(CONTROL/'start.json')['controllers'] and start == read(guard.HOME/'start.json')
          and camera_plan == read(bench.HOME/'start.json') and camera_plan['build'] == cfg['build']
          and sha(bench.HOME/'summary.json') == cfg['sensor_test'] and report['passed']
          and report['start'] == sha(bench.HOME/'start.json') and report['pairs'] == sha(bench.HOME/'pairs.json')
          and all(report[k] == v for k,v in bench.summarize(read(bench.HOME/'pairs.json')).items()),
          'unverified baselines')
    check(all(cfg[k] == v for k,v in start['protocol'].items() if k not in
              ('id','previous','paired_control','method','equivalence')),'changed task')
    start['sources'].update(camera_plan['sources'])
    for file in (SPEC,Path(__file__),Path(recovery.__file__),Path(recovery.original.__file__),PROOF,
                 guard.HOME/'start.json',guard.HOME/'finish.json',guard.HOME/'shadow-lock.json',
                 CONTROL/'start.json',CONTROL/'scores.json',CONTROL/'summary.json',
                 bench.HOME/'start.json',bench.HOME/'summary.json',bench.HOME/'pairs.json'):
        start['sources'][file.relative_to(ROOT).as_posix()] = sha(file)
    start.update(protocol=cfg,module=camera_plan['module'])
    check(all(sha(ROOT/k) == h for k,h in start['sources'].items()),'changed dependency')
    return start,batch


class MappedClock(native.NativeClock):
    def handleVisionSensor(self,sensor):
        def render():
            sim = self.sim
            key = 'omitPacket1'
            before = sim.getBoolProperty(sensor,key)
            check(type(before) is bool,'missing sensor property')
            try:
                sim.setBoolProperty(sensor,key,True)
                check(sim.getBoolProperty(sensor,key) is True,'auxiliary setting refused')
                result = sim.handleVisionSensor(sensor)
            finally:
                sim.setBoolProperty(sensor,key,before)
                check(sim.getBoolProperty(sensor,key) is before,'auxiliary setting not restored')
            self.receiver.settings.append(dict(before=before,during=True,after=before))
            return result
        return self.timed('render',render)


class Capture(guard.Capture):
    def __call__(self,t,log,role,rng,spec):
        reader = t.w.receiver
        if not reader.sequence:
            reader.settings = []
        key = super().__call__(t,log,role,rng,spec)
        check(len(reader.settings) == reader.sequence,'lost setting readback')
        log.setdefault('settings',{})[key] = reader.settings[-1]
        return key


def validate_settings(rows):
    check(list(rows) == KEYS and all(type(v['before']) is bool and v['during'] is True
          and v['after'] is v['before'] and v['before'] is rows[KEYS[0]]['before']
          for v in rows.values()),'settings drift')


def layout(registered):
    return patch.multiple(guard,SPEC=SPEC,PIN=PIN,OUT=OUT,HOME=HOME,STAGE=STAGE,
                          registration=lambda:registered,Capture=Capture)


def verify(pin):
    with layout(registration()):
        lock = VERIFY(pin)
    for slot in SLOTS:
        validate_settings(read(OUT/slot/'run.json')['settings'])
    return lock


def run(args):
    registered = registration()
    def local_camera(sim):
        return bench.local.channel(sim,bench.BUILD/bench.local.DLL,registered[0]['module'])
    with (layout(registered),patch.object(native,'NativeClock',MappedClock),
          patch.object(native.pipe,'channel',local_camera)):
        guard.run(args)
    check(verify(sha(OUT/'finish.json')) == read(OUT/'shadow-lock.json'),'changed observations')
    print('verified mapped',sha(OUT/'shadow-lock.json'),flush=True)


if __name__ == '__main__':
    run(base.pilot.parser().parse_args())
