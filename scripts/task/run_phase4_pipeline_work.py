"""Exercise the guarded WORK pipeline on a closed, parked cutter. Never command a visual pose."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from unittest.mock import patch

import run_phase4_camera_shutter as bench
from run_phase4_camera_shutter import ROOT,check,shutter
import phase4_work_pipeline as host
import phase4_pipeline_review as review

ID = 'phase4_pipeline_work_v1'
DATA = bench.EVENTS.parents[1]
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '8dbc0c81570bd0bfca452d045637d104970ae1e6edbc7e2603a7127d44180f1e'
COMPONENT = DATA/bench.ID
CONTROL = HOME.parent/'phase4_mapped_work_v1'
BASELINE = CONTROL/'audit'


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def preflight(pin):
    """Do not even import the simulator or original optical solver during qualification."""
    ledger = bench.supervisor(bench.EVENTS)
    cfg = read(SPEC)
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['supervisor'] == sha(bench.SCHEDULE)
          and cfg['shutter_protocol'] == bench.PIN == sha(bench.SPEC)
          and DATA.drive.upper() == 'F:' and DATA.resolve(strict=True) == DATA
          and COMPONENT.resolve(strict=True) == COMPONENT and sha(COMPONENT/'summary.json') == pin,
          'wrong volume, input or shutter comparison')
    result = read(COMPONENT/'summary.json')
    rows = read(COMPONENT/'pairs.json')
    check(result['start'] == sha(COMPONENT/'start.json') and result['pairs'] == sha(COMPONENT/'pairs.json')
          and result['instance']['exited'] and result['instance']['ports_free']
          and rows == [read(COMPONENT/(role+'_'+str(i)+'.json')) for i in range(bench.paired.COUNT)
                       for role in ('work','review')]
          and all(result[k] == v for k,v in bench.paired.summarize(rows).items()),
          'unverified shutter pairs or cleanup')
    return ledger


def registration(pin):
    ledger = preflight(pin)
    import run_phase4_mapped_work as mapped
    cfg = read(SPEC)
    start,batch = mapped.registration()
    component = bench.registration()
    control = read(BASELINE/'summary.json')
    check(mapped.DATA == DATA and mapped.HOME == CONTROL and start == read(CONTROL/'start.json')
          and cfg['baseline_protocol'] == mapped.PIN == sha(mapped.SPEC)
          and cfg['paired_control'] == mapped.ID and cfg['previous'] == sha(BASELINE/'summary.json')
          and control['scores'] == sha(BASELINE/'scores.json') and control['comparison']['passed']
          and control['settled'] and not control['passed']
          and start['module'] == component['module']
          and read(COMPONENT/'start.json') == dict(component,supervisor=ledger),
          'changed current or preceding fixture')
    allowed = {'id','previous','paired_control','method','equivalence'}
    check(all(cfg[k] == v for k,v in start['protocol'].items() if k not in allowed),
          'unregistered mechanical or optical change')
    files = (SPEC,Path(__file__),Path(host.__file__),Path(review.__file__),Path(mapped.__file__),
             ROOT/'scripts/analysis/phase4_mapped_work.py',CONTROL/'start.json',CONTROL/'finish.json',
             CONTROL/'shadow-lock.json',BASELINE/'summary.json',BASELINE/'scores.json')
    sources = {**component['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    check(all(sha(ROOT/k) == v for k,v in sources.items())
          and all(sources.get(k,v) == v for k,v in start['sources'].items()),'source mismatch')
    start['sources'].update(sources)
    start.update(protocol=cfg,supervisor=ledger,shutter=pin)
    return start,batch


def layout(guard,registered):
    return patch.multiple(guard,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,HOME=HOME,
                          registration=lambda:registered)


def verify(pin,lock_pin):
    registered = registration(pin)
    from run_phase4_mapped_work import guard
    lock = read(OUT/'shadow-lock.json')
    with layout(guard,registered):
        check(lock_pin == sha(OUT/'shadow-lock.json') and lock == guard.verify(lock['capture']),
              'unsealed or changed observations')
    for slot in guard.SLOTS:
        folder = OUT/slot
        log = read(folder/'run.json')
        sensor = None
        for serial,key in enumerate(guard.KEYS,1):
            record = read(folder/'shadow'/(key+'.json'))
            receipt = record['shutter']
            if sensor is None:
                sensor = receipt['sensor']
            shutter.validate(receipt,sensor,log['captures'][key]['stamp'],serial,'work')
            host.validate_clock(record['host_ns'],record['timing'])
            check(sensor >= 0 and record['stamp'] == record['finished_stamp'] == receipt['stamp']
                  and record['slot'] == slot and record['key'] == key,'unbound WORK frame')
    return dict(lock=lock_pin,capture=lock['capture'],protocol=PIN,shutter=pin,
                supervisor=registered[0]['supervisor'],analysis=sha(Path(review.__file__)))


def run(pin,options):
    registered = registration(pin)
    from run_phase4_mapped_work import guard,base,native,camera
    from run_phase4_camera_local import BUILD,local
    args = base.pilot.parser().parse_args(options)
    check(args.out.resolve() == OUT and args.stage_dir.resolve() == STAGE
          and not OUT.exists() and not STAGE.exists(),'fresh F drive paths required')
    def channel(sim):
        return shutter.channel(sim,BUILD/local.DLL,registered[0]['module'])
    with (layout(guard,registered),patch.object(native.pipe,'channel',channel),
          patch.object(camera,'exposure',host.exposure)):
        guard.run(args)
    lock = sha(OUT/'shadow-lock.json')
    verify(pin,lock)
    print('verified passive WORK observations',lock,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--shutter-pin',required=True)
    parser.add_argument('--score',metavar='SHADOW_LOCK')
    args,options = parser.parse_known_args()
    if args.score is None:
        run(args.shutter_pin,options)
    else:
        check(not options,'unexpected scoring options')
        start = verify(args.shutter_pin,args.score)
        review.score(start,lambda:verify(args.shutter_pin,args.score),OUT,BASELINE)


if __name__ == '__main__':
    main()
