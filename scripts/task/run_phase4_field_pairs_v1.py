"""Fresh stationary native aperture pairs with unchanged physical obstruction and steering."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_step_v2 as previous
import phase4_field_pairs as paired
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_field_step_lazy as live

ID = 'phase4_field_pairs_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'a7bb77b2e5b52be63eccc2297eaf946718f51c2a490f7935e503055b70a4f5f2'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    prior = read(previous.SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and
          all(cfg[k]==prior[k] for k in ('n','scenarios','design','fixture','control','contour','paused'))
          and cfg['paired']['views']==[k for k,v in paired.VIEWS] and
          cfg['paired']['shape']==[list(v[:2]) for k,v in paired.VIEWS] and
          cfg['paired']['keys']==list(paired.KEYS),'different design')
    baseline = HOME/previous.ID
    batch = previous.registration()
    check(batch==read(baseline/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha256(live.script()).hexdigest()==batch['shutter'],'different source')
    sources = batch['acquisition_sources']
    old = baseline/'field'
    p = HOME/'phase4_parked_sensor_v1'
    a = HOME/'phase4_parked_aperture_v1'
    check(sha(old/'summary.json')==cfg['previous'] and sha(old/'scores.json')==read(old/'summary.json')['scores']
          and sha(a/'summary.json')==cfg['aperture'] and sha(a/'scores.json')==read(a/'summary.json')['scores']
          and sha(p/'summary.json')==cfg['sensor'] and read(p/'summary.json')['restored']==4
          and sha(p/'renders.json')==read(p/'summary.json')['renders']
          and sha(p/'check.json')==read(p/'summary.json')['installation']
          and sha(p/'registration.json')==read(p/'check.json')['start'],'unverified preflight')
    for f in (SPEC,Path(__file__),Path(paired.__file__),Path(previous.__file__),
              old/'summary.json',a/'summary.json',p/'summary.json',p/'registration.json'):
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
    for k,h in read(p/'registration.json')['inputs'].items():
        check(sources.setdefault(k,h)==h,'conflicting optics')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed field cases')
    return batch


def worker(port,jobs):
    return paired.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.port==24780 and args.host=='127.0.0.1' and args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_field_step_paused_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=live.install):
            RESIDENT.installation(args,batch)
    else:
        dest = DATA/(ID+'_install')
        proof = read(dest/'check.json')
        check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
              and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
              'unverified installation')
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
