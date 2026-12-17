"""Observe physical visibility changes at the second guarded closed return. No third cut."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_chain_v9 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_view_session as live

ID = 'phase4_field_probe_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '8cd41e5170d12dc17d1d9a7c71f8dbaf7f079b9230fa38115a4abe39473be299'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241108 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha(HOME/previous.ID/'chain/summary.json')==cfg['previous']
          and sha256(live.script()).hexdigest()==batch['shutter'],'different preceding trial')
    sources = batch['acquisition_sources']
    proof = HOME/'phase4_view_preflight_v1'/'summary.json'
    info = read(proof)
    check(sha(proof)==cfg['preflight'] and info['source']==previous.ID
          and info['raw']==sha(HOME/previous.ID/'lock.json') and info['calibrated_only']
          and info['wide']==[1280,960,70] and list(info['rows'])==list(SLOTS),'wrong projection evidence')
    for p in (SPEC,Path(__file__),Path(live.__file__),proof,Path(live.camera.__file__),
              Path(live.camera.feedback.__file__),Path(live.scene.__file__),Path(live.fixture.__file__),
              Path(live.camera.packet.__file__),Path(live.camera.optics.__file__),
              ROOT/'scripts/learn/stage2_world_b_capture.py',
              ROOT/'scripts/task/s2c_optical_fsm_v3_6.py',ROOT/'scripts/learn/s2b_m6a_policy.py',
              ROOT/'config/learn/markerless_stage2_s2c_v3_7.json',
              HOME/previous.ID/'chain/summary.json',HOME/previous.ID/'chain/scores.json'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed field cases')
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_view_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script):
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
