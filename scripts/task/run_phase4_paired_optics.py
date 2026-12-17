"""P1 first stroke with a bounded post-bite vertical tie and within-exposure narrow overlap."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_surface_review as previous
import phase4_vertical_tie as vertical
import phase4_narrow_overlap_replay as narrow
from run_phase4_surface_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,MODE,CLOCKS,grade,camera,entry,receipt,post_receipt,clocks,ranges,script,statistics,
    World,Reader,RESIDENT,timing)

ID = 'phase4_paired_optics_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '1134f662f451efad9aea6ff0c18188129712f41fe5a0ffadebf56bafb2deee0d'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/previous.ID
WIDE = previous.WIDE
SHARED = narrow.shared


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241020 and cfg['n']==len(SLOTS)==4
          and cfg['inherit']==previous.ID and cfg['optics_parent_protocol']==sha(previous.SPEC),
          'changed combined protocol')
    ranges_seen = ranges.check_registration(SPEC)
    old = read(BASE/'audit/summary.json')
    refusal = read(BASE/'audit/scores.json')[SLOTS[1]]['second']
    check(cfg['optics_parent_score']==sha(BASE/'audit/summary.json') and old['physical']==sha(BASE/'lock.json')
          and old['scores']==sha(BASE/'audit/scores.json') and old['lock']==sha(BASE/'audit/lock.json')
          and old['verified_bites']==4 and old['second_verified']==3 and old['pipeline']['timely']==0
          and not old['passed'] and not refusal['accepted'] and refusal['refusal']=='inconsistent review readings',
          'unbound paired refusal')
    batch = previous.registration()
    check(batch==read(BASE/'registration.json') and batch['explicit_ranges']==ranges_seen
          and entry.roi is SHARED and RESIDENT.DUAL.narrow.shared is SHARED,'different simulator or reader')
    files = [Path(__file__),SPEC,Path(previous.__file__),previous.SPEC,vertical.WORKER,
             Path(narrow.candidate.__file__),Path(vertical.__file__),Path(narrow.__file__)]
    sources = batch['acquisition_sources']
    for key in ('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary'):
        path = BASE/(key+'.json')
        check(sha(path)==sha(DATA/path.relative_to(HOME)),'changed parent record')
        files.append(path)
    for module,key in ((vertical,'vertical_tie'),(narrow,'narrow_overlap')):
        root = HOME/module.ID
        r = read(root/'summary.json')
        start = read(root/'start.json')
        plan = module.registration()
        check((plan if module is vertical else plan[0])==start
              and r['passed'] and not (r['authority'] or r['qualification'] or r['new_families'])
              and sha(root/'summary.json')==cfg[key] and sha(root/'scores.json')==r['scores']
              and sha(root/'lock.json')==r['lock'] and read(root/'lock.json')==
              dict(start=sha(root/'start.json'),predictions=sha(module.OUT/'predictions.json'))
              and r==dict(module.summary(read(root/'scores.json')),lock=r['lock'],scores=r['scores']),
              'unverified replay')
        for name in ('start','lock','scores','summary'):
            path = root/(name+'.json')
            check(sha(path)==sha(module.OUT/path.name),'changed optical record')
            files.append(path)
        sources.update(start['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed acquisition source')
    batch.update(stage=ID,binding=dict(batch['binding'],**cfg),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def channel():
    with patch.object(WIDE.ALIGNED.candidate,'WORKER',vertical.WORKER):
        return WIDE.ALIGNED.candidate.channel()


def worker(port,jobs):
    with (patch.multiple(previous,OUT=OUT,LUA=LUA,channel=channel),
          patch.object(SHARED,'channel',narrow.candidate.channel)):
        return previous.worker(port,jobs)


def seal():
    with patch.multiple(previous,OUT=OUT,LUA=LUA):
        return previous.seal()


def predict(exp,pin):
    with patch.object(previous,'channel',channel),patch.object(SHARED,'channel',narrow.candidate.channel):
        previous.predict(exp,pin)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        predict(exp,args.predict)
    elif args.score:
        with patch.multiple(grade,timing=timing,statistics=statistics):
            grade.score(exp,args.score)
            print('seal',sha(REPORT/'summary.json'),flush=True)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            with patch.object(RESIDENT,'ID',ID):
                RESIDENT.installation(args,batch)
        else:
            dest = DATA/(ID+'_install')
            proof = read(dest/'check.json')
            check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
                  and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
                  'installation mismatch')
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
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
