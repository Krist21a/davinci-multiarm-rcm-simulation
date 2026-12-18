"""Recover the calibrated view after the second stroke, then reobserve and finish the cut."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_resume_v11 as previous
import phase4_wall_live as heading
import phase4_cross_live as approach
import phase4_adaptive_terminal as adaptive
import phase4_paired_return as wall
import phase4_second_live as stage
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_resume_surface as live

ID = 'phase4_visual_resume_v12'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'd904cb8207bdfb07e4874e5d6a4878887db99b98dfc090749f7f707a80e5af30'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241172 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha(HOME/previous.ID/'resume/summary.json')==cfg['previous']
          and sha256(live.script()).hexdigest()==batch['shutter'],'different preceding trial')
    sources = batch['acquisition_sources']
    summary = HOME/previous.ID/'resume/summary.json'
    info = read(summary)
    check(info['physical']==sha(HOME/previous.ID/'lock.json')
          and info['lock']==sha(HOME/previous.ID/'resume/lock.json')
          and info['scores']==sha(HOME/previous.ID/'resume/scores.json')
          and info['slots']==4 and info['resumed']==4 and info['verified']==2 and not info['qualification']
          and cfg['contour']==batch['binding']['resume_protocol']['contour']
          and cfg['scenarios']==list(live.SCENARIOS),'unbound camera exercise')
    prior = batch['binding']['resume_protocol']
    check(all(cfg[k]==prior[k] for k in prior if k not in ('id','inherit','seed_base','previous')),
          'changed recovery or optics')
    group = HOME/'phase4_pair_heading_v1'
    study = read(group/'summary.json')
    start = read(group/'start.json')
    check(sha(group/'summary.json')==cfg['pair_heading'] and study['passed'] and not study['authority']
          and study['selected']==approach.MODE==cfg['third_mode'] and study['pairs']==32
          and study['scores']==sha(group/'scores.json') and sha(group/'lock.json')==study['lock']
          and read(group/'lock.json')['start']==sha(group/'start.json'),'changed approach study')
    method = study['stats'][approach.MODE]
    check(method['invalid']==96 and not method['false_accepts'] and not method['lost'] and
          method['ready']==method['exact']==32 and start['prior']==cfg['center_preview'],
          'failed paired comparison')
    check(all(sha(ROOT/k)==v for k,v in start['sources'].items()),'changed approach estimator')
    sources.update(start['sources'])
    for p in (SPEC,Path(__file__),Path(approach.__file__),Path(approach.paired.__file__),summary,
              ROOT/'scripts/analysis/phase4_cross_audit.py',Path(previous.__file__),
              group/'summary.json',group/'start.json',group/'lock.json',group/'scores.json'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],resume_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed field cases')
    return batch


def worker(port,jobs):
    with approach.development(),heading.development(),wall.development(),stage.development(),adaptive.development():
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_cross_audit as audit
        exp = sys.modules[__name__]
        with approach.development(),heading.development(),live.development(),wall.development(),stage.development(),adaptive.development():
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                with patch.object(live.span.baseline,'near',adaptive.near):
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
