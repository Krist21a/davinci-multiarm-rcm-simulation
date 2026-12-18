"""Exercise the measured inner initial wide sampler in four new markerless trials."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_resume_v13 as previous
import phase4_reference_control as control
import phase4_reference_sequence as sequence
import phase4_wall_live as heading
import phase4_cross_live as approach
import phase4_adaptive_terminal as adaptive
import phase4_paired_return as wall
import phase4_second_live as stage
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_resume_surface as live

ID = 'phase4_visual_resume_v14'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'ac7f11239bf372060efe576f95d1600c7e8ff13a908efda169e7d9809b81cc13'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241180 and len(SLOTS)==cfg['n']==4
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
    for module,key in ((sequence.evidence,'reference_segments'),(sequence,'reference_sequence')):
        group = HOME/module.ID
        output = read(group/'summary.json')
        check(sha(group/'summary.json')==cfg[key] and read(group/'start.json')==module.plan()
              and output==dict(module.summarize(read(group/'scores.json')),
                               lock=sha(group/'lock.json'),scores=sha(group/'scores.json'))
              and read(group/'lock.json')==module.lock(module.OUT)
              and not output['authority'] and not output['qualification'],'unverified optical study')
        if module is sequence:
            check(output['passed'] and sum(x['posts'] for x in output['counts'].values())==25,
                  'different sequential comparison')
        else:
            check(output['verified'] and output['matched']==259 and output['changed']==92,
                  'unverified reference process')
        sources.update(module.plan()['sources'])
        for keyfile in ('start','lock','scores','summary'):
            p = group/(keyfile+'.json')
            check(sha(p)==sha(module.OUT/p.name),'changed optical receipt')
            sources[p.relative_to(ROOT).as_posix()] = sha(p)
    benchmark = sequence.evidence.original
    check(benchmark.paths()['combined']==[control.route.WORKER.name]*2
          and benchmark.read(HOME/benchmark.ID/'lock.json')==benchmark.lock(benchmark.OUT),
          'changed reference process')
    sources.update(benchmark.plan()['sources'])
    for p in (SPEC,Path(__file__),Path(previous.__file__),summary,control.route.WORKER,
              Path(control.__file__),Path(control.route.__file__),Path(control.audit.__file__),
              Path(benchmark.__file__),HOME/benchmark.ID/'start.json',HOME/benchmark.ID/'lock.json'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],resume_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed field cases')
    return batch


def worker(port,jobs):
    with (control.development(),approach.development(),
          heading.development(),wall.development(),stage.development(),adaptive.development()):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_cross_audit as audit
        exp = sys.modules[__name__]
        with (control.development(),approach.development(),
              heading.development(),live.development(),wall.development(),stage.development(),adaptive.development()):
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                with patch.object(live.span.baseline,'near',adaptive.near):
                    control.score(exp,args.score)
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
