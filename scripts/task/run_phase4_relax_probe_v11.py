"""Closed second-return rehearsal with response-dependent braking on the original motor grid."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_relax_probe_v7 as previous
from run_phase4_relax_probe_v7 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation)
import run_phase4_relax_probe_v10 as prior
import phase4_damped_hold as study
import phase4_transverse_audit as test
from phase4_transverse_recovery import Trial

ID = 'phase4_relax_probe_v11'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'dc45d0f94eb8b228979992c9d24f95f0fd2b394de65b855f081a4f732ddb2480'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def inputs():
    cfg = read(SPEC)
    batch = prior.inputs()
    v10 = batch['binding']['relax_protocol']
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==prior.ID
          and cfg['seed_base']==v10['seed_base']+4 and batch==read(HOME/prior.ID/'registration.json')
          and all(cfg[k]==v for k,v in v10.items()
                  if k not in ('id','inherit','previous','change','seed_base')),'changed paired plan')
    old = HOME/prior.ID/'recovery'
    report = read(old/'summary.json')
    check(sha(old/'summary.json')==cfg['previous'] and report['safe']==4 and report['injected']==2 and not report['incorrect_requests']
          and not report['passed'] and sha(old/'scores.json')==report['scores']
          and sha(old/'lock.json')==report['lock'] and sha(old.parent/'lock.json')==report['physical'],
          'unbound V10')
    p = HOME/study.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==cfg['damping'] and read(p/'start.json')==study.plan()
          and read(p/'lock.json')['start']==sha(p/'start.json')
          and s==dict(study.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and s['eligible'] and s['updates']==12 and s['neutral']==s['shorter']==2
          and s['distinct_changed']==1 and not s['authority'] and not s['qualification'],
          'unverified damping comparison')
    paths = [Path(__file__),SPEC,Path(prior.__file__),Path(study.__file__),Path(study.control.__file__),
             *(p/(k+'.json') for k in ('start','lock','scores','summary')),
             *(ROOT/k for k in study.plan()['sources']),
             old.parent/'registration.json',old.parent/'lock.json',old/'summary.json',old/'scores.json',
             old/'lock.json']
    sources = batch['acquisition_sources']
    for f in paths:
        k,v = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.get(k,v)==v,'changed registered file')
        sources[k] = v
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],relax_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'different trial order')
    return batch


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(SPEC)==batch['explicit_ranges']
          and all(sha(ROOT/k)==v for k,v in batch['acquisition_sources'].items()),'changed sources or seeds')
    return batch


@contextmanager
def optics():
    with prior.optics(),patch.object(audit.optical,'Recovery',study.control.Recovery):
        check(live.optical.Recovery is audit.session.optical.Recovery is study.control.Recovery
              and visual.stage.current.closed is prior.closed,'wrong recovery or second planner')
        yield


def summarize(rows,batch):
    report = prior.summarize(rows,batch)
    shorter = []
    for slot,row in rows.items():
        used = 0.
        for shot in row['recovery']['shots']:
            answer = shot.get('decision')
            if not answer or answer['transition']!='RECOVER_TENSION':
                continue
            proof = answer['feedback']
            nominal = min(.001*1.5*shot['measured']['e_out_mm'],.0006,.0015-used)
            requested = answer['requested_m']
            check(abs(proof['nominal_m']-nominal)<1.e-15 and 0.<requested<=proof['nominal_m']
                  and proof['micro_m']==answer['micro_m'] and sum(proof['micro_m'])==requested,
                  'changed original command or prefix')
            if requested<proof['nominal_m']:
                shorter.append(dict(slot=slot,tick=shot['tick'],nominal_mm=1000.*proof['nominal_m'],
                                    requested_mm=1000.*requested))
            used += requested
    return dict(report,damping=sha(Path(study.control.__file__)),shorter=shorter)


def worker(port,jobs):
    with (patch.object(policy,'correction',correction),optics(),action.paused.development(),
          action.clock.development(),patch.object(live,'Trial',Trial)):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        exp = sys.modules[__name__]
        with optics(),action.paused.development():
            check(registration()==read(OUT/'registration.json'),'different acquisition')
            if args.predict:
                with patch.object(audit.replay,'one',test.one):
                    audit.predict(exp,args.predict)
            else:
                with (action.clock.development(),patch.multiple(audit.chain,paired_decisions=previous.previous.paired,
                      initial=review6.initial),patch.multiple(audit,summarize=summarize,recovery=test.recovery)):
                    audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    root = preload.OUT
    check(sha(root/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(root/'lock.json')==preload.exp.seal()
          and sha(root/'summary.json')==read(SPEC)['preload'],'different live preload histories')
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
    parser.description = __doc__
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
