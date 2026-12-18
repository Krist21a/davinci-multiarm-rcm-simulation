"""Closed second-return rehearsal with pre-geometry visibility routing and native tracking."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_relax_probe_v5 as previous
from run_phase4_relax_probe_v5 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,Trial)
import phase4_visibility_route as study
import phase4_relax_refusal_audit as refusal

ID = 'phase4_relax_probe_v6'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '582f10575b39fd05bc7be4706a24e8b200e9db722bb6dae94b0a970319b8f9e7'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def inputs():
    cfg = read(SPEC)
    batch = previous.inputs()
    prior = batch['binding']['relax_protocol']
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID
          and cfg['seed_base']==prior['seed_base']+4 and batch==read(HOME/previous.ID/'registration.json')
          and all(cfg[k]==v for k,v in prior.items()
                  if k not in ('id','inherit','previous','change','seed_base')),'changed paired plan')
    old = HOME/previous.ID/'recovery'
    report = read(old/'summary.json')
    check(sha(old/'summary.json')==cfg['previous'] and report['safe']==4 and not report['passed']
          and sha(old/'scores.json')==report['scores'] and sha(old/'lock.json')==report['lock']
          and sha(old.parent/'lock.json')==report['physical'],'unbound V5')
    p = HOME/study.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==cfg['visibility'] and read(p/'start.json')==study.plan()
          and sha(p/'start.json')==read(p/'lock.json')['start']
          and s==dict(study.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and s['eligible'] and s['same_history']==20 and s['post']['intact']==s['entry']['lost']==0
          and not s['authority'] and not s['qualification'],'unsealed route')
    paths = [Path(__file__),SPEC,Path(previous.__file__),Path(study.__file__),Path(refusal.__file__),
             study.WORKER,study.WORKER.with_name('phase4_reference_scales.py'),
             old.parent/'registration.json',old.parent/'lock.json',old/'summary.json',old/'scores.json',
             old/'lock.json',*(p/(k+'.json') for k in ('start','summary','lock','scores'))]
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


def validate(row,initial):
    visual.terminal.validate(row,initial)
    if initial:
        study.verify(row.get('visibility_route'))
    else:
        check('visibility_route' not in row,'entry scale applied after incision')


@contextmanager
def optics():
    with (patch.object(visual.terminal,'WORKER',study.WORKER),previous.optics(),
          patch.object(visual.control,'validate',validate)):
        yield


def paired(exp,batch,d,measured,pred):
    result = visual.control.paired(exp,batch,d,measured,pred)
    if 'pair' in result:
        a,b = [item['pair']['wide']['visibility_route'] for item in (d,pred['pairs'])]
        check(a==b,'changed native routing')
        result['pair']['visibility_route'] = a
    return result


def summarize(rows,batch):
    report = refusal.summarize(rows,batch)
    initial = [r['visits']['pair'] for r in rows.values() if 'pair' in r['visits']]
    check(all('pair' in r['visits'] or not r['closures'] for r in rows.values()),'missing initial review')
    return dict(report,routed=sum(study.verify(v['visibility_route']) for v in initial),
                initial_accepted=sum(v['accepted'] for v in initial),reader=sha(study.WORKER))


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
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                with (action.clock.development(),patch.multiple(audit.chain,paired_decisions=paired,
                      initial=refusal.initial),patch.object(audit,'summarize',summarize)):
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
