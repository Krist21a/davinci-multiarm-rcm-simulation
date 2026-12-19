"""Cross previously simulated opposite excursions with consecutive passive dual observations."""
from pathlib import Path
from functools import partial
import shutil
import sys
from unittest.mock import patch

import run_phase4_peak_return_v1 as parent_run
from run_phase4_peak_return_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    previous,observer)
import phase4_direction_pair as live
import phase4_direction_pair_reader as vision
import phase4_signed_approach as earlier
import phase4_reversal_memory as study
import phase4_dual_confirmation as extra

STUDY = 'phase4_reversal_pair_v1'
SPEC = ROOT/'config/task'/(STUDY+'.json')
PIN = 'cb9465697b14d6d767445173604ec0862f96ecfacf50c5762cab3897c965fc5f'
MODE = live.MODE


def configure(arm):
    global ID,OUT,STAGE,LUA,REPORT,ARM
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==STUDY and arm in ('high','low'),'wrong approach')
    ARM = arm
    ID = 'phase4_reversal_'+arm+'_v1'
    OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
    LUA,REPORT = OUT/'combined.lua',OUT/'audit'
    live.ORDERS = tuple(tuple(t) for t in cfg['orders'][arm])


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['inherit']==parent_run.ID and cfg['n']==4
          and cfg['orders'][ARM]==[list(o) for o in live.ORDERS] and cfg['ticks']==list(live.TICKS)
          and cfg['hd_ticks']==list(live.HD_TICKS) and cfg['step_m']==live.STEP
          and cfg['limit_m']==live.LIMIT and not cfg['authority'] and not cfg['qualification']
          and cfg['primary']==live.fusion.PRIMARY and cfg['width']==live.fusion.WIDTH,'changed protocol')
    batch = parent_run.registration()
    check(batch==read(HOME/parent_run.ID/'registration.json') and list(batch['cases'])==list(SLOTS),
          'different closed fixture')
    base = HOME/parent_run.ID/'field'
    p = HOME/earlier.ID
    frozen = earlier.original
    check(sha(base/'summary.json')==cfg['previous'] and read(base/'summary.json')['verified']==4
          and read(base/'summary.json')['physical']==sha(parent_run.OUT/'lock.json')==sha(base.parent/'lock.json')
          and sha(p/'summary.json')==cfg['exploration']==sha(earlier.OUT/'summary.json')
          and sha(p/'scores.json')==read(p/'summary.json')['scores']
          and sha(p/'lock.json')==read(p/'summary.json')['lock']==sha(earlier.OUT/'lock.json')
          and earlier.lock(earlier.OUT)==read(p/'lock.json') and earlier.plan()==read(p/'start.json')
          and cfg['baseline']==frozen.PINS[frozen.NEW] and cfg['radii']==frozen.plan()['radii']
          and cfg['limits_mm']==read(earlier.OUT/'predictions.json')['all'][frozen.NEW]['limits'],
          'changed calibration')
    q = HOME/study.ID
    m = read(q/'summary.json')
    check(cfg['selection']==sha(q/'summary.json')==sha(study.OUT/'summary.json') and m['selected']==4
          and sha(q/'scores.json')==m['scores'] and sha(q/'lock.json')==m['lock']
          and study.lock(study.OUT)==read(q/'lock.json') and read(q/'start.json')==study.plan()
          and m==dict(study.summarize(read(q/'scores.json')),lock=m['lock'],scores=m['scores'])
          and cfg['orders'][ARM]==[[4*x for x in study.order(4,'in' if ARM=='high' else 'out')]]*4,
          'different preselected mechanical history')
    sources = batch['acquisition_sources']
    modules = (study,extra,extra.wide,live,parent_run,live.baseline,vision,vision.interval,earlier,frozen,frozen.eye)
    for path in (SPEC,Path(__file__),*(Path(m.__file__) for m in modules),base/'summary.json',p/'summary.json',q/'summary.json'):
        key = path.relative_to(ROOT).as_posix()
        check(sources.setdefault(key,sha(path))==sha(path),'source conflict')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed acquisition source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg,approach=ARM))
    return batch


EXTRA = 'final_wide'


class Trial(live.Trial):
    def capture_hd(self,i):
        super().capture_hd(i)
        if i==4:
            def guard():
                stamp = self.snapshot()
                check(stamp.closed and stamp.parked and stamp.closures==2 and stamp.tick==383
                      and self.w.locked and stamp.epoch==14,'unprotected confirmation')
                return self.field_state(),live.s.arms(self.w)
            extra.Trial.extra(self,EXTRA,live.HD_KEYS[i],5,guard)


def worker(arm,port,jobs):
    configure(arm)
    batch = read(OUT/'registration.json')
    check(batch['stage']==ID and batch['binding']['approach']==arm and
          batch['binding']['field_protocol']==read(SPEC),'wrong child process binding')
    with patch.object(live,'Trial',Trial):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    configure(args.approach)
    check(args.host in ("127.0.0.1","localhost") and args.port==24780 and args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_reversal_pair_audit as audit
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
        pilot.collect(args,batch,partial(worker,ARM))
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--approach',required=True,choices=('high','low'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
