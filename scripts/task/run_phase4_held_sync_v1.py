"""One additional synchronized wide exposure during four closed-cutter return replays."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build','analysis')]
import run_phase4_bank_stress_v1 as base
from run_phase4_bank_stress_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    previous,observer,live,MODE)
import phase4_third_crossover as wide
import phase4_held_residual as comparison
import phase4_bank_stress_audit as audit

ID = 'phase4_held_sync_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '5a01df7870975635433e12813aec9333d284a32b247a07409be6acd2b6249f41'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA,REPORT = OUT/'combined.lua',OUT/'audit'
TAG = 'held_wide'
SERIAL = 31


def schedule(cfg):
    check(cfg['id']==ID and cfg['inherit']==base.ID and cfg['n']==len(SLOTS)==4
          and cfg['wide_serial']==SERIAL and cfg['wide_tick']==live.HD_TICKS[-1]==383
          and cfg['hd_ticks']==list(live.HD_TICKS) and cfg['ticks']==list(live.TICKS)
          and cfg['step_m']==live.STEP and cfg['limit_m']==live.LIMIT
          and cfg['primary']==live.fusion.PRIMARY and cfg['width']==live.fusion.WIDTH
          and not (cfg['authority'] or cfg['qualification'] or cfg['independent_trials']),'wrong design')
    result = tuple(tuple(x) for x in cfg['orders'])
    with patch.object(live,'ORDERS',result):
        for i,order in enumerate(result):
            steps = list(live.trajectory(order))
            check(len(steps)==14 and steps[-1][1]==([0.,-.0001] if i in (0,3) else [0.,0.]),
                  'incorrect perturbation')
    return result


def registration():
    check(sha(SPEC)==PIN,'changed protocol')
    cfg = read(SPEC)
    orders = schedule(cfg)
    batch = base.registration()
    check(batch==read(HOME/base.ID/'registration.json') and list(batch['cases'])==list(SLOTS)
          and cfg['noise_source']=='phase4_field_probe_v3'
          and batch['binding']['seed_base']==4241116,'changed fixture')
    paths = [SPEC,Path(__file__),*(Path(m.__file__) for m in
             (base,wide,live,comparison,comparison.base,comparison.previous,comparison.eye,comparison.peak,audit))]
    for key in ('start','lock','scores','summary'):
        f = HOME/comparison.ID/(key+'.json')
        check(sha(f)==sha(comparison.OUT/f.name),'changed historical record')
        paths.append(f)
    p = HOME/comparison.ID
    check(sha(p/'summary.json')==cfg['prior'] and sha(p/'scores.json')==read(p/'summary.json')['scores']
          and sha(p/'lock.json')==read(p/'summary.json')['lock'],'changed previous scores')
    for i,(group,seq) in enumerate(zip(cfg['groups'],orders,strict=True)):
        root = HOME/group
        reg = read(root/'registration.json')
        check(sha(root/'lock.json')==cfg['sources'][group]==sha(DATA/group/'lock.json')
              ==read(root/'field/summary.json')['physical'] and
              sha(root/'field/summary.json')==comparison.PINS[group]
              and sha(root/'registration.json')==read(root/'lock.json')['registration.json']
              and reg['binding']['seed_base']==batch['binding']['seed_base'] and list(reg['cases'])==list(SLOTS)
              and reg['binding']['field_protocol']['orders'][i]==list(seq),'different original schedule')
        paths.extend([root/'registration.json',root/'lock.json',root/'field/summary.json'])
    sources = batch['acquisition_sources']
    for f in paths:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'different source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    return batch


class Trial(live.Trial):
    def capture_hd(self,i):
        super().capture_hd(i)
        if i!=4:
            return
        w,d = self.w,self.data
        name = live.HD_KEYS[i]
        hd,pair = d[name],d['third']
        at = self.snapshot()
        arms = live.s.arms(w)
        target = w.receiver.targets['wide']
        check(at.tick==len(self.raw)==hd['steps']==383 and at.stamp==hd['stamp'] and arms==hd['arms']
              and at.epoch==14 and not w.next_arm and d['field']['complete'] and d['recovery']['complete']
              and d['field']['frames']==list(live.KEYS) and pair['render_targets']['wide']==target
              and w.receiver.sequence==20 and TAG not in d and TAG not in self.open_images,
              'not at locked endpoint')
        frames,row = wide.capture(w.sim,target,pair,at.stamp,d['seed'],SERIAL)
        check(self.snapshot()==at and live.s.arms(w)==arms and w.receiver.sequence==20 and not w.next_arm
              and row['digest'] not in [d[k]['digest'] for k in (*live.KEYS,*live.HD_KEYS)]
              and row['digest']==wide.camera.optics.fingerprint(frames),'stale or moving endpoint')
        self.open_images[TAG] = frames
        d[TAG] = dict(row,hd=name,paired_digest=hd['digest'],steps=at.tick,stamp=at.stamp,authority=False)
        print('synchronized held endpoint',at.tick,flush=True)


def worker(port,jobs):
    with patch.multiple(live,Trial=Trial,ORDERS=schedule(read(SPEC))):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    files = live.seal(OUT,LUA)
    for n in SLOTS:
        f = OUT/n/(TAG+'.npz')
        if f.exists():
            check(files[f.relative_to(OUT).as_posix()]==sha(f),'unsealed wide evidence')
    return files


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong paths')
    batch = registration()
    if args.predict or args.score:
        check(batch==read(OUT/'registration.json') and read(OUT/'lock.json')==seal(),'changed acquisition')
        with patch.object(live,'ORDERS',schedule(read(SPEC))):
            action = audit.predict if args.predict else audit.score
            action(sys.modules[__name__],args.predict or args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F folders')
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=live.install):
            RESIDENT.installation(args,batch)
    else:
        dest = DATA/(ID+'_install')
        proof = read(dest/'check.json')
        check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
              and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
              'different installation')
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
