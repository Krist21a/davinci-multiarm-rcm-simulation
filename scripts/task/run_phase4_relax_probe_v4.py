"""Bilateral support rehearsal at a second closed return in a disposable stepped simulation."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_relax_probe_v2 as previous
import run_phase4_left_preload_v2 as support
import phase4_left_preload_audit as preload
from phase4_left_grasp import policy,correction
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_smooth_support as live
import phase4_angled_border as comparison
from phase4_angled_border import span,border

ID = 'phase4_relax_probe_v4'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '9da534ec824b8cbd6821728d9b728dc75b52d1604fac1134b505a878da2fbcc3'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241100 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha(HOME/previous.ID/'recovery/summary.json')==cfg['previous']
          and sha256(live.script()).hexdigest()==batch['shutter'],'different preceding trial')
    root = HOME/support.ID
    physical = support.registration()
    proof = read(root/'summary.json')
    check(physical==read(root/'registration.json') and sha(root/'summary.json')==cfg['preload']
          and proof==dict(preload.summarize(read(root/'scores.json')),scores=sha(root/'scores.json'),
                           raw=sha(root/'lock.json'),audit=sha(Path(preload.__file__)))
          and proof['passed'] and proof['preload']==physical['joint']['preload_sha256']
          and physical['probes']==batch['probes'] and physical['cases']==batch['cases']
          and physical['shutter']==batch['shutter'],'unverified preload transfer')
    batch['joint']['preload_sha256'] = proof['preload']
    sources = batch['acquisition_sources']
    sources.update(physical['acquisition_sources'])
    folder = HOME/comparison.ID
    old = HOME/cfg['interrupted']
    files = read(folder/'inventory.json')
    design = read(folder/'start.json')
    check(sha(folder/'summary.json')==cfg['contour'] and cfg['interrupted']==comparison.exp.ID
          and sha(old/'registration.json')==files['registration.json']
          and sha(old/'outcomes.json')==files['outcomes.json'] and not (old/'lock.json').exists()
          and read(folder/'summary.json')==dict(comparison.summary(read(folder/'frames.json')),
              **{k:sha(folder/(k+'.json')) for k in ('inventory','start','frames')})
          and all(sha(ROOT/k)==v for k,v in design['sources'].items()),'unverified contour comparison')
    sources.update(design['sources'])
    for p in (folder/'summary.json',folder/'inventory.json',folder/'frames.json',folder/'start.json',
              old/'registration.json',old/'outcomes.json',comparison.exp.SPEC,Path(comparison.exp.__file__)):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    for p in (root/'registration.json',root/'summary.json',root/'lock.json',root/'scores.json',
              ROOT/'scripts/analysis/phase4_relax_interpolated_audit.py'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    for p in (SPEC,Path(__file__),Path(live.__file__),Path(live.optical.__file__),
              Path(live.drive.__file__),Path(live.fixture.__file__),Path(live.s.__file__),
              ROOT/'scripts/task/run_bilateral_tension_v1.py',ROOT/'scripts/learn/s2b_m6a_policy.py',
              live.fixture.PROTOCOL,HOME/previous.ID/'recovery/summary.json',HOME/previous.ID/'recovery/scores.json'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],relax_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'wrong stimulus layout')
    return batch


def worker(port,jobs):
    with patch.object(policy,'correction',correction),patch.object(span.depth,'channel',border.channel):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_relax_interpolated_audit as audit
        exp = sys.modules[__name__]
        with patch.object(span.depth,'channel',border.channel):
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        check(live.script()==previous.live.script(),'unexpected optics change')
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
