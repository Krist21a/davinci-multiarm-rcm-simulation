"""V16 optical entry and two monitored cuts before a protected bilateral recovery rehearsal."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_relax_probe_v4 as previous
from run_phase4_relax_probe_v4 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE)
import run_phase4_visual_resume_v16 as visual
import phase4_differential_preload_audit as preload
import phase4_relax_interpolated_audit as audit

ID = 'phase4_relax_probe_v5'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'd9bef9e1fc3fea3622105b9fab550c1a082528c27769ff052b70f16a51927ec7'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
action = visual.control.action


def inputs():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and cfg['n']==len(SLOTS)==4
          and cfg['seed_base']==4241192,'changed paired rehearsal')
    roots = [HOME/x.ID for x in (visual,previous,preload)]
    check({p.name:sha(p/'registration.json') for p in roots}==cfg['parents'],'unbound parent')
    base,prior,loaded = [read(p/'registration.json') for p in roots]
    history = prior['binding']['relax_protocol']
    check(all(cfg[k]==history[k] for k in ('n','slots','purpose','fixture','sensing','result','execution'))
          and cfg['seed_base']==base['closed_stage']['seed_base']+4
          and all(base[k]==prior[k]==loaded[k] for k in ('cases','probes','shutter','controllers','station'))
          and all(base['binding'][k]==v for k,v in prior['binding'].items()
                  if k not in ('id','seed_base','relax_protocol'))
          and sha256(live.script()).hexdigest()==base['shutter'],'different controls')
    paths = []
    for root,section,key in zip(roots[:2],('resume','recovery'),('baseline','previous'),strict=True):
        folder = root/section
        proof = read(folder/'summary.json')
        check(sha(folder/'summary.json')==cfg[key] and proof['physical']==sha(root/'lock.json')
              and proof['lock']==sha(folder/'lock.json') and proof['scores']==sha(folder/'scores.json')
              and not proof['qualification'],'unsealed optical reference')
        if key=='baseline':
            check(proof['verified']==proof['active_references']==4 and proof['closures']==[4]*4,
                  'unverified V16 reference')
        else:
            check(proof['exact_five']==1 and not proof['passed'],'unverified V4 comparison')
        paths.extend([root/'lock.json',folder/'summary.json',folder/'scores.json',folder/'lock.json'])
    root = roots[2]
    proof = read(root/'summary.json')
    check(sha(root/'summary.json')==cfg['preload'] and proof['passed'] and proof['verified_preloads']==4
          and proof['raw']==sha(root/'lock.json') and read(root/'review.json')==preload.plan(proof['raw'])
          and proof==dict(preload.summarize(read(root/'scores.json')),review=sha(root/'review.json'),
              scores=sha(root/'scores.json'),predictions=proof['predictions'],raw=proof['raw']),
          'unverified physical reference')
    paths.extend(root/(n+'.json') for n in ('lock','review','scores','summary'))
    sources = prior['acquisition_sources']
    for other in (base['acquisition_sources'],loaded['acquisition_sources']):
        check(all(sources.get(k,v)==v for k,v in other.items()),'conflicting dependencies')
        sources.update(other)
    paths.extend(p/'registration.json' for p in roots)
    paths.extend([SPEC,Path(__file__),visual.SPEC,previous.SPEC,visual.terminal.WORKER])
    paths.extend(Path(m.__file__) for m in (visual,previous,preload,preload.exp,audit,audit.replay,
        action,action.clock,visual.stage,visual.stage.sensor,visual.control,visual.terminal,live,live.original))
    for p in paths:
        name,value = p.relative_to(ROOT).as_posix(),sha(p)
        check(sources.get(name,value)==value,'changed shared file')
        sources[name] = value
    prior['joint']['preload_sha256'] = proof['preload']
    prior.update(stage=ID,closed_stage=dict(prior['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(prior['binding'],id=ID,seed_base=cfg['seed_base'],relax_protocol=cfg))
    check(list(live.conditions(prior))==list(SLOTS),'wrong stimulus layout')
    return prior


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(SPEC)==batch['explicit_ranges']
          and all(sha(ROOT/k)==v for k,v in batch['acquisition_sources'].items()),'changed sources or seeds')
    return batch


class Trial(preload.exp.Setting,live.Trial):
    def challenge(self):
        # No new motion until the actual first reference and both near views are confirmed.
        d = self.data
        visual.control.validate(d['pair']['wide'],True)
        check(d['pair']['wide']['sampling']['calls']==1
              and d['adjustment']['proposal']['choice']['registration']['mode']==visual.stage.METHOD
              and len(d['follow']['proof']['second_surface'])==2,'optical route not exercised')
        super().challenge()


@contextmanager
def optics():
    with (patch.object(span.depth,'channel',border.channel),visual.control.development(),
          visual.terminal.development(),visual.stage.development()):
        yield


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
                with (action.clock.development(),patch.object(audit.chain,'paired_decisions',visual.control.paired)):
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
