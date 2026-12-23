"""One registered third stroke under the existing progress, blade and support guards."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_stage_v1 as previous
import phase4_field_bite as transfer
import phase4_field_native as isolated
import phase4_field_recheck as task
import phase4_masked_arrival as candidate
import phase4_field_pairs as paired
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_field_step_lazy as live

ID = 'phase4_field_bite_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'e90351cc0cca2cc795168ff4866d0310258affe24c1f4853fc2d123445037b18'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    old = HOME/previous.ID
    base = old/'field'
    summary = read(base/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and
          cfg['previous']==sha(base/'summary.json') and sha(base/'scores.json')==summary['scores']
          and sha(base/'lock.json')==summary['lock'] and sha(old/'lock.json')==summary['physical']
          and summary['verified']==4 and summary['transfers']==summary['adjustments']==summary['with_clearance']==3
          and summary['off_axis']==0 and cfg['noise_family']==transfer.NOISE==354 and cfg['primary']=='native'
          and cfg['authority']=='one_third_stroke' and not cfg['qualification'] and not cfg['independent_trials'],
          'changed design')
    batch = previous.registration()
    check(batch==read(old/'registration.json') and sha256(live.script()).hexdigest()==batch['shutter']
          and batch['closed_stage']['seed_base']==4241232,'changed controls')
    sources = batch['acquisition_sources']
    files = [SPEC,Path(__file__),base/'summary.json',old/'lock.json',Path(transfer.__file__),
             Path(transfer.timeline.__file__),Path(transfer.progress.__file__)]
    for tag,name in (('stage','phase4_field_stage_replay_v1'),('sweep','phase4_field_sweep_v1'),
                     ('span','phase4_field_span_v1')):
        folder = HOME/name
        item = read(folder/'summary.json')
        check(sha(folder/'summary.json')==cfg[tag] and sha(folder/'scores.json')==item['scores']
              and not item['authority'] and not item['qualification'],'changed paired study')
        files.append(folder/'summary.json')
        if tag=='span':
            check(item['exposures']==24 and item['failures']==4,'missing refusal control')
            continue
        check(item['parent']==cfg['previous' if tag=='stage' else 'stage']
              and sha(folder/'lock.json')==item['lock'] and sha(folder/'start.json')==read(folder/'lock.json')['start'],
              'changed source')
        if tag=='stage':
            x = item['counts']
            check(x['confirmed']==x['limiter']==x['adjustments']==3 and x['paired']==4
                  and not x['false_plan'] and not x['false_support'],'unsupported placement')
        else:
            check(item['counts']['exact_both']==3 and item['counts']['intact']==6
                  and item['counts']['exact_shifted']==8,'unverified static sweep')
        for k,v in read(folder/'start.json')['inputs'].items():
            check(sources.setdefault(k,v)==v,'conflicting acquisition dependency')
    for f in files:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed acquisition')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed population')
    return batch


def check_selection():
    import phase4_field_stage_replay as audit
    root = previous.OUT
    files = read(root/'lock.json')
    recorded = read(HOME/audit.ID/'summary.json')
    check(sha(root/'lock.json')==read(HOME/previous.ID/'field/summary.json')['physical']
          and sha(audit.OUT/'lock.json')==recorded['lock'] and read(audit.OUT/'lock.json')==audit.lock(audit.OUT),
          'unverified optical history')
    rows = read(audit.OUT/'predictions.json')['rows']
    batch,_,measured,pairs,_ = audit.audit.replay.verify(previous,read(audit.OUT/'start.json')['source'])
    model = first.reach.constants()[0]
    original = transfer.progress.reserve
    for n,row in rows.items():
        d = read(audit.verified_file(root,n,files,'run.json'))
        if not row['reservation']:
            check(not d.get('placement') and not d['approach']['choice']['selected'],'unexplained rejection')
            continue
        def compare(veto,plan,images,observations,station,kinematics):
            if veto.last.closures!=2:
                return original(veto,plan,images,observations,station,kinematics)
            check(station==d['recheck']['rows']['field_3'] and d['placement']['staged']['proof']==plan,
                  'different staged decision')
            with patch.object(transfer.progress,'reserve',original):
                return transfer.reserve(veto,d['placement'],station,kinematics)
        with patch.object(transfer.progress,'reserve',compare):
            outcome = audit.reservation(d,batch,measured[n],pairs[n],row,model)
        check(outcome==row['reservation'] and outcome['proposal'],'unmatched optical advance')
    check(transfer.STEPS==tuple(transfer.BASE+t for t in transfer.chain.STEPS[4:]),'wrong opening timestamps')
    print('closed advance history checked',len(SLOTS),flush=True)


def worker(port,jobs):
    check(candidate.pool.prior is optical,'unexpected arrival reader')
    with (patch.object(paired,'Trial',transfer.Trial),patch.object(live,'World',transfer.World),
          patch.object(candidate.pool,'channel',candidate.channel)):
        return paired.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.port==24780 and args.host=='127.0.0.1' and args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_field_bite_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            with patch.object(candidate.pool,'channel',candidate.channel):
                audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        previous.previous.previous.nested_probe()
        check_selection()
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
