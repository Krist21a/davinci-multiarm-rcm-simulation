"""Closed staging with a rotated camera and two fresh support checks at the second return in a simulated task."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_approach_v1 as previous
import phase4_field_stage as transfer
import phase4_field_native as isolated
import phase4_field_recheck as task
import phase4_masked_arrival as candidate
import phase4_field_pairs as paired
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_field_step_lazy as live

ID = 'phase4_field_stage_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '714d107e817383394ee6290420e6de9f34848602ba131642af76b7f82a4dc54d'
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
          and summary['verified']==4 and summary['transfers']==summary['with_clearance']==3
          and summary['off_axis']==0 and cfg['noise_family']==transfer.NOISE==354
          and cfg['primary']=='native' and cfg['authority']=='closed_approach_and_placement_only'
          and not cfg['qualification'] and not cfg['independent_trials'],'changed design')
    batch = previous.registration()
    check(batch==read(old/'registration.json') and sha256(live.script()).hexdigest()==batch['shutter']
          and batch['closed_stage']['seed_base']==4241232,'changed controls')
    sources = batch['acquisition_sources']
    files = [SPEC,Path(__file__),base/'summary.json',old/'lock.json',Path(transfer.__file__),
             Path(transfer.direction.__file__)]
    parent_summary = cfg['previous']
    for tag,name in (('arrival','phase4_field_arrival_v1'),('placement','phase4_field_placement_v1')):
        folder = HOME/name
        item = read(folder/'summary.json')
        check(sha(folder/'summary.json')==cfg[tag] and sha(folder/'scores.json')==item['scores']
              and sha(folder/'lock.json')==item['lock'] and sha(folder/'start.json')==read(folder/'lock.json')['start']
              and item['parent']==parent_summary and not item['authority'] and not item['qualification'],
              'changed paired study')
        if tag=='placement':
            x = item['results']['native']
            check(x['proposed']==x['verified']==x['delayed_hold']==3 and not x['false_plan'] and
                  item['attempts']['reverse']==2 and not item['false_support']['reverse'],'missing candidate')
        parent_summary = cfg[tag]
        for k,v in read(folder/'start.json')['inputs'].items():
            check(sources.setdefault(k,v)==v,'conflicting reader')
        files.append(folder/'summary.json')
    for f in files:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed acquisition')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed population')
    return batch


def check_selection():
    import phase4_field_arrival as arrival_check
    import phase4_field_placement_study as study
    root = previous.OUT
    files = read(root/'lock.json')
    check(sha(root/'lock.json')==read(HOME/previous.ID/'field/summary.json')['physical'],'wrong source')
    batch = read(root/'registration.json')
    data = read(arrival_check.OUT/'predictions.json')['rows']
    prior = read(study.OUT/'predictions.json')['rows']
    for module in (study,arrival_check):
        check(sha(module.OUT/'lock.json')==read(HOME/module.ID/'summary.json')['lock']
              and read(module.OUT/'lock.json')==module.lock(module.OUT),'different optical source')
    with (patch.object(arrival_check.view,'trial',previous),
          transfer.s.live.instruments() as (ask,_),
          transfer.full_wall.channel(*first.archive.constants()) as sensor):
        for n in SLOTS:
            d = read(study.verified_file(root,n,files,'run.json'))
            a = d['approach']
            check(a['choice']==data[n]['remote']['choice'],'changed approach')
            if not a['choice']['selected']:
                check(prior[n] is None,'changed decision')
                continue
            ref = study.crop(root/n,files,'arrival',d['observations']['arrival']['digest'])
            stage = d['placement'] = dict(images={})
            windows = {}
            for i,k in enumerate(transfer.TAGS,4):
                windows[k] = study.child(n,d,k,'window',i,files)
                sensor.reset()
                photo = stage['images'][k] = task.eyes.capture(sensor,study.child(n,d,k,'native',i,files))
                check(photo['result']==prior[n]['outcomes']['native']['frames'][k]['result'],'changed blade')
            stage['reverse'] = transfer.control.reverse(a['rows'],*a['hold'].values(),windows,ask,ref)
            outcome = transfer.factory(d,batch)
            check(outcome['reason'] is None and outcome['candidate']==prior[n]['outcomes']['native']['plan']
                  and outcome['supported'] and not outcome['issued'],'inconsistent decision')
    print('paired V16 selections checked',len(SLOTS),flush=True)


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
        import phase4_field_stage_audit as audit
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
        previous.previous.nested_probe()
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
