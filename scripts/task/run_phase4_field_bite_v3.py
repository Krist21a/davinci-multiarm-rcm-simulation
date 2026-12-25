"""Paired online verification of same-angle support matching and a two-frame post read."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_bite_v2 as attempt
import phase4_field_bite_feedback as transfer
from run_phase4_field_bite_v2 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    previous,candidate,paired,live,task,MODE)

ID = 'phase4_field_bite_v3'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '2e2012c0b988d8ebd44c81cd9254dff19af100ffb87f2c4dec29550756c0039e'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    batch = attempt.registration()
    cfg = read(SPEC)
    prior = HOME/attempt.ID
    report = prior/'field/summary.json'
    optical_root = HOME/'phase4_field_bite_replay_v2'
    replay = optical_root/'summary.json'
    physical = read(report)
    proof = read(replay)
    totals = proof['counts']
    before = read(attempt.SPEC)
    check(sha(SPEC)==PIN and cfg==dict(before,id=ID,previous_attempt=sha(report),optical_replay=sha(replay),
                                      change=cfg['change'])
          and batch==read(prior/'registration.json') and physical['attempts']==3 and physical['third']==1
          and physical['safe']==physical['paired']==4 and not physical['off_axis']
          and sha(prior/'lock.json')==physical['physical'] and sha(prior/'field/scores.json')==physical['scores']
          and sha(optical_root/'lock.json')==proof['lock']==physical['optical']
          and proof['parent']==sha(report) and not proof['authority'] and not proof['qualification']
          and totals['candidate']==totals['confirmed_alternative']==2 and totals['closed_agreement']==1
          and not totals['false_alternative'] and sha(optical_root/'scores.json')==proof['scores'],
          'unverified open and post replay')
    sources = batch['acquisition_sources']
    for f in [SPEC,Path(__file__),Path(transfer.__file__),report,replay,prior/'lock.json',optical_root/'lock.json']:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'source mismatch')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS) and transfer.World is attempt.transfer.World
          and transfer.Trial.third is attempt.transfer.Trial.third,'different motion protocol')
    return batch


def feedback_check():
    import phase4_field_bite_replay as prior
    from phase4_field_bite import STAGE,NAMES
    root = attempt.OUT
    files = read(root/'lock.json')
    check(sha(root/'lock.json')==read(HOME/attempt.ID/'field/summary.json')['physical']
          and sha(prior.OUT/'lock.json')==sha(HOME/prior.ID/'lock.json')
          and prior.lock(prior.OUT)==read(prior.OUT/'lock.json'),'changed optical record')
    predictions = read(prior.OUT/'predictions.json')['rows']
    model = first.reach.constants()[0]
    counts = [0,0,0]
    with transfer.s.live.instruments() as (ask,_):
        for n,record in predictions.items():
            d = read(prior.verified_file(root,n,files,'run.json'))
            if not record['frames']:
                check('camera_stroke' not in d,'unexplained refusal')
                continue
            cycle = d['camera_stroke']
            far = record['remote']['items']['field_3']['row']
            last = None
            for i,(k,rec) in enumerate(record['frames'].items()):
                shot = {a:b for a,b in d[k].items() if a not in ('reason','decision','consumed')}
                shot['consumed'] = False
                check(k==NAMES[i],'changed open order')
                event = cycle['hold'][k]
                if i==0 and transfer.eligible(event):
                    old = {j:prior.crop(root/n,files,j+'_window',d[j+'_window']['digest']) for j in STAGE}
                    work = prior.pixels(n,d,files,k+'_work',(1088,1152))
                    ref = prior.crop(root/n,files,'arrival',d['observations']['arrival']['digest'])
                    choice = transfer.same_angle(ask,ref,old,work,event,shot,d['placement'])
                    check(choice['accepted'] and rec['comparison']['possible'] and
                          all(prior.prior.span(x)['measurement']==rec['comparison']['candidates'][j]['measurement']
                              for j,x in choice['events'].items()),'unmatched alternate supports')
                    event = choice['events'][STAGE[-1]]
                    counts[0] += 1
                sample = dict(cycle,hold={k:event})
                value = transfer.decide(shot,rec['image'],sample,i,far,model,last)
                if i>=2:
                    check(value==record['closed_pair']['readings'][i-2],'unmatched closed read')
                    counts[1] += 1
                else:
                    check(value==(rec['decision'] or rec['comparison']['decision']),'different open read')
                    counts[2] += 1
                last = dict(shot,decision=value,consumed=True)
    check(counts==[2,2,4],'incomplete comparison')
    print('feedback verified',counts,flush=True)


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
        import phase4_field_bite_feedback_audit as audit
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
        print('shutter dispatch',transfer.prior.verify_dispatch(),flush=True)
        attempt.failed.check_selection()
        feedback_check()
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
