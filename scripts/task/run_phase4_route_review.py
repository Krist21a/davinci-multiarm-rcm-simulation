"""First-cut simulation using the independently checked ECM route and original vetoes."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_canonical_review as previous
from run_phase4_canonical_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,MODE,CLOCKS,grade,camera,entry,receipt,post_receipt,clocks,ranges,script,statistics,
    World,Reader,predict)
import run_phase4_ecm_route as route

ID = 'phase4_route_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'ffa34233cbbabe42121ad0d2f6c2c3eec20f86636644d5720f1a76d6bdaffa1b'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/previous.ID
CLOSED = HOME/route.ID
RESIDENT = previous.prior
VISIT = RESIDENT.VISIT


def staged(native,kind):
    """Add passive copies of completed receipts. The route and all vetoes are unchanged."""
    raw = route.staged(native,kind,2)
    check(route.source.digest(raw)==read(CLOSED/'registration.json')['comparison']['controllers'][2],
          'unverified all-filtered route')
    start,end = '    local last,number=nil,0','        last.accepted=accepted'
    check(raw.count(start)==raw.count(end)==1,'unexpected receipt hooks')
    book = """
    local receipts={}
    function phase4CompletedRoutes(stamp,serial)
        assert(not active and stamp==sim.getSimulationTime() and serial==number)
        assert(#receipts==number and (serial==2 or serial==4))
        return {receipts[serial-1],receipts[serial]}
    end"""
    return raw.replace(start,start+book).replace(end,end+'\n        receipts[number]=last')


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241012 and cfg['n']==len(SLOTS)==4
          and cfg['inherit']==previous.ID and cfg['spec']==sha(previous.SPEC),'changed review plan')
    explicit = ranges.check_registration(SPEC)
    closed = read(CLOSED/'summary.json')
    control = read(BASE/'audit/summary.json')
    check(cfg['report']==sha(BASE/'audit/summary.json') and control['verified_bites']==control['second_verified']==4
          and not control['passed'] and control['pipeline']['timely']==0
          and control['physical']==sha(BASE/'lock.json') and control['lock']==sha(BASE/'audit/lock.json')
          and control['scores']==sha(BASE/'audit/scores.json'),'unverified optical control')
    check(cfg['route']==sha(CLOSED/'summary.json') and closed['passed'] and closed['physical']
          and closed['faster_in_both'] and closed['filtered_states']==288
          and closed['scores']==sha(CLOSED/'scores.json') and closed['lock']==sha(CLOSED/'lock.json')
          and read(CLOSED/'lock.json')==route.seal()
          and closed==dict(route.summary(read(CLOSED/'scores.json')),lock=closed['lock'],scores=closed['scores']),
          'unverified closed route')
    plan = read(CLOSED/'registration.json')
    check(plan==route.registration(),'route sources changed')
    batch = previous.registration()
    check(batch==read(BASE/'registration.json') and batch['explicit_ranges']==explicit
          and batch['controllers']==plan['comparison']['versions'],'changed optical or mechanical source')
    proof = read(route.PROOF)
    native = route.scene.simtools.refreshed_controller_source(proof['prefix']+route.source.MARK,tissue=True)
    code = staged(native,'stock')
    versions = dict(batch['controllers'],original=route.source.digest(code),
                    monitored=route.source.digest(code+'\n'+route.source.SNAP.read_text(encoding='ascii')))
    files = [Path(__file__),SPEC,Path(previous.__file__),previous.SPEC]
    for folder,keys in ((CLOSED,('registration','outcomes','lock','scores','summary')),
                        (BASE,('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary'))):
        for key in keys:
            p = folder/(key+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'changed reference')
            files.append(p)
    sources = batch['acquisition_sources']
    sources.update(plan['acquisition_sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed input')
    batch.update(stage=ID,binding=dict(batch['binding'],**cfg),controllers=versions,
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def visit(trial,records=None):
    ref = records is not None
    key = 'pair' if ref else 'second'
    try:
        return VISIT(trial,records)
    finally:
        row = trial.data.get(key,{})
        if 'returned' in row and 'elapsed_ms' in row:
            row['route_audit'] = trial.w.call('phase4CompletedRoutes',row['stamp'],2 if ref else 4)


def worker(port,jobs):
    with (patch.multiple(previous,OUT=OUT,LUA=LUA),patch.object(RESIDENT,'VISIT',visit),
          patch.object(sync.monitor.plain,'stage',staged)):
        return previous.worker(port,jobs)


def seal():
    with patch.multiple(previous,OUT=OUT,LUA=LUA):
        return previous.seal()


def verify_route(record,role):
    check(role in ('pair','second') and len(record['route_audit'])==2,'missing command')
    skin = [i for i,e in enumerate(route.parent.catalog()[1],1) if 'Patient_Skin' in e]
    model = route.parent.topology()
    counts = []
    for j,proof in enumerate(record['route_audit']):
        check(proof['stamp']==record['stamp'] and proof['serial']==j+(1 if role=='pair' else 3)
              and proof['filtered'] is True and proof['forward'] is (j==0) and proof['accepted'] is True
              and 'fault' not in proof and len(proof['rows'])==9,'unverified command')
        for item in proof['rows']:
            expected = sorted(skin+route.parent.selection(item['matrices'],model))
            check(item['accepted'] is True and sorted(item['selection'])==expected,'wrong collision set')
            counts.append(len(expected))
    return counts


def timing(record,role):
    return dict(previous.timing(record,role),retained=verify_route(record,role))


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        predict(exp,args.predict)
    elif args.score:
        with patch.multiple(grade,timing=timing,statistics=statistics):
            grade.score(exp,args.score)
            print('seal',sha(REPORT/'summary.json'),flush=True)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            with patch.object(RESIDENT,'ID',ID):
                RESIDENT.installation(args,batch)
        else:
            dest = DATA/(ID+'_install')
            proof = read(dest/'check.json')
            check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
                  and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
                  'installation mismatch')
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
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
