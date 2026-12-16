"""One fresh P1 first stroke per mount, with independently verified same-stop state reads."""
from functools import partial
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_span_live as prior
from run_phase4_span_live import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
    bind,sensor,lens,first,sync,KINDS,at,camera,receipt,gate,entry,inspect,session,original,bite,
    arrival,optical,script,post_receipt,single_session,review,World,Reader,MODE,CLOCKS,grade)
import phase4_station_packet as packet

ID = 'phase4_station_packet_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '3f8fae7c1a280fe45bfb7ab9411fbc36bfe3a3a558d58fa5798c9dbf39082977'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/prior.ID
BEFORE = entry.previous
AFTER = prior.prior.prior.parent


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    control = read(BASE/'audit/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149994 and cfg['packet_parent']==prior.PIN
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base'))
          and batch==read(BASE/'registration.json') and cfg['packet_baseline']==sha(BASE/'audit/summary.json')
          and control['verified_bites']==4 and control['pipeline']['matched']==8 and not control['passed']
          and control['lock']==sha(BASE/'audit/lock.json') and control['scores']==sha(BASE/'audit/scores.json')
          and control['physical']==sha(BASE/'lock.json'),'changed baseline')
    files = [SPEC,Path(__file__),Path(prior.__file__),Path(packet.__file__),packet.SOURCE,
             Path(BEFORE.__file__),Path(AFTER.__file__),Path(grade.__file__)]
    for key in ('registration','lock','outcomes','audit/start','audit/lock','audit/scores','audit/summary'):
        file = BASE/(key+'.json')
        check(sha(file)==sha(DATA/file.relative_to(HOME)),'changed prior evidence')
        files.append(file)
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    sources = batch['acquisition_sources']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def visit(trial,records=None):
    """Keep the original exposure order, guards, commitments and motion paths for both visits."""
    started = perf_counter_ns()
    w,p,data = trial.w,trial.port,trial.data
    ref = records is not None
    owner = BEFORE if ref else AFTER
    work = bind.credential(records) if ref else review.witness(data)
    stamp = work['stamp']
    home = trial.batch['binding']['camera']
    pose = trial.batch['binding']['review']
    check(pose==list(bind.host.fsm.REVIEW),'different review station')
    pair = data['pair' if ref else 'second'] = dict(work=work,stamp=stamp,sensor=w.cam,pose=pose,
                                                   frames={},guards=[],accepted=False)
    if ref:
        pair.update(committed=False)

    def guard(expected,target):
        guards = pair['guards']
        with packet.readback(w,stamp,len(guards)<2) as proof:
            actual = w.camera()
            snapshot = owner.arms(w)
            unchanged = (not guards or guards[0]['arms']==snapshot) if ref else (
                snapshot==data['reverse'][-1]['after'])
            check(unchanged,'arm or jaw moved')
            at(actual,target)
            check(w.sim.getSimulationTime()==stamp and not w.markers and w.far==.30
                  and p.closures==int(not ref) and p.closed() and np.array_equal(p.q(),work['q'])
                  and np.array_equal(p.grip(),work['jaws']) and w.cam==work['sensor']
                  and w.receiver.sequence==(3 if ref else 12) and not w.receiver.failed
                  and len(trial.raw)==(144 if ref else 249) and w.audit_plain()==trial.r['plain']
                  and (bind.credential(records)==work if ref else w.on_step==trial.watch and w.truth.strict)
                  and np.allclose(w.target_of(w.view),expected,rtol=0.,atol=1.e-7),'unbound tool or station')
        # This is a separate, fresh physical veto. The station cannot answer any of its queries.
        sample = sync.sample(w,p.safe,True)
        check(sample['stamp']==stamp and all(g['packet']['nonce']!=proof['nonce'] for g in guards),
              'stale sample')
        guards.append(dict(pose=expected,actual=owner.station(actual),sample=sample,arms=snapshot,packet=proof))
        return actual

    def still():
        entry.live.check_camera(guard(pose,pair),pair)
        check(pair['guards'][-1]['sample']['digest']==pair['guards'][1]['sample']['digest'],
              'changed safety readings between lenses')

    def capture(kind):
        arrays,meta = entry.borrow.expose(w,'arrival' if ref else 'park',1,kind,stamp,data['seed'])
        pair['frames'][kind] = meta
        trial.optical.append((meta,arrays))
        return arrays,meta

    initial = guard(home,trial.batch['station'])
    if not ref:
        data['before_review'] = owner.station(initial)
        w.camera_only(pose,3,stamp)
    try:
        if ref:
            check(w.command(w.view,*pose,n=0),'review command refused')
        pair.update(owner.station(guard(pose,trial.batch['review'])))
        if ref:
            bind.read_pair(*trial.channels,pair,capture,still)
        else:
            review.read_pair(*trial.channels[:2],trial.open_interlock.veto,pair,capture,still,
                             lambda:review.witness(data))
    finally:
        if ref:
            check(w.command(w.view,*home,n=0),'controller home refused')
        else:
            w.camera_only(home,4,stamp)
        pair['returned'] = owner.station(guard(home,trial.batch['station']))
        pair['elapsed_ms'] = (perf_counter_ns()-started)*1.e-6
    if ref:
        check(pair['accepted'] and pair['committed'],'paired reference refused')
    else:
        check(pair['accepted'] and w.receiver.count==4,pair.get('refusal','second review refused'))


def receipts(guards,stamp):
    rows = [g['packet'] for g in guards]
    check(len(rows) in (5,6) and len({r['nonce'] for r in rows})==len(rows),'missing or duplicate guard')
    for i,r in enumerate(rows):
        check(r['stamp']==stamp and re.fullmatch('[0-9a-f]{32}',r['nonce'])
              and re.fullmatch('[0-9a-f]{64}',r['digest'])
              and all(type(r[k]) is int for k in ('packet_ns','total_ns','reference_ns'))
              and 0<r['packet_ns']<=r['total_ns']-r['reference_ns']
              and (r['reference_ns']>0 and r['reference']==r['digest'] if i<2
                   else r['reference_ns']==0 and r['reference'] is None),'invalid station comparison')
    return rows


def timing(record,role):
    result = prior.timing(record,role)
    rows = receipts(record['guards'],record['stamp'])
    checks = sum(r['total_ns']+g['sample']['ns'] for r,g in zip(rows,record['guards'],strict=True))
    check(result['wall']>=sum(record['acquisition_ms'])+checks*1.e-6,'partial station clock')
    return dict(result,station_reads=rows)


def statistics(scores,baseline):
    stats = BASE_STATS(scores,baseline)
    visits = [r[k]['timing']['station_reads'] for r in scores.values() for _,k in grade.ROLES if r[k]]
    rows = [r for v in visits for r in v]
    paired = [r for r in rows if r['reference'] is not None]
    check(len({r['nonce'] for r in rows})==len(rows) and len(paired)==2*len(visits),'reused transaction')
    return dict(stats,station=dict(guards=len(rows),compared=len(paired),
                verified=stats['matched']==8 and len(paired)==16,
                packed_ms=grade.describe([r['packet_ns']*1.e-6 for r in paired]),
                ordinary_ms=grade.describe([r['reference_ns']*1.e-6 for r in paired]),
                paired_saving_ms=grade.describe([(r['reference_ns']-r['packet_ns'])*1.e-6 for r in paired]),
                previous_wall_ms=read(BASE/'audit/summary.json')['pipeline']['wall']))


def worker(port,jobs):
    with (patch.object(first.shutter,'channel',partial(packet.channel,first.shutter.channel)),
          patch.object(BEFORE,'visit',visit),patch.object(AFTER,'visit',visit),
          patch.multiple(prior,OUT=OUT,LUA=LUA)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


def predict(exp,pin):
    return prior.predict(exp,pin)


BASE_STATS = grade.statistics


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        predict(exp,args.predict)
    elif args.score:
        with patch.multiple(grade,timing=timing,statistics=statistics):
            grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
