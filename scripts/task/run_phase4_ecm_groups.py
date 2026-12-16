"""Paired accounting of the complete ECM collision set in closed, unprinted P1 simulation."""
from hashlib import sha256
import math
from pathlib import Path
import re
import shutil
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_hold_stations as prior
from run_phase4_hold_stations import HOME,DATA,ROOT,pilot,read,sha,emit,check,SLOTS,ROLES,pairs
import phase4_station_physical as physical

ID = 'phase4_ecm_groups_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = Path(__file__).with_name('phase4_ecm_groups.lua')
CONFIG = ROOT/'config/endoscope/collision_pairs.json'
BASE = HOME/prior.ID
PARENT = '7e705bca56b08a2d181780ff2b2e7231208699f15731db4578dddb908090b502'
LOCK = '2d727a83e8050733fb49f3db9716ddd0498f3c011019d2dca9695b621a05e246'
PROOF = '1274393f3badf9d35d506c19110e1f8734352c36ec2a2d76cf12081fff71f614'
TARGET = [0,4.5,.088]
HOME_VIEW = [3,0,.08]
PLAIN = pairs.plain.stage


def partition(labels):
    ecm = lambda k:k.startswith('ecm_')
    edges = [tuple(p) for p in labels if any(map(ecm,p))]
    check(len(edges)==len(set(tuple(sorted(p)) for p in edges))==654
          and all(a!=b and all(re.fullmatch(r'[A-Za-z0-9_.-]+',v) for v in (a,b)) for a,b in edges),
          'invalid or duplicate pair')
    cross = {(a,b) if ecm(a) else (b,a) for a,b in edges if ecm(a)!=ecm(b)}
    rectangle = {(a,b) for a,b in cross if b not in ('Patient_Skin','cart_visual')}
    left,right = [sorted({e[i] for e in rectangle}) for i in (0,1)]
    check(len(left)==10 and len(right)==60 and rectangle=={(a,b) for a in left for b in right}
          and len(cross)==619 and ('ecm_insertion_visual','Patient_Skin') in edges,'incomplete pair cover')
    return edges,left,right


def script():
    edges,_,_ = partition(read(CONFIG)['labels'])
    expected = '{'+','.join('["'+a+'/'+b+'"]=true' for a,b in edges)+'}'
    code = LUA.read_text(encoding='ascii')
    check(code.count('@EXPECTED@')==1,'unbound mask')
    return code.replace('@EXPECTED@',expected)


def staged(source,kind):
    code = PLAIN(source,kind)
    check(code.count('local function collisionFree(arm)')==1 and 'phase4GroupBegin' not in code,'different controller')
    return code+'\n'+script()


def registration():
    basis = read(BASE/'registration.json')
    previous = read(BASE/'observer/summary.json')
    check(sha(BASE/'registration.json')==PARENT and sha(BASE/'lock.json')==LOCK
          and sha(BASE/'observer/summary.json')==PROOF and previous['physical']
          and basis['sweep']['poses'][:2]==[HOME_VIEW,TARGET] and list(basis['cases'])==SLOTS
          and read(BASE/'lock.json')['registration.json']==PARENT,'changed reference run')
    for slot in SLOTS:
        check(prior.commands(slot)==basis['closed_commands'][slot],'changed closed replay')
        for name in ('run.json','result.json','support.npz','final.json'):
            key = slot+'/'+name
            check(sha(prior.prior.OUT/key)==read(HOME/prior.prior.ID/'lock.json')[key],
                  'unbound mechanical reference')
    edges,left,right = partition(read(CONFIG)['labels'])
    files = [Path(__file__),LUA,CONFIG,Path(physical.__file__),Path(prior.__file__),
             ROOT/'src/endoscope/rcm_controller.lua',BASE/'registration.json',BASE/'lock.json',
             BASE/'observer/summary.json',HOME/prior.prior.ID/'lock.json']
    basis['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in basis['acquisition_sources'].items()),'changed input')
    basis.update(stage=ID,comparison=dict(pairs=len(edges),left=left,right=right,ordinary=54,
          extension=sha256(script().encode()).hexdigest(),authority=False,qualification=False,
          design='Four mechanical replays of the original closed, unprinted hold sequence. No images '
                 'or random draws. The seed field is an unused historical identifier. At the eight '
                 'stops run just WORK to REVIEW and back. Keep all nine interpolations each way and '
                 'the original 654 checks. At the same poses also compare one exact 10 x 60 native '
                 'collection product with collidable flags overridden and 54 original direct pairs '
                 'including every port, cart and intra-ECM check. Veto on either failure. Alternate '
                 'evaluation order per interpolation. Include all 576 observations. Require identical '
                 'decisions, validated membership, unchanged camera, contacts, nodes, TCP trajectories, '
                 'denominator, intact structure and no alarm. Report paired simulator clocks including '
                 'zero-duration samples, separately from host wall time and without subtracting time '
                 'from any registered budget. Consider grouping only if faster in BOTH evaluation orders. '
                 'No qualification, no release, no optical evaluation or physical cut.'))
    return basis


def sweep(trial,tag,seed,cfg,row):
    w,p = trial.w,trial.port
    stamp,q,jaws = w.sim.getSimulationTime(),p.q().copy(),p.grip().copy()
    initial = w.camera()
    sensor = w.cam
    check(len(trial.raw)==cfg['steps'][ROLES.index(tag)] and cfg['poses'][:2]==[HOME_VIEW,TARGET],
          'unexpected hold')
    def guard(pose):
        check(w.sim.getSimulationTime()==stamp and np.array_equal(p.q(),q) and np.array_equal(p.grip(),jaws)
              and p.safe() and p.closed() and not p.closures and w.cam==sensor and w.far==.30
              and not w.markers and w.audit_plain()==trial.r['plain']
              and np.allclose(w.target_of(w.view),pose,atol=1.e-6,rtol=0.),'changed hold')
    guard(HOME_VIEW)
    row.update(stamp=stamp,steps=len(trial.raw),sensor=sensor,q=q.tolist(),jaws=jaws.tolist(),stations=[])
    for pose in (TARGET,HOME_VIEW):
        counts = w.call('phase4GroupBegin',w.index[w.view],stamp)
        check(counts==[10,60,54],'wrong collection')
        t0 = perf_counter_ns()
        try:
            ok = w.command(w.view,*pose,n=0)
            duration = perf_counter_ns()-t0
        finally:
            samples = w.call('phase4GroupEnd',stamp)
        R,t = w.camera()
        row['stations'].append(dict(pose=pose,cam_R=R.tolist(),cam_t=t.tolist(),command_ns=duration,
                                    samples=samples,counts=counts,accepted=ok))
        check(ok and len(samples)==9,'refusal or missing interpolation')
        guard(pose)
    back = w.camera()
    check(prior.same_pose(initial,back),'changed WORK pose')
    row.update(return_R=back[0].tolist(),return_t=back[1].tolist())


def worker(port,jobs):
    with patch.object(pairs.plain,'stage',staged),patch.object(prior,'sweep',sweep):
        return prior.worker(port,jobs)


def seal():
    with patch.object(prior,'OUT',OUT):
        return prior.seal()


def poses(stops,cfg,home,calibration):
    check(list(stops)==list(ROLES) and cfg['poses'][:2]==[HOME_VIEW,TARGET],'changed sequence')
    largest = returned = 0.
    for row in stops.values():
        back = np.asarray(row['return_R']),np.asarray(row['return_t'])
        returned = max(returned,physical.distance(home,back))
        for view,expected in zip(row['stations'],(TARGET,HOME_VIEW),strict=True):
            check(view['pose']==expected and view['accepted'] and view['counts']==[10,60,54],'invalid camera')
            pose = physical.validate_camera(view)
            ref = home if expected==HOME_VIEW else calibration.setdefault('review',pose)
            largest = max(largest,physical.distance(ref,pose))
    distinct = physical.distance(home,calibration['review'])>1.e-8
    return dict(max_matrix_delta=largest,max_return_delta=returned,distinct=distinct,
                stable=distinct and max(largest,returned)<=1.e-8)


def measurements(stops):
    samples = []
    for stop in stops.values():
        for view in stop['stations']:
            check(len(view['samples'])==9 and view['command_ns']>0,'incomplete command')
            prev = None
            for item in view['samples']:
                ordinal = len(samples)+1
                check(item['ordinal']==ordinal and item['native'] is True and item['candidate'] is True
                      and item['hit']==0,'disagreement or out of sequence')
                start,middle,end,split = item['clock']
                check(all(math.isfinite(v) for v in item['clock']) and start<=middle<=end
                      and (prev is None or prev<=start),'invalid clock')
                a,b = middle-start,end-middle
                native,grouped = (a,b) if ordinal%2 else (b,a)
                first = middle if ordinal%2 else start
                check(first<=split<=(end if ordinal%2 else middle),'unbound collection')
                samples.append(dict(native=native*1000.,grouped=grouped*1000.,product=(split-first)*1000.,
                                    residual=((end if ordinal%2 else middle)-split)*1000.,native_first=ordinal%2==1))
                prev = end
            elapsed = sum(s['native']+s['grouped'] for s in samples[-9:])
            check(elapsed<=view['command_ns']*1.e-6+2.,'simulator time exceeds host clock')
    check(len(samples)==144,'interpolation coverage')
    return samples


def summary(scores):
    check(list(scores)==SLOTS,'lost case')
    rows = [s for r in scores.values() for s in r['samples']]
    def average(group):
        return {k:sum(s[k] for s in group)/len(group) for k in ('native','grouped','product','residual')}
    groups = [[s for s in rows if s['native_first']==key] for key in (True,False)]
    check(len(groups[0])==len(groups[1])==288 and all(len(r['samples'])==144 for r in scores.values()),
          'unbalanced timings')
    means = [average(g) for g in groups]
    valid = all(r['physical']['passed'] for r in scores.values())
    faster = all(t['grouped']<t['native'] for t in means)
    return dict(states=len(rows),direct_pairs=654*len(rows),visits=32,trajectory_steps=828,
                physical=valid,mean_ms=average(rows),native_first_ms=means[0],grouped_first_ms=means[1],
                faster_in_both=faster,passed=valid and faster,qualification=False,authority=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==seal(),'unsealed run')
    batch = read(OUT/'registration.json')
    check(batch==registration(),'different collection')
    rows = {}
    with patch.multiple(physical,OUT=OUT,stable_poses=poses):
        calibration = {}
        for name in SLOTS:
            mechanical = physical.one(batch,name,calibration)
            log = read(OUT/name/'run.json')
            rows[name] = dict(physical=mechanical,samples=measurements(log['stops']))
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    group.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong folders')
    if args.score:
        score(args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
