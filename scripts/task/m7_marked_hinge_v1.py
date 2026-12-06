"""Once-only marked hinge factorial. No markerless data or changes to the frozen policy."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from types import FunctionType, SimpleNamespace

import numpy as np

import marked_hinge_sim_lane as lane
import run_m6_hinge_dev as m6
import score_m6_hinge_dev as judge


ROOT=m6.ROOT
SELF=Path(__file__).resolve()
NAME='m7_marked_hinge_v1'
OUT=ROOT/'validation/task'/NAME
PLAN=ROOT/'config/task'/f'{NAME}.json'
V3=ROOT/'validation/task/m6_hinge_support_v3'
PINS={'registration.json':'45de2265931ffe45bde4c9ebc0b85c0163fcba17ce67d1b1918d7c1cceb52326',
      'matrix.json':'0ec256efbbaced89f9ad4ab61b3c7492fbe44c52179f82c2c638b2311e45632d',
      'nominal/decision.json':'1376acaaa28bab9e53d7ef81cd52667a1fe3801f3dc978bc91e9513318b8e79f'}
SIM=Path('C:/Program Files/CoppeliaRobotics/CoppeliaSimEdu/coppeliaSim.exe')
POLICIES=('fixed','view','pull','both')
SEEDS=(73100541,73100542,73100543)
CASES=('relax_large','view_bias','occlusion_persistent','occlusion_moving')
PORTS=(*range(24780,24784),*range(24800,24804))
load,write,sha,check=m6.load,m6.write,m6.sha256,m6.check


def variant(fn,**kw):
    return FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__)


def chain():
    for path,pin in PINS.items():m6.verify(V3/path,pin)
    r=load(V3/'registration.json')
    for path,pin in r['sources'].items():m6.verify(ROOT/path,pin)
    assert r['plan']==m6.protocol('v3')
    return r


def manifest():
    # Nominal is deterministic and is not replicated as three independent seeds.
    out=[dict(case='nominal',seed=None,factor=1.,arms=list(POLICIES))]
    for seed in SEEDS:
        gen=np.random.Generator(np.random.PCG64(seed))
        for case in gen.permutation(CASES).tolist():
            out.append(dict(case=case,seed=seed,factor=float(gen.uniform(.85,1.)),
                arms=gen.permutation(POLICIES).tolist()))
    return out


def seal():
    chain();assert not OUT.exists() and not PLAN.exists() and SIM.is_file()
    s=dict(id=NAME,parent=m6.V3.name,parents=PINS,implementations={str(x.relative_to(ROOT).as_posix()):sha(x)
        for x in (SELF,Path(lane.__file__),Path(judge.__file__))},simulator_sha256=sha(SIM),blocks=manifest(),
        population='Marked transverse hinge only. Fixed original nominal loading, optics, M6-v3 support and unmodified M6b-v2 formula. V5.1/v5.2 are probes, not policies. No Q3, holdout or anatomical benchmark. This small paired comparison does not sign M6/M7 acceptance or estimate population-level reliability.',
        allocation='Thirteen blocks (one deterministic nominal, 3 seeded randomized challenge magnitudes per each of 4 named disturbances) x four policies. One fresh scene per slot. All four see the same realized injection, initial scene and shared pre-injection prefix; assignment order determines lane, not controller inputs. Uniform 0.85..1 multiplier of original perturbation, no extrapolation to larger challenges. For occlusion vary sphere angular size via diameter, preserving original center; moving displacement triangle peak 1.2mm, 0.4mm/25 simulated steps with first displacement 0; independent of image request count. No closed-loop seed, phase, case label, simulator geometry or truth used as an optical feature.',
        ablation='All four share initial preload, work/review optics, marker/print estimators, collision/strain/tear and uncertainty vetoes, closure/travel budgets and withdrawal interlock. Disable only optional corrections: fixed work camera ignores tracking preference on a valid, in-margin unobstructed image; it refuses required edge/foreground correction. Common safety checks and fresh marker/work evidence remain mandatory. No active pull means stop on out-of-band optical deficit; no weaker strain gate. All use same primary narrow review, never an alternate. Exercise reported separately, not required to count a verified endpoint in a fixed arm.',
        preflight='First re-execute frozen M6 optical+structural scorer on historical v3 nominal archive (write result in memory, exact decision identity). Fresh nominal four-policy block must then independently pass at 9 with zero feedback motions, matching raw exposures, moves and independent sidecars across policies and archive; only then dispatch challenge blocks. Compare work/review prefix and measured loaded state up to the two-bite trigger within every block. No retries, no replacing missing slots.',
        endpoints='Primary binary outcome: frozen mechanics, truth isolation, optical-structural agreement, late bound, exact full/partial/prefix=9, fresh primary target and unchanged closed return; additionally every issued target independently verifies full/partial/prefix all 9 with no terminal intact face. Record raw exercise separately and give numerator/denominator per policy and case. Both-vs-fixed, view-vs-fixed, pull-vs-fixed, and incremental comparisons: on complete matched blocks report wins/ties/losses, by case first; nominal only a system check. Do not count frames or repeated nominal as independent mechanical families. No p-value/superiority or generic M7 acceptance.',
        stop='Stop subsequent blocks on a source, matching, acquisition, scoring, cleanup, integrity or mechanical failure, false certificate, open-jaw failed stop, or nominal preflight failure. A clean closed optical refusal is a retained failure, not grounds to retune. Preserve all dispatched and unstarted slots (never treat unstarted as a measured failure). Start with at least 15GiB free; stop dispatch below 8GiB.')
    OUT.mkdir();write(PLAN,s);write(OUT/'registration.json',dict(protocol=sha(PLAN)))


def spec():
    r=load(OUT/'registration.json');s=load(m6.verify(PLAN,r['protocol']))
    assert s['parents']==PINS and s['blocks']==manifest() and sha(SIM)==s['simulator_sha256']
    for path,pin in s['implementations'].items():m6.verify(ROOT/path,pin)
    return s


def nominal_archive():
    data=[]
    def capture(path,result):
        assert path==V3/'nominal/decision.json' and not data
        data.append(result)
    ok=variant(judge.score,write=capture)(V3,'nominal')
    assert ok and len(data)==1 and json.loads(json.dumps(data[0]))==load(V3/'nominal/decision.json')
    d=data[0];assert d['target'] and d['reviews'][d['target']]==('TARGET',9)
    assert list(d['reviews'].values())==[('UNCUT',0),('BELOW',3),('BELOW',5),('BELOW',7),('TARGET',9)]
    assert not d['camera_updates'] and not d['traction_updates'] and d['closures']==4
    return dict(pass_nominal=ok,target=d['target'],decision_sha256=PINS['nominal/decision.json'])


class ClockWorld(m6.term.Acquisition):
    motion=None

    def steps(self,n):
        if self.motion is None:return super().steps(n)
        for _ in range(n):
            super().steps(1)
            self.motion()


class Challenge:
    def __init__(self,case,factor):
        self.case,self.factor=case,factor

    def before_work(self,port):
        pass

    def inject(self,p):
        w=p.w;e=p.report['event']
        # The marker-derived ray is a harness placement aid only. Capture it before
        # creating the object. The policy gets no challenge parameters or poses.
        e.update(case=self.case,closures=p.closures,closed=p.stationary(),factor=self.factor)
        m6.check(e['closed'] and p.closures==2,'challenge outside checkpoint')
        if self.case=='nominal':return
        if self.case=='view_bias':
            target=np.array(w.target_of(w.view))+self.factor*np.array([-2.5,-1.,0.])
            p.ecm(target);e['actual_ecm']=w.target_of(w.view)
        elif self.case=='relax_large':
            e['arms']={}
            for arm in (w.primary,w.assist):
                p.guard(recovering=True)
                delta=-.0015*self.factor;ok=w.retract(arm,delta)
                e['arms'][arm]=dict(accepted=ok,step_m=delta)
                check(ok,'physical relaxation refused')
        elif self.case in ('occlusion_persistent','occlusion_moving'):
            f=p.capture(False);mk=p.report['captures'][p.optics.phase]['v3_marker']
            check(mk['valid'],'unclear injection ray');s=w.sim
            ray=np.r_[(np.array(f.depth.shape[::-1])/2-mk['distal_uv']-.5)/f.focal,1.]
            o=f.t+f.R@(.035*ray);axis=f.R[:,0].copy()
            h=s.createPrimitiveShape(s.primitiveshape_spheroid,[.004*self.factor]*3,0)
            s.setObjectInt32Param(h,s.shapeintparam_static,1);s.setObjectInt32Param(h,s.shapeintparam_respondable,0)
            s.setObjectPosition(h,-1,o.tolist())
            e.update(positions=[o.tolist()],axis=axis.tolist(),diameter_m=.004*self.factor,
                     injected_at_s=float(s.getSimulationTime()),dt=float(s.getSimulationTimeStep()))
            if self.case=='occlusion_moving':
                step=0
                def advance():
                    nonlocal step
                    step+=1
                    offset=.0004*(3-abs((step/25+3)%12-6))
                    xyz=o+offset*axis;s.setObjectPosition(h,-1,xyz.tolist())
                    actual=s.getObjectPosition(h,-1);check(np.allclose(actual,xyz,rtol=0,atol=1e-7),'moving obstacle readback')
                    e['positions'].append(list(actual))
                w.motion=advance
        else:raise ValueError(self.case)


def policy(arm,block):
    # Substitute only the optional work-view actuator dispatch. Using ecm() as
    # the switch would incorrectly suppress the physical view-bias injection.
    def steer(*args):
        if arm in ('both','view'):return m6.view_v2.steer(*args)
        def fixed_preference(*v):
            pref=m6.feedback.view_error(*v)
            return None if pref is not None and pref[0]=='tracking' else pref
        read=variant(m6.view_v2.steer,v1=SimpleNamespace(pixel_jacobian=m6.feedback.pixel_jacobian,view_error=fixed_preference))
        request,offsets=read(*args)
        if request is not None:raise ValueError('fixed camera: required '+request[0])
        return request,offsets
    # Reusing the actual method keeps super() and its __class__ closure intact.
    fn=m6.Port.capture
    capture_fn=FunctionType(fn.__code__,dict(fn.__globals__,view_v2=SimpleNamespace(steer=steer)),
                            fn.__name__,fn.__defaults__,fn.__closure__)
    class Policy(m6.Port):
        capture=capture_fn
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.stress=Challenge(block['case'],block['factor'])
        def recover(self,state):
            if arm not in ('both','pull'):raise ValueError('fixed traction: optical recovery required')
            return super().recover(state)
    return Policy


def location(i,arm):
    assert arm in POLICIES and 0<=i<len(manifest())
    return OUT/f'b{i:02d}_{arm}'


def locked_prefix(r,end):
    hashes=[]
    for k,m in r['captures'].items():
        if m['tick']>end:continue
        s=r['scoring_sidecars'].get(k) or r['review_sidecars'][k]
        hashes.append([k,m['sha256'],s['sha256'],m['moves'],m['closed'],m['closures']])
    return hashes


def score_slot(at,reg,r,b):
    # The historical exercise metric assumes a 1.5mm injection. It is a
    # descriptive mechanism measure, not the success definition of an ablation.
    case=b['case'];box=[]
    def capture(path,d):
        assert path==at/'decision.json' and not box;box.append(d)
    def exercise(run,work,cfg):
        if case!='relax_large':return judge.exercise(run,work,cfg)
        e=run['event'];arms=e.get('arms',{})
        if set(arms)!={'psm1','psm3'} or any(not v['accepted'] or v['step_m']!=-.0015*b['factor'] for v in arms.values()):return False
        # Preserve the original check for proportional control after validating
        # the actual registered injection, not the historical exact magnitude.
        normalized=dict(e,arms={k:dict(v,step_m=-.0015) for k,v in arms.items()})
        return judge.exercise(dict(run,event=normalized),work,cfg)
    # Keep the original scorer's immutable case/run bindings. Logical case path
    # at/CASE sits inside the per-slot root whose registration contains its plan.
    variant(judge.score,write=capture,exercise=exercise)(at.parent,case)
    d,=box
    assert d.get('gates') is not None and all(k in d['gates'] for k in ('mechanics','truth_isolation','exact_9'))
    dm=m6.base.DamageBaseline(load(m6.verify(at/'uncut.json',r['uncut_sha256'])))
    false=[]
    for k,rec in r['receipts'].items():
        if rec['verdict']!='TARGET':continue
        a=r['review_sidecars'][k]
        with np.load(m6.verify(at/a['file'],a['sha256']),allow_pickle=False) as z:damage=dm.score(z['edges'])
        if any(damage[x]!=9 for x in ('prefix_rows','farthest_row_end','farthest_partial_row_end')) or any(damage['faces'][8]):
            false.append(k)
    gates=d['gates'];success=all(val for k,val in gates.items() if k!='feedback_exercised') and not false
    if case=='nominal':success=success and gates['feedback_exercised']
    prefix=locked_prefix(r,10);moves=r['moves'][:9]
    if len(prefix)==10:
        assert len(moves)==9 and r['captures']['010_work']['closures']==1
    return dict(common_success=bool(success),false_targets=false,closed=bool(r.get('closed')),controller=d,prefix=prefix,
        prefix_moves=moves,challenge=r['event'],simulation_cleanup=reg,run_sha256=sha(at/'run.json'))


def slot(i,arm,port):
    s=spec();reg=chain();b=s['blocks'][i];case=b['case'];root=location(i,arm)
    assert port==24780+b['arms'].index(arm)
    assert sha(OUT/'registration.json')==load(OUT/'started.json')['registration']
    root.mkdir();write(root/'registration.json',dict(plan=reg['plan'],protocol=sha(PLAN),block=i,arm=arm))
    at=root/case;at.mkdir();(at/'scoring').mkdir()
    r=dict(case=case,controller=reg['plan']['id'],registration_sha256=sha(root/'registration.json'),
           event={},trace=[],camera=[],load=[],traction=[],captures={},moves=[],receipts={},review_sidecars={},scoring_sidecars={},error=None)
    err=None;cleanup=None;result=None
    try:
        with tempfile.TemporaryDirectory(prefix='marked_m7_') as scratch:
            a=SimpleNamespace(host='127.0.0.1',port=port,stage_dir=Path(scratch),timeout=120.,case='nominal',out=at,
                              variant='transverse_hinge_v1')
            check(str(a.stage_dir).isascii(),'non-ASCII staging path')
            cfg,task,saved,_=m6.base.prepare(a);r['run_id']=a.run_id
            with lane.dedicated(SIM,port,at/'simulator.log') as cleanup:
                client,sim=m6.base.connect(a)
                try:
                    w=ClockWorld(client,sim,a,task,mode='full');w.truth.strict=True
                    variant(m6.episode,Port=policy(arm,b))(w,a,cfg,saved,r,reg['plan'])
                finally:
                    try:check(m6.base.stop_simulation(client,sim) is not False,'stop refused')
                    finally:client.socket.close(linger=0);client.context.term()
        r['port_free']=cleanup['ports_free'] and cleanup['exited']
    except Exception:
        err=traceback.format_exc();r['error']=err;r['port_free']=not any(lane.listening(p) for p in (port,port+20))
    write(at/'run.json',r)
    if not err:
        try:result=score_slot(at,cleanup,r,b)
        except Exception:err=traceback.format_exc()
    write(root/'receipt.json',dict(protocol=sha(PLAN),block=i,arm=arm,error=err,result=result,cleanup=cleanup))
    print(i,arm,err or [r['state'],r.get('reason'),result['common_success']],flush=True)
    return err is None


def postblock(i,b,receipts):
    answers=[r['result'] for r in receipts]
    assert len(answers)==4 and all(answers),'slot failed'
    for a in answers:
        assert a['simulation_cleanup']['exited'] and a['simulation_cleanup']['ports_free']
        assert a['controller']['mechanically_safe'] and a['controller']['gates']['truth_isolation'] and not a['false_targets'] and a['closed'], 'mechanical, isolation, certificate or jaw stop'
    ref=answers[0];assert all(a['prefix']==ref['prefix'] and a['prefix_moves']==ref['prefix_moves'] for a in answers)
    assert len(ref['prefix'])==10 and len(ref['prefix_moves'])==9,'incomplete prechallenge prefix'
    for a in answers:
        assert a['challenge']['case']==b['case'] and a['challenge']['closed'] and a['challenge']['closures']==2
        # Work clocks may diverge after intervention. Compare the realized origin,
        # orientation, injection time and the entire shared time-indexed trajectory.
        e=a['challenge'];other=ref['challenge']
        assert {k:v for k,v in e.items() if k!='positions'}=={k:v for k,v in other.items() if k!='positions'}
        if 'positions' in e:
            n=min(len(e['positions']),len(other['positions']))
            assert n>=1 and np.allclose(e['positions'][:n],other['positions'][:n],rtol=0,atol=1e-7)
    if b['case']=='nominal':
        archive=load(V3/'nominal/run.json')
        for r,a in zip(receipts,answers,strict=True):
            root=location(i,r['arm'])/'nominal';run=load(root/'run.json')
            assert a['common_success'] and locked_prefix(run,400)==locked_prefix(archive,400) and run['moves']==archive['moves']
    return True


def run():
    s=spec();chain()
    assert shutil.disk_usage(OUT).free>15*1024**3 and all(not lane.listening(p) for p in PORTS)
    write(OUT/'started.json',dict(registration=sha(OUT/'registration.json'),protocol=sha(PLAN)))
    pre=None;error=None;entries=[];matched=[]
    try:
        pre=nominal_archive()
        for i,b in enumerate(s['blocks']):
            assert shutil.disk_usage(OUT).free>8*1024**3 and all(not lane.listening(p) for p in PORTS)
            def one(pair):
                n,arm=pair
                return subprocess.call([sys.executable,'-B',str(SELF),'slot',str(i),arm,str(24780+n)])
            with ThreadPoolExecutor(4) as pool:codes=list(pool.map(one,enumerate(b['arms'])))
            recs=[]
            for code,arm in zip(codes,b['arms'],strict=True):
                p=location(i,arm)/'receipt.json';rec=load(p) if p.is_file() else None;recs.append(rec)
                entries.append(dict(block=i,case=b['case'],arm=arm,code=code,sha256=sha(p) if rec else None,
                    success=rec['result']['common_success'] if rec and rec['result'] else None))
            assert all(c==0 for c in codes) and all(r and not r['error'] for r in recs),'worker fault'
            postblock(i,b,recs);matched.append(i)
            print('paired block',i,b['case'],[e['success'] for e in entries[-4:]],flush=True)
    except Exception:error=traceback.format_exc()
    free={str(p):not lane.listening(p) for p in PORTS}
    complete=not error and len(matched)==len(s['blocks']) and all(free.values())
    by_case={};contrasts={}
    for case in ('nominal',*CASES):
        by_case[case]={};contrasts[case]={}
        for arm in POLICIES:
            cells=[e for e in entries if e['case']==case and e['arm']==arm]
            by_case[case][arm]=dict(planned=sum(b['case']==case for b in s['blocks']),attempted=len(cells),
                scored=sum(e['success'] is not None for e in cells),verified_done=sum(e['success'] is True for e in cells))
        for x,y in [('both','fixed'),('view','fixed'),('pull','fixed'),('both','view'),('both','pull')]:
            c=Counter()
            for i in matched:
                rs={e['arm']:int(e['success']) for e in entries if e['block']==i and e['case']==case}
                if rs:c[{0:'tie',1:'win',-1:'loss'}[rs[x]-rs[y]]]+=1
            contrasts[case][x+'_vs_'+y]={k:c[k] for k in ('win','tie','loss')}
    started={(r['block'],r['arm']) for r in entries}
    result=dict(status='MARKED_PAIRED_COMPARISON_COMPLETE' if complete else 'MARKED_PAIRED_HARD_STOP',protocol=sha(PLAN),
        historical_nominal=pre,entries=entries,matched_blocks=matched,error=error,free_ports=free,by_case=by_case,contrasts=contrasts,
        unstarted=[dict(block=i,case=b['case'],arm=a) for i,b in enumerate(s['blocks']) for a in b['arms'] if (i,a) not in started],
        signed_acceptance=False,markerless_access=False)
    write(OUT/'decision.json',result)
    write(OUT/'delivery_manifest.json',dict(status=result['status'],files={x.relative_to(ROOT).as_posix():sha(x) for x in
        (PLAN,OUT/'registration.json',OUT/'started.json',OUT/'decision.json',SELF,Path(lane.__file__))},
        receipts={f"b{e['block']:02d}_{e['arm']}":e['sha256'] for e in entries},parent=PINS))
    print(result['status'],len(entries),error,flush=True)


if __name__=='__main__':
    assert __debug__ and sys.flags.dont_write_bytecode
    if sys.argv[1]=='register':seal()
    elif sys.argv[1]=='slot':sys.exit(0 if slot(int(sys.argv[2]),sys.argv[3],int(sys.argv[4])) else 1)
    elif sys.argv[1]=='run':run()
    else:raise ValueError('unregistered action')
