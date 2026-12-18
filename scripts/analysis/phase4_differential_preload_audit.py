"""Verify guarded new preloads first. Score prescribed relaxation separately, with measured jaws."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

import phase4_grasp_load_rate as screen
from phase4_grasp_load_rate import ROOT,HOME,engine,read,sha,emit,check,capture,angles
import run_phase4_differential_preload as exp
from run_phase4_differential_preload import ID,OUT,POSITION,LOAD,ARMS,SLOTS,CLOSURE

lab = engine.lab


def plan(raw):
    before = HOME/screen.ID
    check(sha(before/'summary.json')==exp.PIN and read(before/'start.json')==screen.plan()
          and sha(before/'scores.json')==read(before/'summary.json')['scores']
          and read(before/'summary.json')['robust']==['right','both'],'changed study')
    files = [Path(__file__),Path(exp.__file__),Path(screen.__file__),before/'scores.json',
             before/'summary.json',HOME/capture.ID/'lock.json']
    return dict(id=ID,raw=raw,slots=SLOTS,source=exp.PIN,
        sources={**screen.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='First audit all measured uncropped step histories, entry translations, jaw geometry, '
               'original contacts, transport, release and actual 0.20/0.25 mm loading. Distinguish '
               'a captured 128-step preload from prescribed relaxation. Reconstruct from the first '
               'two measured open states with the actual joint matrices and local meshes. Compare '
               'every contact and node through setup and preload. Separately score the same offline '
               'two prescribed breaks and 30 paired inward increments from those actual preloads '
               'plus stationary hold. Do not infer live recovery, new cuts or Q credit.')


def profile():
    q = capture.profile()
    q[16:,1] = CLOSURE[1]
    q[30:,0] = CLOSURE[0]
    return q


def requested(tick):
    check(type(tick) is int and 1<=tick<=128,'not a preload tick')
    base = .05*min(4,(tick+1)//2)
    return np.array([base,.25 if tick>=8 else base])


def validate(events,poses):
    check(len(events)==32 and poses.shape==(32,2,3,4) and np.isfinite(poses).all()
          and np.allclose([e['angles'] for e in events],profile(),atol=1.e-8,rtol=0.)
          and np.allclose(np.diff([v['t'] for v in events]),.05,atol=1.e-8,rtol=0.)
          and not any(c for e in events[:10] for c in e['contacts'])
          and np.array_equal(poses[::2],poses[1::2]) and np.all(poses[9:,1]==poses[9,1])
          and np.all(poses[9:20,0]==poses[9,0]) and np.all(poses[23:,0]==poses[23,0]),
          'changed entry sequence')
    for e in events:
        check(e['tags']==[f'a{i}_q{round(q*1.e6)}' for i,q in enumerate(e['angles'])]
              and len(e['contacts'])==2,'wrong aperture tags')


class History(engine.OpenReplay):
    def __init__(self,slot,r):
        folder = OUT/slot
        self.record,self.events = r,read(folder/'opening.json')
        previous = capture.OUT/slot/'opening.npz'
        check(sha(previous)==read(HOME/capture.ID/'lock.json')[slot+'/opening.npz'],
              'changed original mesh')
        estimate,_ = angles.calibrate(capture.OUT/slot)
        with np.load(previous,allow_pickle=False) as native, np.load(folder/'opening.npz',allow_pickle=False) as z:
            self.u,self.v,self.poses = z['u'],z['v'],z['tcp']
            self.open = z['nodes'].reshape(32,14,24,3)
            validate(self.events,self.poses)
            check(np.array_equal(self.u,native['u']) and np.array_equal(self.v,native['v']),
                  'changed material axes')
            labels = [[f'{tag}_{i}' for tag in e['tags'] for i in (0,1)] for e in self.events[2:]]
            shapes = {k:[z[k].ravel().tolist(),z[k+'_faces'].ravel().tolist()] for k in
                      sorted(set(tag for keys in labels for tag in keys))}
            self.mesh_error_mm = max(float(1000*np.linalg.norm(z[k]-np.asarray(x).reshape(-1,3),axis=1).max())
                                     for x,k in zip(estimate,labels[-1],strict=True))
            check(self.mesh_error_mm<1.e-6,'different actual closure geometry')
            delta = self.poses[:,:,:,3]-native['tcp'][:,:,:,3]
            delta[:,1] += .00030*self.v
            self.approach_error_mm = float(np.linalg.norm(delta,axis=2).max()*1000)
            check(self.approach_error_mm<=.020,'different approach')
        with np.load(folder/'setup.npz',allow_pickle=False) as z:
            check(np.array_equal(z['nodes'],self.open[18:]) and np.array_equal(z['tcp'],self.poses[18:]),
                  'changed reseat')
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            self.loaded,self.tcp,self.rest = z['nodes'],z['tcp'],z['rest']
            check(len(self.tcp)==len(self.loaded)==len(r['monitor'])==len(r['tracking'])==128
                  and np.array_equal(z['u'],self.u) and np.array_equal(z['v'],self.v)
                  and np.all(self.tcp[7:]==self.tcp[7]) and
                  exp.baseline.joint.digest(self.loaded,self.tcp,self.u,self.v,128)==r['preload_sha256'],
                  'unmatched guarded load')
        for i,phase in [(17,'entry'),(31,'closed'),(None,'loaded')]:
            for j,a in enumerate(ARMS):
                xyz,pose,contacts = capture.baseline.audit.sample(folder,r,phase,a)
                if i is None:
                    check(np.array_equal(xyz,self.loaded[-1].reshape(-1,3))
                          and np.array_equal(pose,self.tcp[-1,j]),'unmatched end pose')
                else:
                    check(np.array_equal(xyz,self.open[i].reshape(-1,3)) and np.array_equal(pose,self.poses[i,j])
                          and self.events[i]['contacts'][j]==contacts
                          and self.events[i]['t']==r['checkpoints'][phase]['t'],'unmatched closure')
        state = dict(start=self.poses[1].reshape(2,12).tolist(),shapes=shapes,tags=labels,
                     angles=[e['angles'] for e in self.events[2:]],layer=engine.LAYER,mu=.65,
                     x=self.open[1].reshape(-1,3).tolist(),previous=self.open[0].reshape(-1,3).tolist(),
                     sheet=r['plain']['sheet'])
        self.code = lab.native()+'\nlocal S='+lab.simtools.lua(state)+'\n'

    def path(self,position,release):
        check(list(position)==list(POSITION),'different actual position')
        # The instrument has already moved to the new position in the measured history.
        return super().path(engine.BASE,release)


def measured(w):
    r = w.record
    cfg = r['effective_grip']
    check(cfg['friction']==.65 and cfg['layer_m']==engine.LAYER and
          cfg['arms']==dict(psm1=dict(depth_mm=4.,shift_mm=1.5,close_rad=.00725,angle_deg=20),
                            psm3=dict(depth_mm=2.6,shift_mm=2.9125,close_rad=.00525,angle_deg=55))
          and r['arm_preload_mm']==dict(zip(ARMS,LOAD,strict=True))
          and r['setup']['actions']==[dict(kind='reseat',arm='psm1',start=0,end=14,previous=3.45,
               previous_shift=1.3375,target=4.,target_shift=1.5)] and len(r['setup']['probes'])==1,
          'unverified grasp configuration')
    origin = w.poses[-1,:,:,3]
    ref = {a:engine.monitor.reference(r['checkpoints']['closed']['contacts'][a]) for a in ARMS}
    kept = {a:set(ref[a]) for a in ARMS}
    checks = []
    errors = []
    actual = None
    for i,xyz in enumerate(w.loaded):
        rec,frame = r['monitor'][i],r['tracking'][i]
        actual = 1000*(w.tcp[i,:,:,3]-origin)
        wanted = requested(i+1)[:,None]*np.array([-1.,1.])[:,None]*w.u
        errors.append(float(np.linalg.norm(actual-wanted,axis=1).max()))
        health,bad = engine.arm_log(xyz,w.tcp[i],rec['contacts'],ref,kept,w.u,w.v,w.open[-1],i+1)
        tension = engine.strain(xyz,w.rest,i+1)
        check(not bad and rec['step_before']==i and rec['closures']==frame['closures']==0
              and frame['phase']=='preload' and .04<=tension<=.25 and abs(tension-frame['strain'])<1.e-8
              and abs(frame['time_s']-w.events[-1]['t']-.05*(i+1))<1.e-7 and rec['time_s']==frame['time_s']
              and all(health[a]['state']==rec['health'][a]['state']=='stable' and
                      health[a]['retained']==rec['health'][a]['retained'] and
                      abs(health[a]['drift_mm']-rec['health'][a]['drift_mm'])<1.e-8 for a in ARMS),
              'unverified hold')
        checks.append(health)
    moved = [checks[-1][a]['moved_mm'] for a in ARMS]
    check(max(errors)<=.020 and all(abs(moved[j]-r['transport_mm'][a])<1.e-8 and moved[j]>=.8*LOAD[j]
          and sorted(kept[a])==r['preload_ids'][a] for j,a in enumerate(ARMS)),'unverified transport')
    return dict(load_mm=(actual@w.u*np.array([-1.,1.])).tolist(),transfer_mm=moved,
                max_error_mm=max(errors),mesh_error_mm=w.mesh_error_mm,approach_error_mm=w.approach_error_mm,
                retained=[len(kept[a]) for a in ARMS],minimum_deep=[min(len(h[a]['deep']) for h in checks)
                for a in ARMS],max_drift_mm=[max(h[a]['drift_mm'] for h in checks) for a in ARMS],
                min_depth_mm=[min(h[a]['deepest_mm'] for h in checks) for a in ARMS])


def evaluate(slot):
    folder = OUT/slot
    r,d = read(folder/'result.json'),read(folder/'run.json')
    batch = read(OUT/'registration.json')
    check(d['slot']==slot and r['batch_sha256']==d['registration_sha256']==sha(OUT/'registration.json')
          and r['run_sha256']==sha(folder/'run.json') and r['final_sha256']==sha(folder/'final.json')
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and len(r['rcm'])==4
          and not any(x['failures'] or x['collision_blocks'] or x['max_drift_m']>.0005 for x in r['rcm'])
          and not r['moves'] and not r['truth'].get('mechanical_cut_planning') and not r['tissue']['torn']
          and r['physics_sha256']==r['controller_sha256']==batch['controllers']['monitored']
          and r['outcome']==read(OUT/'outcomes.json')[slot]
          and read(folder/'uncut.json')==read(folder/'final.json'),'invalid experiment')
    live = dict(released=False,error=r.get('error'),outcome=r['outcome'],phase=r['phase'],
                rcm_mm=1000.*max(x['max_drift_m'] for x in r['rcm']))
    if not r['passed']:
        check(r['outcome']!='completed' and not d.get('released'),'inconsistent refusal')
        return live,None
    check(r['phase']=='complete' and not r.get('error') and r['outcome']=='completed' and r['expected_preload'] is None
          and not r['plain']['axis_spheres'] and r['plain']['removed']==['psm2_TipMarker']
          and r['plain']['skins']==[1196,144] and r['plain']['sheet'].get('guide_band_m')==batch['probes'][slot]['band']
          and d['closed'] and d['ready'] and not d['authorized'] and not d['closures'] and d['released']
          and d['state']=='RELEASED' and r['support_sha256']==sha(folder/'support.npz')
          and r['setup_sha256']==sha(folder/'setup.npz'),'inconsistent live result')
    for i in range(5):
        item = r['checkpoints']['release_'+str(i)]
        check(not item['closures'] and not any(item['counts'][a] for a in ARMS),'residual contact')
    world = History(slot,r)
    live.update(released=True,preload=r['preload_sha256'],support=measured(world))
    return live,engine.simulate(world,POSITION,'pulse',compare=True)


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing physical attempts')
    checked,simulated = {},[]
    for slot,pair in rows.items():
        live,projected = pair['live'],pair['projected']
        check(live['rcm_mm']<=.5 and live['released']==(live['outcome']=='completed')
              and live['released']==(projected is not None),'inconsistent collection')
        if not live['released']:
            continue
        m = live['support']
        check(not live['error'] and live['phase']=='complete' and len(live['preload'])==64
              and m['minimum_deep'][0]>=3 and m['minimum_deep'][1]>=2 and min(m['retained'])>=3
              and min(m['min_depth_mm'])>=2.5 and max(m['max_drift_mm'])<.15
              and m['max_error_mm']<=.020 and m['approach_error_mm']<=.020 and m['mesh_error_mm']<1.e-6
              and np.allclose(m['load_mm'],LOAD,atol=.020,rtol=0.)
              and all(v>=.8*q for v,q in zip(m['transfer_mm'],LOAD,strict=True)),'invalid preload')
        v = projected['verification']
        check(v['steps']==158 and v['contacts']==316 and v['max_node_mm']<1.e-6
              and v['max_slip_error_mm']<1.e-6 and v['max_strain_error']<1.e-8
              and projected['mode']=='pulse' and projected['position_mm']==list(POSITION)
              and np.allclose(projected['transfer_mm'],m['transfer_mm'],atol=1.e-6,rtol=0.),
              'history not reproduced')
        angles.review_motion(projected)
        checked[slot] = live['preload']
        simulated.append(projected)
    complete = len(checked)==4
    return dict(slots=len(rows),verified_preloads=len(checked),released=len(checked),passed=complete,
                preload=checked if complete else {},predicted_relaxations=sum(r['completed'] for r in simulated),
                predicted_max_slip_mm=max((max(r['max_drift_mm']) for r in simulated),default=None),
                live_relaxations=0,new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==exp.seal() and
          read(OUT/'registration.json')==exp.registration() and
          read(OUT/'registration.json')['shutter']==sha(OUT/'combined.lua'),'invalid raw inputs')
    info = plan(pin)
    emit(OUT/'review.json',info)
    with ProcessPoolExecutor(4) as pool:
        data = dict(zip(SLOTS,pool.map(evaluate,SLOTS),strict=True))
    emit(OUT/'predictions.json',data)
    rows = {s:dict(live=r,projected=engine.grade(log) if log else None) for s,(r,log) in data.items()}
    emit(OUT/'scores.json',rows)
    report = summarize(rows)
    check(plan(pin)==info and exp.seal()==read(OUT/'lock.json'),'changed raw inputs')
    emit(OUT/'summary.json',dict(report,review=sha(OUT/'review.json'),scores=sha(OUT/'scores.json'),
                                 predictions=sha(OUT/'predictions.json'),raw=pin))
    print(report,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--score','expected collection seal')
    score(sys.argv[2])
