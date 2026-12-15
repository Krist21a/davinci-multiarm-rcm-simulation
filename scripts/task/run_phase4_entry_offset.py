"""Uncut, closed-jaw entry photographs under fixed lateral, height and angle changes."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_return_view as original
from run_phase4_return_view import DATA, PORTS, ROOT, SLOTS, check, parent, pilot, read, sha, write

ID = 'phase4_entry_offset_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
QUAL = 'phase4_projected_qualification_v1'
PLAN = ROOT/'validation/task'/QUAL/'schedule.json'
UNCUT = parent.pairs.screen
CUT = parent.pairs.cut
POSES = dict(reference=[0,0,0,0],left=[-.25,0,0,0],right=[.25,0,0,0],
             low=[0,-.20,0,0],high=[0,.20,0,0],yaw=[0,0,1,0],pitch=[0,0,0,-1])
KEYS = [f'{i:03d}_work' for i in range(len(POSES))]


def registration():
    protocol = read(SPEC)
    start,batch = original.registration()
    previous = ROOT/'validation/task'/original.ID
    check(protocol['id']==ID and list(protocol['poses'].items())==list(POSES.items())
          and protocol['reference']==sha(original.VIEWS/'registration.json')
          and protocol['qualification_plan']==sha(PLAN) and protocol['seed_base']==4149300
          and protocol['prior_score']==sha(previous/'reach/summary.json')
          and protocol['prior_optical']==sha(previous/'optical/lock.json')
          and read(previous/'reach/summary.json')['passed'],'unbound entry screen')
    paths = [SPEC,Path(__file__),Path(original.__file__),Path(UNCUT.__file__),
             Path(parent.pairs.__file__),Path(CUT.__file__),Path(parent.sensor.__file__),
             Path(parent.joint.__file__),Path(original.lane.__file__),Path(pilot.__file__),
             previous/'reach/summary.json',previous/'optical/lock.json']
    sources = {**batch['mechanical_sources'],**batch['acquisition_sources'],**start['sources'],
               **{p.relative_to(ROOT).as_posix():sha(p) for p in paths}}
    return dict(protocol=protocol,sources=sources,slots=SLOTS,keys=KEYS,ports=list(PORTS)),batch


def capacity():
    # No observations, labels or predictions from the qualification enter the dry fixture.
    check(sha(PLAN)==read(SPEC)['qualification_plan'],'qualification plan changed')
    rows = read(PLAN)['groups']['qualification']
    complete = sorted((DATA/QUAL/'qualification').glob('family_*/acquired.json'))
    check([p.parent.name for p in complete]==[f'family_{i:03d}' for i in range(len(complete))]
          and len(rows)==300 and sum(len(v['jobs']) for v in rows)==1600,'unbound reserve')
    remaining = sum(len(v['jobs']) for v in rows[len(complete):])
    return shutil.disk_usage(DATA).free/1024**2-12*1024-remaining*17


def rotate(axis,angle):
    x,y,z = axis
    k = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    a = np.radians(angle)
    return np.eye(3)+np.sin(a)*k+(1.-np.cos(a))*(k@k)


def perturb(u,v,setting):
    du,dn,yaw,pitch = setting
    n = np.cross(u,v)
    return .001*(du*u+dn*n),rotate(n,yaw)@rotate(u,pitch)


class EntryTrial(original.prior.Trial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        nodes,tcp = zip(*self.raw)
        pin = parent.joint.digest(nodes,tcp,w.u,w.v,128)
        r.update(preload_sha256=pin,plain=w.audit_plain())
        check(len(self.raw)==128 and (not r['expected_preload'] or pin==r['expected_preload'])
              and p.ready() and p.safe() and r['plain']['skins']==[1196,144],'invalid setup')
        seed = read(SPEC)['seed_base']+SLOTS.index(w.args.challenge)
        rng = np.random.default_rng(seed)
        spec = read(parent.pairs.SPEC)
        data.update(mode='closed_entry_diagnostic',authorized=False,closures=0,seed=seed)
        with w.truth.purpose('mechanical_cut_planning'):
            sheet = w.nodes()
        center = sheet[0,11:13].mean(0)-.005*w.v
        _,z,x = CUT.aim(sheet,3,w.args.model,w.u,w.v,.10)
        w.on_step = self.watch
        try:
            for name,setting in POSES.items():
                self.phase('entry_'+name)
                shift,rotation = perturb(w.u,w.v,setting)
                q = self.solve(center+shift,rotation@z,rotation@x)
                CUT.Trial.move(self,q)
                self.sample('entry_'+name,True,0)
                parent.sensor.capture(self,data,'work',rng,spec)
            self.phase('ready')
            CUT.Trial.move(self,p.ready_q)
            self.final = self.sample('ready',True,0)
            check(p.ready() and p.safe() and p.closed() and not p.closures
                  and np.array_equal(self.initial,self.final),'changed sheet or ready pose')
            data.update(ready=True,closed=True,moves=r['moves'])
        finally:
            w.on_step = None
        self.phase('release')
        self.aperture(self.grip['open_rad'])
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            edges = self.sample('release_'+str(k),False,0)
            check(p.ready() and np.array_equal(edges,self.initial),'damage on release')
        self.phase('complete')


def verify_slot(folder,name):
    r,log = read(folder/'result.json'),read(folder/'run.json')
    check(r['passed'] and r['outcome']=='completed' and log['slot']==name and not log['authorized']
          and log['closures']==0 and log['closed'] and log['ready'] and r['dedicated']['exited']
          and r['dedicated']['ports_free'] and r['run_sha256']==sha(folder/'run.json')
          and r['support_sha256']==sha(folder/'support.npz')
          and r['final_sha256']==sha(folder/'final.json') and read(folder/'uncut.json')==read(folder/'final.json')
          and list(log['captures'])==list(log['scoring_sidecars'])==KEYS,'incomplete closed run')
    time = -1.
    for key,pose in zip(KEYS,POSES,strict=True):
        image = log['captures'][key]
        sample = r['checkpoints']['entry_'+pose]
        check(image['role']=='work' and image['closed'] and time<image['stamp']==sample['t']
              and not sample['closures'] and all(v['deepest_contact_mm']>=2.5 for v in sample['audit'].values())
              and sha(folder/(key+'.npz'))==image['sha256']
              and sha(folder/'scoring'/(key+'.npz'))==log['scoring_sidecars'][key]['sha256'],
              'unbound WORK exposure')
        time = image['stamp']
    return dict(result=sha(folder/'result.json'),run=r['run_sha256'],preload=r['preload_sha256'],
                uncut=sha(folder/'uncut.json'),support=r['support_sha256'],final=r['final_sha256'])


def run(args):
    check(args.host=='127.0.0.1' and args.port==PORTS[0] and args.workers==1
          and args.launch_simulator.is_file() and args.out.resolve()==OUT and OUT.resolve()==OUT
          and args.stage_dir.resolve()==STAGE and STAGE.resolve()==STAGE and not OUT.exists()
          and not STAGE.exists() and not any(original.lane.listening(p) for p in PORTS),'wrong lane or destination')
    start,batch = registration()
    check(capacity()>900.,'insufficient space beyond qualification reserve')
    OUT.mkdir(exist_ok=False)
    STAGE.mkdir(exist_ok=False)
    with (OUT/'registration.json').open('xb') as stream:
        stream.write((original.VIEWS/'registration.json').read_bytes())
    write(OUT/'start.json',start)
    results = {}
    for name in SLOTS:
        check(capacity()>280. and all(sha(ROOT/k)==h for k,h in start['sources'].items())
              and sha(OUT/'registration.json')==start['protocol']['reference'],'capacity or source drift')
        job = pilot.prepare(args,name,batch)
        with patch.object(original.lane,'dedicated',original.isolated), \
                patch.object(parent.pairs.plain,'PlainWorld',UNCUT.UncutWorld), \
                patch.object(original.prior,'Trial',EntryTrial):
            outcome = original.prior.worker(args.port,[job])
        check(outcome=={name:'completed'},'entry fixture interrupted')
        results[name] = verify_slot(OUT/name,name)
        print('verified',name,'extra MiB',int(capacity()),flush=True)
    write(OUT/'finish.json',dict(start=sha(OUT/'start.json'),slots=results))
    print('finish',sha(OUT/'finish.json'),flush=True)


if __name__=='__main__':
    run(pilot.parser().parse_args())
