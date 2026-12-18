"""Record both open jaws through reclosure on the unchanged, uncut P1 load trial."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_left_preload_v2 as baseline
from run_phase4_left_preload_v2 import ROOT,DATA,HOME,read,sha,emit,check,SLOTS,pilot
from run_bilateral_cut_v1 import grip

ID = 'phase4_open_contact_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
PARENT = '223c4562aeb4ccadb893a70224b737cc4d89f8fa2a1fa42cc82f55fc516a72c7'
ARMS = ('psm1','psm3')


def registration():
    batch = baseline.registration()
    root = HOME/baseline.ID
    result = read(root/'summary.json')
    check(batch==read(root/'registration.json') and sha(root/'summary.json')==PARENT and result['passed']
          and result['preload']==batch['joint']['preload_sha256'] and result['raw']==sha(root/'lock.json')
          and result['scores']==sha(root/'scores.json') and result['audit']==sha(Path(baseline.audit.__file__)),
          'changed verified preload')
    batch.update(stage=ID,history=dict(parent=PARENT,
        design='Repeat the four uncut left preload V2 slots once. Record only. Start outside with open '
               'jaws. Preserve two stationary steps, eight approach, eight first closure, fourteen '
               'PSM1 reseat steps and all original interlocks. Capture both local jaw meshes at every '
               'new angle and pose, aperture, material and native contacts per tick. No scoring input '
               'to the task. Require each original 128-step preload digest, no damage, zero scissor '
               'closures, clean release and an independent replay assessment. No Q credit.'))
    for file in (Path(__file__),Path(grip.__file__),Path(baseline.__file__),root/'summary.json',
                 root/'lock.json',root/'scores.json',root/'registration.json'):
        batch['acquisition_sources'][file.relative_to(ROOT).as_posix()] = sha(file)
    return batch


def profile():
    initial = [.075]*5+[.035,.020,.016]
    return np.repeat(np.array([initial+[.00975]+[.075]*3+[.035,.020,.016,.00975],
                               initial+[.00775]*8]).T,2,axis=0)


def sample(w,shapes):
    """This read occurs after the ordinary callbacks and returns nothing to the motion planner."""
    start = w.sim.getSimulationTime()
    nodes = grip.sheet(w)
    poses,q,handles,contacts = [],[],[],[]
    for i,arm in enumerate(ARMS):
        poses.append(grip.matrix(w,arm+'_tcp'))
        angles = [w.sim.getJointPosition(w.by[n]) for n in w.arm_cfg[arm]['grip_joints']]
        check(len(angles)==2 and abs(angles[0]-angles[1])<1.e-9,'asymmetric gripper')
        q.append(angles[0])
        tag = f'a{i}_q{round(angles[0]*1.e6)}'
        for j,name in enumerate(grip.FACES):
            h = w.by[arm+'_'+name]
            face = tag+'_'+str(j)
            if face not in shapes:
                vertices,indices,*_ = w.sim.getShapeMesh(h)
                m = np.array(w.sim.getObjectMatrix(h,w.by[arm+'_tcp'])).reshape(3,4)
                shapes[face] = np.array(vertices).reshape(-1,3)@m[:,:3].T+m[:,3]
                shapes[face+'_faces'] = np.array(indices,dtype=int).reshape(-1,3)
        handles.append(tag)
        contacts.append(list(w.call('getBilateralContacts',w.index[arm])))
    check(start==w.sim.getSimulationTime() and w.truth.strict and not w.markers,
          'unbound observation')
    return nodes,poses,dict(t=start,angles=q,tags=handles,contacts=contacts)


class Trial(baseline.Trial):
    recording = False
    finished = False

    def edges_pose(self,fraction,pull=0.):
        super().edges_pose(fraction,pull)
        if fraction==0 and not self.finished:
            check(not self.recording and pull==0.,'repeated initial pose')
            self.recording = True

    def load(self):
        w = self.w
        self.tape,self.shapes = [],{}
        advance = w.steps

        def record(n):
            if not self.recording or n==0:
                return advance(n)
            for _ in range(n):
                advance(1)
                self.tape.append(sample(w,self.shapes))
        with patch.object(w,'steps',record):
            super().load()

    def probe(self,attempt):
        if attempt==0:
            self.recording,self.finished = False,True
            xyz,poses,events = zip(*self.tape)
            folder = self.w.args.out
            emit(folder/'opening.json',list(events))
            with (folder/'opening.npz').open('xb') as f:
                np.savez_compressed(f,nodes=xyz,tcp=poses,u=self.w.u,v=self.w.v,**self.shapes)
        return super().probe(attempt)


def worker(port,jobs):
    with patch.multiple(baseline,Trial=Trial,OUT=OUT):
        return baseline.worker(port,jobs)


def seal():
    with patch.object(baseline,'OUT',OUT):
        files = baseline.seal()
    for key in SLOTS:
        name = key+'/opening.json'
        if (OUT/name).is_file():
            files[name] = sha(OUT/name)
    return files


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    check(args.workers==1 and args.port==24780 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,
          'need fresh dedicated stage and output')
    batch = registration()
    if args.check:
        print('verified',ID,list(batch['cases']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
