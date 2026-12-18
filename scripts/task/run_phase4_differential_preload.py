"""Uncut four-slot grasp verification. No permission to introduce a cutting trajectory."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_open_contact as original
from run_phase4_open_contact import HOME,ROOT,DATA,check,read,sha,emit,baseline,grip,pilot,SLOTS,ARMS

ID = 'phase4_differential_preload_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
PIN = 'bafa5fe59e6441b3ab5e8dacaa95cb3967805c5cebcbe3974be0fb1060aa7408'
SOURCE = HOME/'phase4_grasp_load_rate_v1'
CLOSURE = (.00725,.00525)
LOAD = (.20,.25)
POSITION = (2.6,2.9125)


def registration():
    batch = original.registration()
    root = HOME/original.ID
    report = read(SOURCE/'summary.json')
    prior = read(SOURCE/'start.json')
    check(sha(SOURCE/'summary.json')==PIN and report['scores']==sha(SOURCE/'scores.json')
          and report['robust']==['right','both'] and prior['position']==list(POSITION)
          and prior['settings']['right']==list(LOAD) and prior['slots']==list(SLOTS)
          and all(report['groups']['right_'+mode]['completed']==4 for mode in ('pulse','even'))
          and batch==read(root/'registration.json') and sha(root/'summary.json')=='5305d85701faf21863ba459d2f8588f5ae520f7e46112ce704ae5ccbd370b766',
          'unverified dynamic screening')
    batch['stage'] = ID
    batch['joint']['preload_sha256'] = dict.fromkeys(SLOTS)
    batch['history'] = dict(parent=PIN,position_mm=list(POSITION),angle_rad=list(CLOSURE),load_mm=list(LOAD),
        design='First actual uncut instrument test of the right-only extra load in all four slots. '
               'One fresh run each, no repair or substitute. Use 2.6 / 2.9125 mm on PSM3. '
               'Keep the first PSM1 closure. Tighten the final half-opening by 0.0025 rad for '
               'PSM3 at entry and PSM1 at its existing reseat. Require all 128 original protected '
               'load steps. Change only the last right preload increment on step eight to 0.25 mm. '
               'Require matching measured poses, same sides and motion checks, physical contact, '
               'transfer at least 80 percent on each side and clean release. Independent audit '
               'must pass before preload digests can become references. No cutter or optical action.')
    files = [Path(__file__),Path(original.__file__),root/'registration.json',root/'summary.json',
             SOURCE/'scores.json',SOURCE/'start.json',SOURCE/'summary.json']
    batch['acquisition_sources'].update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    return batch


def final_angles(cfg):
    expected = ((3.45,1.3375,.00975),(2.6,3.2125,.00775))
    check(all((cfg[a]['depth_mm'],cfg[a]['shift_mm'],cfg[a]['close_rad'])==reference
              for a,reference in zip(ARMS,expected,strict=True)),'changed original geometry')
    return tuple(round(cfg[a]['close_rad']-.0025,8) for a in ARMS)


class Setting:
    """Only the measured approach and preload actions. Reused without import of replay geometry."""
    def __init__(self,w,plan,report):
        super().__init__(w,plan,report)
        cfg = self.grip['arms']
        check(final_angles(cfg)==CLOSURE and self.adapt['tighten_rad']==.0025
              and min(CLOSURE)>=self.adapt['minimum_angle_rad'] and self.pull==.20
              and report['pull_m']==.0002,'unregistered preload')
        cfg['psm3'].update(shift_mm=POSITION[1],close_rad=CLOSURE[1])
        report['arm_preload_mm'] = dict(zip(ARMS,LOAD,strict=True))

    def reseat(self,plan):
        left = self.grip['arms']['psm1']
        check(left['close_rad']==.00975 and (plan['depth_mm'],plan['shift_mm'])==(4.,1.5),
              'unexpected reseat')
        left['close_rad'] = CLOSURE[0]
        return super().reseat(plan)

    def verify_load(self,amounts):
        for arm,load in zip(ARMS,amounts,strict=True):
            pose = grip.matrix(self.w,arm+'_tcp')
            check(np.linalg.norm(pose[:,3]-self.target(arm,load))<=1.e-5 and
                  pose[:,1]@self.normal>.9999 and pose[:,2]@self.axis[arm]>.9999,
                  'incorrect support pose')

    def edges_pose(self,fraction,pull=0.):
        if fraction!=1. or pull!=.0002:
            return super().edges_pose(fraction,pull)
        w = self.w
        check(len(self.raw)==6 and self.r['phase']=='preload' and w.on_step==self.track
              and self.port.ready() and self.port.closed() and not self.port.closures and w.truth.strict
              and not w.markers and len(self.log['actions'])==1,'unbound final preload pair')
        self.positions(.15)
        for a in ARMS:
            grip.pose(w,a,self.target(a,.20),self.axis[a],self.normal)
        self.verify_load((.20,.20))
        w.steps(1)
        self.positions(.20)
        check(len(self.raw)==7 and self.port.ready() and self.port.closed(),'unverified seventh step')
        grip.pose(w,'psm3',self.target('psm3',.25),self.axis['psm3'],self.normal)
        self.verify_load(LOAD)
        w.steps(1)
        self.verify_load(LOAD)
        check(len(self.raw)==8 and self.port.ready() and self.port.closed(),'unverified eighth step')

    def load(self):
        super().load()
        self.verify_load(LOAD)
        check(len(self.raw)==128 and self.spec['transport_min_fraction']==.8
              and all(self.r['transport_mm'][a]>=.8*load for a,load in zip(ARMS,LOAD,strict=True))
              and len(self.log['probes'])==1 and not self.log['probes'][0]['deficient'],
              'bilateral transfer or load failure')


class Trial(Setting,original.Trial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        nodes,tcp = zip(*self.raw)
        r.update(preload_sha256=baseline.joint.digest(nodes,tcp,w.u,w.v,128),plain=w.audit_plain())
        data.update(closures=p.closures,authorized=False,ready=p.ready(),closed=p.closed(),released=False,
                    mode='mechanical_preload',state='HELD')
        check(r['expected_preload'] is None and len(nodes)==128 and p.safe() and p.ready() and p.closed()
              and not p.closures and not w.markers and r['plain']['skins']==[1196,144]
              and r['plain']['axis_spheres']==0 and r['plain']['removed']==['psm2_TipMarker']
              and len(self.log['actions'])==1 and self.grip['arms']['psm1']['depth_mm']==4.
              and self.grip['arms']['psm1']['shift_mm']==1.5,'invalid new preload')
        w.on_step = None
        self.phase('release')
        check(p.safe() and p.ready(),'unsafe release')
        self.aperture(self.grip['open_rad'])
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            check(np.array_equal(self.sample('release_'+str(k),False,0),self.initial)
                  and p.ready() and p.closed() and not p.closures,'unclean release')
        data.update(released=True,state='RELEASED')
        self.phase('complete')


def worker(port,jobs):
    with patch.multiple(original,Trial=Trial,OUT=OUT):
        return original.worker(port,jobs)


def seal():
    with patch.object(original,'OUT',OUT):
        return original.seal()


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
