"""Fresh preload verification with the original phase-specific hold and release checks."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_left_preload as previous
import phase4_left_preload_audit as audit
from run_phase4_left_preload import DATA,HOME,ROOT,pilot,check,sha,read,emit,SLOTS,live,grasp,joint

ID = 'phase4_left_preload_v2'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f68c648a722da063df65f3d2e30810f5b3610d4a56369ce7df788e162924380f'


def registration():
    spec = read(SPEC)
    old = HOME/previous.ID
    report = read(old/'summary.json')
    rows = read(old/'scores.json')
    batch = previous.registration()
    check(sha(SPEC)==PIN and spec['id']==ID and spec['source']==previous.ID
          and spec['cases']==list(SLOTS) and spec['proposed_mm']==list(grasp.POSITION)
          and spec['previous']==sha(old/'summary.json') and report['loaded']==4 and report['released']==0
          and report==dict(audit.summarize(rows),scores=sha(old/'scores.json'),raw=sha(old/'lock.json'),
                           audit=sha(Path(audit.__file__))) and batch==read(old/'registration.json')
          and all(v['clear_samples']==1 and v['error']=='lost grasp' and v['phase']=='release'
                  for v in rows.values()),'changed physical rehearsal')
    batch['stage'],batch['preload_protocol'] = ID,spec
    batch['joint']['preload_sha256'] = {k:r['preload'] for k,r in rows.items()}
    for p in (Path(__file__),SPEC,Path(audit.__file__),old/'summary.json',old/'scores.json',old/'lock.json'):
        batch['acquisition_sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    return batch


class Trial(live.Trial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        nodes,tcp = zip(*self.raw)
        r.update(preload_sha256=joint.digest(nodes,tcp,w.u,w.v,128),plain=w.audit_plain())
        data.update(closures=p.closures,authorized=False,ready=p.ready(),closed=p.closed(),released=False,
                    mode='mechanical_preload',state='HELD')
        check(len(nodes)==128 and r['preload_sha256']==r['expected_preload'] and p.safe() and p.ready()
              and p.closed() and p.closures==0 and not w.markers and r['plain']['skins']==[1196,144]
              and r['plain']['axis_spheres']==0 and r['plain']['removed']==['psm2_TipMarker']
              and len(self.log['actions'])==1 and self.grip['arms']['psm1']['depth_mm']==grasp.POSITION[0]
              and self.grip['arms']['psm1']['shift_mm']==grasp.POSITION[1],'invalid preload')
        w.on_step = None
        self.phase('release')
        check(p.safe() and p.ready(),'unsafe release')
        self.aperture(self.grip['open_rad'])
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            # sample(...,False,0) checks zero grip, zero cuts, RCM and collision on release.
            check(np.array_equal(self.sample('release_'+str(k),False,0),self.initial)
                  and p.ready() and p.closed() and not p.closures,'unclean release')
        data.update(released=True,state='RELEASED')
        self.phase('complete')


def worker(port,jobs):
    with patch.multiple(previous,Trial=Trial,OUT=OUT):
        return previous.worker(port,jobs)


def seal():
    with patch.object(previous,'OUT',OUT):
        return previous.seal()


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'wrong batch')
    batch = registration()
    if args.check:
        print('verified',ID,list(batch['cases']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
