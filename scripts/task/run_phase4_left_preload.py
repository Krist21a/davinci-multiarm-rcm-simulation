"""Rehearse only the newly screened PSM1 reseat, original preload and clean release in simulation."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_relax_probe_v2 as prior
from run_phase4_relax_probe_v2 import DATA,HOME,ROOT,pilot,check,sha,read,emit,SLOTS,live
import phase4_left_grasp as grasp
import phase4_left_reserve as screen
import run_phase3_bilateral_vision as joint

ID = 'phase4_left_preload_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '6d6c27e1de4b207cf7329cc921216dc78c626f06080659c91d0c82235a5b6d6e'


def registration():
    spec = read(SPEC)
    folder = HOME/screen.ID
    plan = read(folder/'start.json')
    summary = read(folder/'summary.json')
    check(sha(SPEC)==PIN and spec['id']==ID and spec['source']==prior.ID and spec['cases']==list(SLOTS)
          and sha(folder/'summary.json')==spec['screen'] and sha(screen.SPEC)==screen.PIN
          and read(screen.SPEC)==plan['plan'] and all(sha(ROOT/k)==v for k,v in plan['sources'].items())
          and summary==dict(screen.summarize(plan['plan'],read(folder/'candidates.json')),
                            candidates=sha(folder/'candidates.json'),registration=sha(folder/'start.json'))
          and summary['selected']['position_mm']==spec['proposed_mm']==list(grasp.POSITION),
          'different screened candidate')
    batch = prior.registration()
    check(batch==read(HOME/prior.ID/'registration.json'),'changed parent')
    batch['stage'],batch['preload_protocol'] = ID,spec
    batch['joint']['preload_sha256'] = dict.fromkeys(SLOTS)
    sources = batch['acquisition_sources']
    for path in (Path(__file__),SPEC,Path(grasp.__file__),Path(grasp.policy.__file__),Path(joint.__file__),
                 screen.SPEC,Path(screen.__file__),folder/'start.json',folder/'summary.json',folder/'candidates.json'):
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
    return batch


class Trial(live.Trial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        nodes,tcp = zip(*self.raw)
        r.update(preload_sha256=joint.digest(nodes,tcp,w.u,w.v,128),plain=w.audit_plain())
        data.update(closures=p.closures,authorized=False,ready=p.ready(),closed=p.closed(),released=False,
                    mode='mechanical_preload',state='HELD')
        check(len(nodes)==128 and p.safe() and p.ready() and p.closed() and p.closures==0
              and not w.markers and r['plain']['skins']==[1196,144] and r['plain']['axis_spheres']==0
              and r['plain']['removed']==['psm2_TipMarker'] and len(self.log['actions'])==1
              and self.grip['arms']['psm1']['depth_mm']==grasp.POSITION[0]
              and self.grip['arms']['psm1']['shift_mm']==grasp.POSITION[1],'invalid preload')
        w.on_step = None
        self.phase('release')
        self.aperture(self.grip['open_rad'])
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            check(np.array_equal(self.sample('release_'+str(k),False,0),self.initial)
                  and p.ready() and p.closed() and p.safe() and not p.closures,'unclean release')
        data.update(released=True,state='RELEASED')
        self.phase('complete')


def worker(port,jobs):
    with patch.object(live,'Trial',Trial),patch.object(grasp.policy,'correction',grasp.correction):
        return live.worker(OUT,OUT/'combined.lua',port,jobs)


def seal():
    files = [OUT/n for n in ('combined.lua','registration.json','outcomes.json')]
    for key in SLOTS:
        folder = OUT/key
        files.extend(folder/n for n in ('run.json','result.json','final.json'))
        files.extend(sorted(folder.glob('*.npz')))
        if (folder/'uncut.json').exists():
            files.append(folder/'uncut.json')
    return {p.relative_to(OUT).as_posix():sha(p) for p in files}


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
