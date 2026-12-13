"""Physical fixture change before load. Closed-only unmarked entry preflight."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_snapshot as snap
import run_phase4_review_station as station
from run_phase4_plain_pairs import ROOT, base, check, cut, joint, pilot, plain

SPEC = ROOT/'config/task/phase4_tilt_screen_v1.json'
EVIDENCE = ROOT/'validation/task'


def registration(build):
    reg = snap.registration(build)
    cfg = base.load(SPEC)
    previous = EVIDENCE/'phase4_support_probe_v1/witness.json'
    proof = EVIDENCE/'phase4_snapshot_v1/live.json'
    check(base.sha256(previous) == cfg['probe_sha256'] and base.sha256(proof) == cfg['snapshot_sha256']
          and base.load(proof)['exact'] and cfg['angle_deg']==[-3,-6,-9,-12], 'invalid screen')
    probes = {}
    for i,(name,job) in enumerate(reg['probes'].items()):
        probes[name] = dict(angle_deg=cfg['angle_deg'][i],band=cfg['band'],seed=cfg['seed_base']+i)
    reg.update(stage=cfg['id'], tilt=cfg, probes=probes)
    reg['joint']['preload_sha256'] = dict.fromkeys(probes)
    files = [Path(__file__), SPEC, previous, proof, Path(station.__file__), Path(station.stereo.__file__)]
    for f in files:
        reg['acquisition_sources'][f.relative_to(ROOT).as_posix()] = base.sha256(f)
    return reg


def tilt(geometry, degree):
    g = deepcopy(geometry)
    o,u,v = (np.array(g[x]) for x in ('sheet_origin','u','v'))
    n = np.cross(u,v)
    c,s = np.cos(np.deg2rad(degree)),np.sin(np.deg2rad(degree))
    axes = np.stack([u,v,n])
    turned = np.stack([u,c*v+s*n,c*n-s*v])
    rotation = turned.T@axes
    center = o+.0115*u+.0065*v
    def move(p):
        return (center+rotation@(np.asarray(p)-center)).tolist()
    g.update(sheet_origin=move(o),u=turned[0].tolist(),v=turned[1].tolist(),
             grasp_points={k:move(p) for k,p in g['grasp_points'].items()})
    return g


class ClosedWorld(snap.SnapshotWorld):
    def call(self, name, *args):
        if name == 'setGrip' and args[0] == self.index[self.cutter]:
            raise ValueError('closed screen forbids cutter commands')
        return super().call(name,*args)


class Trial(joint.JointTrial):
    def __init__(self,w,plan,r):
        g = tilt(plan['fixture_geometry'],w.args.probe['angle_deg'])
        plan['fixture_geometry'] = g
        r['mount'] = dict(angle_deg=w.args.probe['angle_deg'],geometry=g)
        super().__init__(w,plan,r)

    def handoff(self,data):
        w, p, r = self.w, self.port, self.r
        nodes,tcp = zip(*self.raw)
        r.update(preload_sha256=joint.digest(nodes,tcp,w.u,w.v,128),plain=w.audit_plain())
        check(len(nodes)==128 and p.safe() and p.ready() and r['plain']['skins']==[1196,144],
              'failed support')
        with w.truth.purpose('mechanical_cut_planning'):
            xyz = w.nodes()
        end,z,x = cut.aim(xyz,9,w.args.model,w.u,w.v,.1)
        entry = self.solve(xyz[0,11:13].mean(0)-.005*w.v,z,x)
        data.update(terminal_q=self.solve(end,z,x).tolist(),entry_q=entry.tolist(),closures=0)
        w.on_step = self.watch
        try:
            self.phase('reference')
            cut.Trial.move(self,entry)
            p._fixed_view('review')
            pose = self.plan['views']['ecm_review']
            stamp = w.sim.getSimulationTime()
            data['frame'] = station.snap(self,pose,w.args.probe['seed'],w.args.out/'reference.npz')
            check(stamp==w.sim.getSimulationTime() and p.closed() and p.safe()
                  and np.allclose(entry,p.q(),rtol=0,atol=1e-6),'entry drift')
            self.sample('hold_entry',True,0)
            self.phase('return')
            p._fixed_view('work')
            cut.Trial.move(self,p.ready_q)
            check(p.ready() and p.safe() and p.closures==0,'failed closed return')
            self.final = self.sample('ready',True,0)
        finally:
            w.on_step = None
        self.phase('release')
        self.aperture(self.grip['open_rad'])
        for k, f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            check(np.array_equal(self.sample('release_'+str(k),False,0),self.initial)
                  and p.ready(),'failed clean release')
        self.phase('complete')


def worker(port,jobs):
    with patch.object(plain,'PlainWorld',ClosedWorld),patch.object(snap.pairs,'PairTrial',Trial):
        return snap.pairs.worker(port,jobs)


if __name__ == '__main__':
    p = pilot.parser()
    p.add_argument('--build', type=Path, required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build),worker)
