"""Opt-in nominal guided benchmark; current RGB-D is the only endpoint permit."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import uuid

import numpy as np

import run_same_bite as parent
from capture_m5_guided_reverse_v1 import ReverseFSM, ReverseWorld, pose_match
from run_m5_guided_benchmark_v1 import ACTIVE, CERT, PRINT, SHEET, SPEC as BENCHMARK
from run_cut_task import REPO, S, SimWorld, add_arguments, connect, sha256, stop_simulation
from cut_fsm import CutTaskFSM
from m5_guided_bank_corridor_v3 import measure

SPEC = REPO/'config/task/m5_guided_closed_loop_nominal_v1.json'
READER = REPO/'validation/task/m5_guided_bank_corridor_v3/registration.json'
HOLDOUT = REPO/'validation/task/m5_guided_bank_post_reverse_holdout_v1/decision.json'


class OpticalRefused(Exception):
    pass


def permits(phase, verdict, prefix):
    if type(prefix) is not int:
        return False
    return ((phase=='continue' and verdict=='BELOW' and 1<=prefix<=8)
            or (phase=='withdraw' and verdict=='TARGET' and prefix in (9,10)))


class NominalWorld(ReverseWorld):
    withdrawal_tick = None
    withdrawal_attempts = 0

    def retract_scissors(self):
        if (self.withdrawal_tick!=self.tick or self.withdrawal_attempts or self.bites!=3
                or not self.jaws_closed()):
            return False
        self.withdrawal_tick = None
        self.withdrawal_attempts += 1
        ready_before = self.at_ready_pose()
        ok = SimWorld.retract_scissors(self)
        closed,ready = self.jaws_closed(),self.at_ready_pose()
        self.event_log.append(dict(event='nominal_guarded_withdrawal',tick=self.tick,attempt=self.withdrawal_attempts,
                                   ready_before=ready_before,ready_after=ready,closed_after=closed,accepted=bool(ok)))
        return bool(ok and closed and ready)


class NominalFSM(ReverseFSM):
    def _judge(self,event,phase):
        w = self.w
        if (event.get('event')!='guided_prefix_review' or event.get('tick')!=w.tick
                or not event.get('physically_closed') or not w.jaws_closed()):
            raise OpticalRefused('missing fresh physically closed RGB-D for '+phase)
        p = w.args.evidence_out/event['file']
        if p.name!=event['file'] or sha256(p)!=event['frame_sha256']:
            raise OpticalRefused('current RGB-D identity changed')
        with np.load(p,allow_pickle=False) as f:
            result = measure(f['rgb'],f['depth'],far=f['far'].item(),sigma=0.)
        verdict,prefix = result['verdict'],result['prefix_mm']
        allowed = permits(phase,verdict,prefix)
        w.event_log.append(dict(event='nominal_live_optical_review',tick=w.tick,phase=phase,
                                file=p.name,frame_sha256=event['frame_sha256'],verdict=verdict,
                                prefix_mm=prefix,decision_reason=result['reason'],optically_permitted=allowed))
        if not allowed:
            raise OpticalRefused('fresh optical '+phase+' refused: '+verdict)

    def _require_reference(self,event,name):
        # The inherited callback is a new-image permit here, not a historical reference.
        if name=='040_certificate.npz':
            self._judge(event,'continue')
        elif name!='039_certificate.npz':
            raise OpticalRefused('unexpected initial review stage')

    def _entry_clearance_capture(self,obs):
        try:
            return super()._entry_clearance_capture(obs)
        except OpticalRefused as err:
            return self.go(S.FAILED,str(err),obs)

    def _complete(self,obs):
        w = self.w
        if w.withdrawal_tick!=w.tick or not w.jaws_closed() or w.bites!=3:
            return self.go(S.FAILED,'no fresh v3 closed withdrawal permit',obs)
        return CutTaskFSM._complete(self,obs)

    def _reverse(self,obs):
        w = self.w
        if self._mechanical(obs) or not w.jaws_closed() or w.awaiting_new_slit or not 2<=len(w.recorded)<=5:
            return self.go(S.FAILED,'closed nominal reverse safety, fresh slit or path interlock',obs)
        camera = w.camera()
        ecm = np.asarray(w.target_of(w.view),dtype=float)
        if ecm.shape!=(3,) or not np.allclose(ecm,w.args.review_target,atol=1e-6,rtol=0):
            return self.go(S.FAILED,'nominal final review needs unchanged ECM',obs)
        q,tcp = w.waypoint()
        q_end,tcp_end = w.recorded[-1]
        if not np.allclose(q,q_end,atol=1e-6,rtol=0) or not pose_match(tcp,tcp_end):
            return self.go(S.FAILED,'nominal reverse start does not match forward waypoint',obs)
        w.event_log.append(dict(event='nominal_terminal_ecm_reuse',tick=w.tick,
                                attempts=self.attempts[S.CAMERA_ADJUST],target=ecm.tolist()))
        for i,(q_goal,tcp_goal) in enumerate(reversed(w.recorded[:-1]),1):
            tick = w.tick
            if not w.jaws_closed():
                return self.go(S.FAILED,'jaws open before nominal reverse',obs)
            commanded = w.tool_command(w.cutter,q_goal,15)
            q_now,tcp_now = w.waypoint()
            ok = bool(commanded and w.jaws_closed() and pose_match(tcp_now,tcp_goal)
                      and np.allclose(q_now,q_goal,atol=1e-6,rtol=0))
            w.event_log.append(dict(event='closed_reverse_segment',tick=tick,step=i,accepted=ok,
                                    commanded=bool(commanded),q=q_now.tolist(),
                                    residual_m=float(np.linalg.norm(tcp_now[:,3]-tcp_goal[:,3]))))
            if not ok:
                return self.go(S.FAILED,'guarded nominal reverse refused or missed',obs)
            obs = w.observe()
            current = np.asarray(w.target_of(w.view),dtype=float)
            if (w.tick<=tick or self._mechanical(obs) or not w.jaws_closed() or current.shape!=(3,)
                    or not np.array_equal(current,ecm)
                    or not all(np.array_equal(a,b) for a,b in zip(camera,w.camera(),strict=True))):
                return self.go(S.FAILED,'closed nominal reverse lost safety interlock',obs)
        w.read_review(obs)
        try:
            self._judge(w.event_log[-1],'withdraw')
        except OpticalRefused as err:
            return self.go(S.FAILED,str(err),obs)
        w.withdrawal_tick = w.tick
        return self._complete(obs)


def run(a):
    plan = json.loads(SPEC.read_bytes())
    readers = json.loads(READER.read_bytes())['sources']
    if (any(sha256(REPO/k)!=v for k,v in (readers|plan['pins']).items())
            or not json.loads(HOLDOUT.read_bytes())['passed'] or plan['target_m']!=[.009,.010]
            or plan['third_advance_cap_m']!=.002):
        raise ValueError('nominal registration or optical holdout not qualified')
    task = Path(__file__).resolve().parent
    files = (SPEC,Path(__file__).resolve(),BENCHMARK,ACTIVE,PRINT,CERT,HOLDOUT,READER,
             *(REPO/p for p in readers),
             *(task/n for n in ('capture_m5_guided_reverse_v1.py','capture_m5_guided_terminal_controls_v1.py',
                 'run_m5_guided_benchmark_v1.py','run_m5_retained_print_v7.py','run_m5_endpoint_review_v4.py',
                 'run_m5_sweep_reserve_v3.py','m5_guarded_post_bite_v2.py','live_active_look.py','seam_topology.py')),
             REPO/'scripts/learn/capture_m5_temporal_coded.py',REPO/'scripts/vision/m5_guided_prefix_v1.py')
    base = parent.register(a.out,plan['id'],files)
    dest = a.out/'nominal.json'
    if dest.exists():
        raise FileExistsError(dest)
    a.initial_view,a.initial_view_insertion_m = base['initial_view'][:2],base['initial_view'][2]
    a.scene,a.scenario,a.run_id = REPO/base['scene'],'nominal',uuid.uuid4().hex
    a.review_target = json.loads(BENCHMARK.read_bytes())['review']['target']
    a.targets = json.loads(ACTIVE.read_bytes())['recovery_targets']
    a.cap_m,a.reserve_m,a.capture = plan['third_advance_cap_m'],.00015,None
    a.clearance_reference = True  # Select the inherited closed clearance path, not external imagery.
    cfg = json.loads((REPO/base['base']).read_bytes())
    if cfg['cut']['length_m']!=.009 or cfg['cut']['max_overcut_m']!=.001:
        raise ValueError('registered cut envelope changed')
    cfg['sheet'] = SHEET.copy()
    cfg['cut']['control_source'] = 'vision'
    cfg['perception'].update(mode='shadow',markers=True,depth_noise_m=0.,seed=0,material_pattern=True,
                             local_material_chart=True,front_recovery=True,predictive_view=True,
                             exclude_tcp_marker=True,recovery_view_after_cut=True,ray_marker_fit=True)
    a.evidence_out.mkdir(exist_ok=False)
    r = dict(run_id=a.run_id,case='nominal',config=cfg,registration_sha256=sha256(a.out/'registration.json'),
             observations=[],error=None,cleanup_error=None)
    c=s=w=None
    try:
        c,s = connect(a)
        w = NominalWorld(c,s,a,cfg,mode='full')
        if not w.canonical_seam or not w.truth.strict or not w.vision:
            raise ValueError('wrong nominal guided world')
        fsm = NominalFSM(w,cfg)
        observe = w.observe
        def sample(**kwargs):
            obs = observe(**kwargs)
            r['observations'].append(dict(tick=w.tick,**asdict(obs)))
            return obs
        w.observe = sample
        fsm.run()
        r.update(fsm.report(),strict_truth=w.truth.strict,attempts_camera=fsm.attempts[S.CAMERA_ADJUST])
        if w.sheet_origin is not None:
            with w.truth.purpose('scoring'):
                edges = w.truth._read('constraints',lambda:w.call('tissueConstraints'))
            structure = a.out/'terminal_structure.npz'
            with structure.open('xb') as fp:
                np.savez_compressed(fp,edges=np.asarray(edges))
            r.update(structure_file=structure.name,structure_sha256=sha256(structure))
    except Exception as err:
        r['error'] = f'{type(err).__name__}: {err}'
    finally:
        try:
            if w is not None:
                r.update(events=w.event_log,actual_closed=w.jaws_closed(),actual_ready=w.at_ready_pose(),
                         truth_purposes=w.truth.reads_by_purpose,controller_sha256=w.controller_sha256)
        except Exception as err:
            r['error'] = r['error'] or f'{type(err).__name__}: {err}'
        if s is not None:
            try:
                stop_simulation(c,s)
            except Exception as err:
                r['cleanup_error'] = str(err)
        if c is not None:
            c.socket.close(linger=0)
            c.context.term()
        parent.put(dest,r)
    print(r.get('final_state'),r['error'] or r.get('reason'),flush=True)
    return int(bool(r['error'] or r['cleanup_error']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    for flag in ('out','evidence-out'):
        p.add_argument('--'+flag,type=Path,required=True)
    return run(p.parse_args())


if __name__=='__main__':
    raise SystemExit(main())
