"""Capture a separate passive RGB-D sensor at the sealed v9 closed state."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import run_same_bite as parent
from run_cut_task import REPO, add_arguments, sha256
from run_m5_endpoint_review_v4 import ACTIVE, PARENT, RESERVE, SPEC as REVIEW
from run_m5_outboard_review_v9 import PRINT, STUDY, OutboardWorld, RetainedFSM, RETAINED, SPEC as V9

SPEC = REPO/'config/task/m5_passive_observer_v13.json'


class PassiveWorld(OutboardWorld):
    def read_review(self, obs):
        self.snapshot_print('review')
        reference = self.event_log[-1]
        repeated = self.args.evidence_out/reference['file']
        with np.load(repeated, allow_pickle=False) as a, np.load(self.args.reference_frame, allow_pickle=False) as b:
            if set(a.files) != set(b.files) or not all(np.array_equal(a[k], b[k]) for k in a.files):
                raise ValueError('failed to reproduce the closed v9 observation exactly')
        if not self.jaws_closed():
            raise ValueError('passive exposure requires closed jaws')
        s, base = self.sim, self.cam
        stamp = s.getSimulationTime()
        base_matrix = s.getObjectMatrix(base, -1)
        rgb0, z0 = np.asarray(self.image).copy(), self.depth.copy()
        w, h = res = [2560, 1920]
        R = np.asarray(self.args.observer['camera_to_world_R'])
        t = np.asarray(self.args.observer['camera_world_m'])
        desired = np.column_stack((R, t))
        angle_param = s.visionfloatparam_perspective_angle
        original_angle = s.getObjectFloatParam(base, angle_param)
        original_res = list(s.getVisionSensorRes(base))
        copied, = s.copyPasteObjects([base], 0)
        if copied == base or s.getObjectType(copied) != s.object_visionsensor_type:
            raise ValueError('invalid passive sensor copy')
        try:
            s.setObjectParent(copied, -1, True)
            s.setObjectMatrix(copied, -1, desired.flatten().tolist())
            s.setObjectFloatParam(copied, angle_param, math.pi/3)
            s.setIntArray2Property(copied, 'resolution', res)
            actual = np.asarray(s.getObjectMatrix(copied, -1)).reshape(3, 4)
            angle = s.getObjectFloatParam(copied, angle_param)
            if (not np.allclose(actual, desired, atol=1e-8, rtol=0)
                    or abs(angle-math.pi/3) > 1e-6 or list(s.getVisionSensorRes(copied)) != res):
                raise ValueError('passive observer setup readback mismatch')
            if not self.call('drawRetainedPrintV7', True):
                raise ValueError('outboard print refused')
            s.handleVisionSensor(copied)
            rgb, size_rgb = s.getVisionSensorImg(copied)
            depth, size_z = s.getVisionSensorDepth(copied, 1)
            if list(size_rgb) != res or list(size_z) != res:
                raise ValueError('wrong passive capture size')
        finally:
            s.removeObjects([copied])
            if not self.call('drawRetainedPrintV7', False):
                raise ValueError('native unprinted rendering restore refused')
            self.render()
        if (s.getSimulationTime() != stamp or stamp != reference['sim_time'] or not self.jaws_closed()
                or s.getObjectMatrix(base, -1) != base_matrix or list(s.getVisionSensorRes(base)) != original_res
                or s.getObjectFloatParam(base, angle_param) != original_angle
                or not np.array_equal(np.asarray(self.image), rgb0) or not np.array_equal(self.depth, z0)):
            raise ValueError('native camera or held state changed during passive render')
        path = self.args.evidence_out/f'{self.tick:03d}_observer.npz'
        with path.open('xb') as file:
            np.savez_compressed(file, rgb=np.frombuffer(bytes(rgb), np.uint8).reshape(h,w,3)[::-1],
                                depth=np.frombuffer(bytes(depth), '<f4').reshape(h,w)[::-1],
                                cam_R=actual[:,:3], cam_t=actual[:,3], focal=w/2/math.tan(angle/2),
                                far=self.far, hfov_rad=angle, tcp_local=self._tcp_local)
        self.event_log.append(dict(event='passive_observer_exposure', tick=self.tick, sim_time=stamp,
                                   file=path.name, frame_sha256=sha256(path),
                                   matched_reference_frame=True, main_rgbd_restored=True))
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_arguments(ap)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--evidence-out', required=True, type=Path)
    ap.add_argument('--reference-frame', required=True, type=Path)
    args = ap.parse_args()
    plan = json.loads(SPEC.read_bytes())
    design = REPO/plan['design']['file']
    ref = REPO/plan['reference']['report']
    if (sha256(design) != plan['design']['sha256'] or sha256(ref) != plan['reference']['report_sha256']
            or sha256(args.reference_frame) != plan['reference']['frame_sha256']
            or REPO/plan['parent'] != V9):
        raise ValueError('historical observation or observer design pin mismatch')
    args.observer = json.loads(design.read_bytes())[plan['design']['pick']]
    if args.observer['baseline_mm'] != 100 or not args.observer['no_nearer_mesh_sample']:
        raise ValueError('unregistered passive observer')
    args.review_target = json.loads(V9.read_bytes())['review_target']
    args.targets = json.loads(ACTIVE.read_bytes())['recovery_targets']
    args.reserve_m = json.loads(RESERVE.read_bytes())['advance_reserve_m']
    if args.review_target != [4.5, -4.5, .08] or args.reserve_m != .00015:
        raise ValueError('unregistered native approach/review')
    args.case = 'nominal'
    args.capture = None
    args.evidence_out.mkdir(exist_ok=False)
    files = (SPEC, V9, RETAINED, design, ref, PRINT, STUDY, REVIEW, RESERVE, PARENT, Path(__file__).resolve(),
             *(Path(__file__).resolve().with_name(n) for n in ('run_m5_outboard_review_v9.py',
               'run_m5_retained_print_v7.py', 'run_m5_endpoint_review_v4.py',
               'run_m5_sweep_reserve_v3.py', 'run_m5_guarded_post_bite_v2.py', 'm5_guarded_post_bite_v2.py')),
             *(REPO/'scripts/vision'/n for n in ('m5_local_endpoint_v2.py', 'm5_local_endpoint_v3.py',
                                               'row9_terminal.py')), REPO/'scripts/learn/tip_marker_gate_dev.py')
    return parent.run(args, world_class=PassiveWorld, fsm_class=RetainedFSM, active_spec=ACTIVE,
                      policy='passive_observer_v13', extra_sources=files)


if __name__ == '__main__':
    raise SystemExit(main())
