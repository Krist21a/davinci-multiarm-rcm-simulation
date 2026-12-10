"""Record clear-jaw post-closure RGB-D pairs during a nominal truth-feedback acquisition."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tip_data import REPO, write_json
import run_cut_task as task
from capture_m5_temporal_coded import BANKS, PRINT
from m5_guarded_post_bite_v2 import RoutinePostBiteFSM

PLAN = REPO / 'config/task/m5_guarded_post_bite_v2.json'
NATIVE_CONTROLLER = 'd403b81dd20b1d0cba44300c2f6a52163d63bd3c06a4f8e8a2ac51a143469ca2'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    task.add_arguments(p)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(PLAN.read_bytes())
    base = REPO / 'config/task/cut_task.json'
    scene = task.INSTRUMENT_SCENE
    if (task.sha256(scene) != plan['scene_sha256']
            or task.sha256(base) != plan['base_config_sha256']):
        p.error('registered scene or base config changed')
    args.out.mkdir(exist_ok=False)
    frames = args.out / 'rgbd'
    frames.mkdir()
    reg = dict(protocol=plan, sources={task.relative(path): task.sha256(path) for path in (
        PLAN, PRINT, Path(__file__).resolve(),
        Path(__file__).resolve().with_name('capture_m5_temporal_coded.py'),
        task.HERE / 'm5_guarded_post_bite_v2.py', Path(task.__file__).resolve(),
        task.HERE / 'sim_world.py', task.HERE / 'cut_fsm.py',
        REPO / 'src/tissue/tissue.lua', REPO / 'config/endoscope/endoscope.json',
    )})
    lock = args.out / 'registration.json'
    write_json(lock, reg)
    manifest = dict(registration_sha256=task.sha256(lock), seed=None, attempts=[], calibration=None)

    class CaptureWorld(task.SimWorld):
        pending = None
        post_bite_pending = False
        reference = None
        epoch = 0

        def start(self):
            if self.controller_sha256 != NATIVE_CONTROLLER:
                raise ValueError('unexpected native controller')
            sim = self.sim
            base_source = sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n')
            source = base_source + '\nlocal drawPrinted=render\n' + PRINT.read_text(encoding='utf-8') + BANKS
            sim.setStringProperty(self.ctrl, 'code', source)
            if sim.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n') != source:
                raise ValueError('staged passive print verification failed')
            self.controller_sha256 = hashlib.sha256(source.encode()).hexdigest()
            super().start()

        def snapshot(self, name):
            s = self.sim
            camera = self.cam
            angle_param = s.visionfloatparam_perspective_angle
            angle = s.getObjectFloatParam(camera, angle_param)
            size = [self.W, self.H]
            if list(s.getVisionSensorRes(camera)) != size or abs(angle - math.radians(70)) > 1e-6:
                raise ValueError('unexpected native optics')
            rgb0, z0 = np.asarray(self.image).copy(), self.depth.copy()
            t0 = s.getSimulationTime()
            R, t = self.camera()
            row = dict(tick=self.tick, sim_time=t0, epoch=self.epoch, views={})
            try:
                if not self.call('drawTemporalMaterial'):
                    raise ValueError('passive print refused')
                for field, optic in plan['capture_optics'].items():
                    w, h = res = optic['size']
                    a = math.radians(optic['hfov_deg'])
                    s.setObjectFloatParam(camera, angle_param, a)
                    s.setIntArray2Property(camera, 'resolution', res)
                    s.handleVisionSensor(camera)
                    rgb, sr = s.getVisionSensorImg(camera)
                    depth, dr = s.getVisionSensorDepth(camera, 1)
                    actual = s.getObjectFloatParam(camera, angle_param)
                    if list(sr) != res or list(dr) != res or abs(actual - a) > 1e-6:
                        raise ValueError('capture optics readback failed')
                    file = frames / f'{name}_{field}.npz'
                    with file.open('xb') as f:
                        np.savez_compressed(f, rgb=np.frombuffer(bytes(rgb), np.uint8).reshape(h, w, 3)[::-1],
                                            depth=np.frombuffer(bytes(depth), '<f4').reshape(h, w)[::-1],
                                            cam_R=R, cam_t=t, focal=w/2/math.tan(actual/2),
                                            far=self.far, angle_rad=actual)
                    row['views'][field] = dict(file=file.name, sha256=task.sha256(file))
            finally:
                s.setObjectFloatParam(camera, angle_param, angle)
                s.setIntArray2Property(camera, 'resolution', size)
                if not self.call('setCellCertificatePrint', False):
                    raise ValueError('passive print restore refused')
                self.render()
            R1, t1 = self.camera()
            if (s.getSimulationTime() != t0 or not np.array_equal(R1, R) or not np.array_equal(t1, t)
                    or list(s.getVisionSensorRes(camera)) != size
                    or abs(s.getObjectFloatParam(camera, angle_param) - angle) > 1e-6
                    or not np.array_equal(self.image, rgb0) or not np.array_equal(self.depth, z0)):
                raise ValueError('still frame or original RGB-D not restored')
            return row

        def command(self, arm, *args, **kwargs):
            if arm != self.cutter and self.reference is not None:
                self.epoch += 1
            return super().command(arm, *args, **kwargs)

        def release(self, arm):
            if self.reference is not None:
                self.epoch += 1
            return super().release(arm)

        def close_scissors(self):
            if self.post_bite_pending or self.reference is None:
                return False
            seq = len(manifest['attempts']) + 1
            row = dict(attempt=seq, accepted=None, before=self.reference, after=None,
                       closure_tick=self.tick, closure_epoch=self.epoch, backoff_tick=None)
            manifest['attempts'].append(row)
            ok = super().close_scissors()
            row['accepted'] = bool(ok)
            if ok:
                self.pending = row
                self.post_bite_pending = True
            return ok

        def record_post_bite(self, obs):
            row, self.pending = self.pending, None
            if row is None or not self.jaws_closed():
                raise ValueError('unbound post-bite frame')
            # The accepted routine event is the last match, regardless of observation logging.
            event = next((e for e in reversed(self.event_log) if e['event']=='routine_post_bite_backoff'), None)
            if event is None or event['tick'] != row['closure_tick']+1 or not event['accepted']:
                raise ValueError('missing accepted back-off for this closure')
            row['backoff_tick'] = event['tick']
            row['after'] = self.snapshot(f"cut_{row['attempt']:02d}_clear")
            self.reference = row['after']

    class CaptureFSM(RoutinePostBiteFSM):
        def on_align(self, obs):
            if manifest['seed'] is None:
                arms = self.primary, self.assist
                if not all(obs.grasped.get(a, 0) >= self.cfg['grasp']['min_nodes'] for a in arms):
                    raise ValueError('loaded seed requires both grips')
                manifest['calibration'] = dict(tcp_local=self.w._tcp_local.tolist())
                manifest['seed'] = self.w.snapshot('loaded')
                self.w.reference = manifest['seed']
            super().on_align(obs)

    argv = ['--mode', 'full', '--scenario', 'nominal', '--control-source', 'truth',
            '--align-mode', 'tool_pose', '--trace', '--scene', str(scene), '--name', 'nominal',
            '--host', args.host, '--port', str(args.port), '--stage-dir', str(args.stage_dir),
            '--timeout', str(args.timeout)]
    try:
        with (patch.object(task, 'SimWorld', CaptureWorld), patch.object(task, 'CutTaskFSM', CaptureFSM),
              patch.object(task, 'OUT', args.out), patch.object(sys, 'argv', [task.__file__, *argv])):
            rc = task.main()
    finally:
        nominal = args.out / 'nominal.json'
        manifest['nominal_sha256'] = task.sha256(nominal) if nominal.exists() else None
        write_json(args.out / 'capture.json', manifest)
    print('capture:', args.out, flush=True)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
