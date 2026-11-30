"""Mechanical Stage 1A episode acquisition engine.

This module only captures raw/shaded frames, truth labels, QA copies, subprocess cleanup,
and per-episode manifests. It contains no CLI, sampling policy, thresholds, gates, or
production scheduling.
"""
import hashlib
import os
import time
import uuid
from copy import deepcopy
from pathlib import Path
from subprocess import PIPE, STDOUT, Popen
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from collect import (CutTaskFSM, LearnWorld, REPO, S, _jsonable, atomic_npz,
                     completion_issues, connect, scenario_events, stop_simulation,
                     write_json)
from render_twin_unprinted import (make_simworld_sheet_and_perception_cfg,
                                   make_stream_rgb_fk, render_unprinted_twin)
from throughput_probe import SIM_EXE, port_open, shutdown

LABELS = ('label_tcp_M', 'label_yaw_M', 'label_grip', 'label_nodes',
          'label_tissue_alive', 'label_cut_length', 'label_cut_front')
RETRACTOR_MARKERS = ('psm1_tool_tip_visual', 'psm3_tool_tip_visual')


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class CaptureWorld(LearnWorld):
    def __init__(self, *args, episode, out, **kwargs):
        self.episode, self.out = episode, out
        self.frames = []
        self.first_sheet = self.last_sheet = self.reference = None
        super().__init__(*args, capture=dict(hd_twin=True), **kwargs)
        if (self.W, self.H) != (640, 480) or self.markers:
            raise RuntimeError('expected marker-free 640x480 primary camera')
        if len(getattr(self, 'retractor_marker_optics', ())) != len(RETRACTOR_MARKERS):
            raise RuntimeError('mandatory retractor marker exclusion did not run')

    def _exclude_tcp_marker(self):
        cutter = super()._exclude_tcp_marker()
        self.retractor_marker_optics = self._exclude_retractor_markers()
        return cutter

    def _exclude_retractor_markers(self):
        sim = self.sim
        handles = [(alias, self.by[alias]) for alias in RETRACTOR_MARKERS]
        if any(sim.getObjectType(h) != sim.object_shape_type for _, h in handles):
            raise ValueError('expected URDF retractor marker shapes')
        bit = sim.objectspecialproperty_renderable
        layer_param = sim.objintparam_visibility_layer
        rows = []
        for alias, h in handles:
            before = sim.getObjectSpecialProperty(h)
            layer = sim.getObjectInt32Param(h, layer_param)
            sim.setObjectInt32Param(h, layer_param, 0)
            sim.setObjectSpecialProperty(h, before & ~bit)
            after = sim.getObjectSpecialProperty(h)
            layer_after = sim.getObjectInt32Param(h, layer_param)
            if after != (before & ~bit) or layer_after != 0:
                raise RuntimeError(f'{alias} optics readback mismatch')
            rows.append(dict(alias=alias, layer_before=layer, layer_after=layer_after,
                             properties_before=before, properties_after=after, render_bit=bit))
        return rows

    def _perception_tick(self):
        R, t = self.camera()
        self._pose_sensor(self.sim, self._twin, R, t)
        hd_rgb, hd_depth = self._snap(self._twin, 1280, 960)
        rgb = np.asarray(self.image)
        depth = np.asarray(self.depth, dtype=np.float32)
        intr, hi = self._intrinsics(640, 480), self._intrinsics(1280, 960)
        with self.truth.purpose('dataset_label'):
            labels = {k: v for k, v in self._labels().items() if k in LABELS}
            labels['label_jaw_rad'] = float(self.call('getWristState', self.index[self.cutter])['jaw'])
        for key, empty in (
                ('label_nodes', np.zeros((0, 0, 3))),
                ('label_tissue_alive', np.zeros((0, 3), dtype=np.int64)),
                ('label_cut_length', np.float64(0.)),
                ('label_cut_front', np.full(3, np.nan))):
            labels.setdefault(key, empty)
        for k in ('label_tcp_M', 'label_yaw_M', 'label_grip', 'label_jaw_rad'):
            if not np.isfinite(labels[k]).all():
                raise ValueError(f'invalid {k}')
        has_sheet = self.sheet_origin is not None
        name = f'frame_{len(self.frames)+1:04d}'
        raw = None
        if has_sheet:
            cam_nodes = (labels['label_nodes'].reshape(-1, 3)-t)@R
            args = cam_nodes, labels['label_tissue_alive'], self.episode['appearance_seed']
            raw = dict(rgb=rgb.copy(), hd_rgb=hd_rgb.copy())
            rgb = render_unprinted_twin(rgb, depth, intr, *args)
            hd_rgb = render_unprinted_twin(hd_rgb, hd_depth, hi, *args)
        noise_seed = self.episode['frame_seeds'][len(self.frames)]
        prior = make_stream_rgb_fk(rgb, intr, labels['label_tcp_M'],
                                   labels['label_jaw_rad'], noise_seed['fk_seed'])
        path = self.out/f'{name}.npz'
        atomic_npz(self.out/name, dict(rgb=rgb, depth=depth, cam_R=R, cam_t=t, intrinsics=intr,
                                      hd_rgb=hd_rgb, hd_depth=hd_depth, hd_cam_R=R, hd_cam_t=t,
                                      hd_intrinsics=hi, sensor_fk_tcp_M=prior['corrupted_tcp_M'],
                                      sensor_fk_jaw_rad=prior['corrupted_jaw_rad'], **labels))
        self.frames.append(dict(name=path.name, sha256=_sha(path), bytes=path.stat().st_size,
                                has_sheet=has_sheet, **noise_seed))
        if has_sheet:
            sample = (path.name, raw)
            if self.first_sheet is None:
                self.first_sheet = sample
            self.last_sheet = sample


def _error_text(exc):
    return f'{type(exc).__name__}: {exc}'


def _append_error(record, key, exc):
    text = _error_text(exc)
    record[key] = text if record[key] is None else record[key] + '; ' + text


def run_job(job):
    """Run one acquisition episode on one fresh dedicated simulator and write its manifest."""
    episode = dict(job['episode'])
    out = Path(job['out'])
    review = Path(job['review'])
    stage_root = Path(job['stage_root'])
    log_path = Path(job['log'])
    manifest = Path(job['manifest'])
    port = int(job['port'])
    scene = Path(job['scene'])
    if not scene.is_absolute():
        scene = REPO/scene

    record = dict(
        episode={k: v for k, v in episode.items() if k != 'frame_seeds'},
        port=port,
        out=out,
        review=review,
        log=log_path,
        manifest=manifest,
        run_id=None,
        error=None,
        startup_error=None,
        cleanup_error=None,
        final_state=None,
        reason=None,
        completion_issues=None,
        frames=[],
        ticks=None,
        perception_errors=[],
        truth_reads_by_purpose={},
        reference_frame=None,
        reviews={},
        nodes_trace=[],
        retractor_marker_optics=[],
        sim_startup_s=None,
        wall_s=None,
        simulator_exited=False,
        port_free=None,
    )
    t0 = time.perf_counter()
    proc = log = client = sim = world = fsm = None
    startup_finished = False
    last_obs = None

    def close_client():
        nonlocal client, sim
        if client is None:
            return
        try:
            try:
                stop_simulation(client, sim)
            finally:
                client.socket.close(linger=0)
                client.context.term()
        except Exception as exc:
            _append_error(record, 'cleanup_error', exc)

    def harvest_world():
        if world is None:
            return
        record['frames'] = list(world.frames)
        record['ticks'] = world.tick
        record['perception_errors'] = [e for e in world.event_log
                                       if e.get('event') == 'perception_error']
        record['truth_reads_by_purpose'] = dict(world.truth.reads_by_purpose)
        record['reference_frame'] = None if world.reference is None else world.reference[0]
        record['retractor_marker_optics'] = list(world.retractor_marker_optics)
        if not job.get('save_reviews', True):
            return
        samples = {
            'first_sheet': world.first_sheet,
            'loaded': world.reference,
            'last_sheet': world.last_sheet,
        }
        for key, sample in samples.items():
            if sample is None:
                continue
            frame, raw = sample
            atomic_npz(review/key, raw)
            raw_path = review/f'{key}.npz'
            record['reviews'][key] = dict(frame=frame, raw_path=raw_path, sha256=_sha(raw_path))

    try:
        try:
            out.mkdir(parents=True, exist_ok=False)
            if job.get('save_reviews', True):
                review.mkdir(parents=True, exist_ok=False)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=f'stage1_{port}_', dir=stage_root) as directory:
                stage = Path(directory).resolve()
                if not str(stage).isascii():
                    raise ValueError(f'stage path is not ASCII: {stage}')
                try:
                    if port_open(port):
                        raise RuntimeError(f'port {port} already in use')
                    env = os.environ.copy()
                    env['COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX'] = f'_markerless_stage1_{port}'
                    log = log_path.open('w', encoding='utf-8')
                    proc = Popen([str(SIM_EXE), '-h', f'-GzmqRemoteApi.rpcPort={port}'],
                                 stdin=PIPE, stdout=log, stderr=STDOUT, env=env)
                    t_start = time.monotonic()
                    while True:
                        if proc.poll() is not None:
                            raise RuntimeError('simulator exited during startup: '
                                               f'{proc.returncode}')
                        if port_open(port):
                            record['sim_startup_s'] = round(time.monotonic()-t_start, 3)
                            break
                        if time.monotonic()-t_start >= 120:
                            raise TimeoutError(f'simulator on {port} did not open its RPC port')
                        time.sleep(.5)
                    startup_finished = True

                    cfg = deepcopy(job['cfg'])
                    cfg['cut'].update(advance_m=episode['advance_m'],
                                      length_m=episode['target_length_m'],
                                      control_source='truth')
                    cfg['sheet'], perception_cfg = make_simworld_sheet_and_perception_cfg(
                        episode['guide_band_m'])
                    cfg['perception'].update(perception_cfg)
                    args = SimpleNamespace(
                        host='127.0.0.1', port=port, timeout=180., stage_dir=stage,
                        scene=scene, scenario=episode['scenario'], mode='full',
                        occlusion_probe=None,
                        initial_view=[episode['yaw_deg'], episode['pitch_deg']],
                        initial_view_insertion_m=episode['insertion_m'],
                        run_id=uuid.uuid4().hex)
                    record['run_id'] = args.run_id
                    client, sim = connect(args)
                    try:
                        world = CaptureWorld(
                            client, sim, args, cfg, mode='full',
                            events=scenario_events(cfg, episode['scenario']),
                            episode=episode, out=out)
                        fsm = CutTaskFSM(world, cfg)
                        observe = world.observe

                        def observed(**kwargs):
                            nonlocal last_obs
                            before = len(world.frames)
                            obs = observe(**kwargs)
                            if job.get('trace_nodes', False):
                                with world.truth.purpose('safety_monitor'):
                                    nodes = np.asarray(world.call('tissueNodes'), dtype=float)
                                record['nodes_trace'].append(dict(
                                    tick=world.tick,
                                    nodes_sha256=hashlib.sha256(nodes.tobytes()).hexdigest()))
                            last_obs = obs
                            if (world.reference is None and len(world.frames) > before
                                    and fsm.state == S.EXPOSE and obs.cut_length_m == 0
                                    and not obs.torn and not obs.faults
                                    and fsm.grasps_ok(obs) and fsm.tension_ok(obs)
                                    and fsm.centred(obs)
                                    and world.last_sheet is not None
                                    and world.last_sheet[0] == world.frames[-1]['name']):
                                world.reference = world.last_sheet
                            return obs

                        world.observe = observed
                        fsm.run()
                        record['final_state'] = fsm.state.name
                        record['reason'] = fsm.reason
                        if last_obs is not None:
                            record['completion_issues'] = completion_issues(last_obs, cfg)
                    finally:
                        if fsm is not None:
                            record['final_state'] = fsm.state.name
                            record['reason'] = fsm.reason
                        try:
                            harvest_world()
                        except Exception as exc:
                            _append_error(record, 'error', exc)
                        close_client()
                except Exception as exc:
                    key = 'error' if startup_finished else 'startup_error'
                    _append_error(record, key, exc)
                finally:
                    try:
                        if proc is not None:
                            shutdown(proc, log)
                        elif log is not None:
                            log.close()
                    except Exception as exc:
                        _append_error(record, 'cleanup_error', exc)
        except Exception as exc:
            if record['error'] is None and record['startup_error'] is None:
                _append_error(record, 'startup_error', exc)
    finally:
        record['wall_s'] = round(time.perf_counter()-t0, 3)
        record['simulator_exited'] = proc is not None and proc.poll() is not None
        record['port_free'] = not port_open(port)
        write_json(manifest, _jsonable(record))
    return record
