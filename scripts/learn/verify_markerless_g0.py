"""Stage 1A Gate G0 verifier: offline validation (--dry-run) and live paired nodes_sha256
trace-identity check between baseline render and unprinted Stage 1A render twin.
"""
import argparse
import hashlib
import json
import sys
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

LEARN_DIR = Path(__file__).resolve().parent
TASK_DIR = LEARN_DIR.parent / 'task'
BUILD_DIR = LEARN_DIR.parent / 'build'
for p in (LEARN_DIR, TASK_DIR, BUILD_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cut_fsm import CutTaskFSM  # noqa: E402
from render_twin_unprinted import (  # noqa: E402
    REPO,
    build_split_plan,
    load_registered_protocol,
    make_simworld_sheet_and_perception_cfg,
    render_unprinted_twin,
    sample_episode,
)
from run_cut_task import scenario_events  # noqa: E402
from sim_world import SimWorld  # noqa: E402
from simtools import connect, stop_simulation  # noqa: E402
from throughput_probe import launch, shutdown, write_json  # noqa: E402

G0_SCENARIOS = ('nominal', 'occlusion_transient', 'slip_regrasp')
HD_RESOLUTION = (1280, 960)


def _g0_cases(proto):
    """Select one deterministic episode per required G0 scenario from D_train."""
    plan = build_split_plan(proto)
    picked = {}
    for idx in range(len(plan['D_train'])):
        ep = sample_episode('D_train', idx, proto=proto, split_plan=plan)
        if ep['scenario'] in G0_SCENARIOS and ep['scenario'] not in picked:
            picked[ep['scenario']] = ep
        if len(picked) == len(G0_SCENARIOS):
            return [picked[s] for s in G0_SCENARIOS]
    raise RuntimeError('failed to find all G0 scenarios in D_train')


def run_dry_check():
    proto = load_registered_protocol()
    plan = build_split_plan(proto)
    cases = _g0_cases(proto)
    strata_counts = {
        split: {str(g): sum(1 for v in vals if v == g) for g in (0.0001, 0.0005, 0.0015, None)}
        for split, vals in plan.items()
    }
    checked_cases = []
    for ep in cases:
        sheet_cfg, perc_cfg = make_simworld_sheet_and_perception_cfg(ep['guide_band_m'])
        checked_cases.append(dict(
            scenario=ep['scenario'],
            index=ep['index'],
            seed=ep['seed'],
            guide_band_m=ep['guide_band_m'],
            sheet_cfg=sheet_cfg,
            perception_cfg=perc_cfg,
        ))
    return dict(
        mode='dry_run',
        protocol_id=proto['id'],
        status=proto['status'],
        strata_counts=strata_counts,
        g0_cases=checked_cases,
        passed=True,
    )


class _TwinTraceWorld(SimWorld):
    """SimWorld subclass that renders the HD unprinted twin on _perception_tick without touching control."""

    def __init__(self, *args, appearance_seed=0, render_twin=False, **kwargs):
        self._appearance_seed = int(appearance_seed)
        self._render_twin = bool(render_twin)
        self._hd_sensor = None
        self.twin_frames = 0
        super().__init__(*args, **kwargs)
        if self._render_twin:
            self._hd_sensor = self._spawn_hd_sensor()

    def _spawn_hd_sensor(self):
        sim = self.sim
        out = sim.copyPasteObjects([self.cam], 0)
        handle = out[0] if isinstance(out, (list, tuple)) else out
        sim.setObjectInt32Param(handle, sim.visionintparam_resolution_x, HD_RESOLUTION[0])
        sim.setObjectInt32Param(handle, sim.visionintparam_resolution_y, HD_RESOLUTION[1])
        sim.setObjectParent(handle, -1, True)
        return handle

    def _perception_tick(self):
        if not self._render_twin:
            return
        cam_R, cam_t = self.camera()
        self.sim.setObjectMatrix(self._hd_sensor, -1, np.column_stack([cam_R, cam_t]).flatten().tolist())
        self.sim.handleVisionSensor(self._hd_sensor)
        raw, res = self.sim.getVisionSensorImg(self._hd_sensor)
        d, _ = self.sim.getVisionSensorDepth(self._hd_sensor, 1)
        W2, H2 = int(res[0]), int(res[1])
        rgb = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(H2, W2, 3)[::-1].copy()
        depth = np.array(self.sim.unpackFloatTable(d), dtype=np.float32).reshape(H2, W2)[::-1]
        c = self.endo['camera']
        f2 = (W2 / 2.0) / math.tan(math.radians(c['view_angle_deg']) / 2.0)
        intr = np.array([W2, H2, f2, self.far], dtype=np.float64)
        with self.truth.purpose('dataset_label'):
            nodes_world = self.truth.nodes().reshape(-1, 3)
            constraints = np.array(self.call('tissueConstraints'), dtype=np.int64).reshape(-1, 3)
        cam_nodes = (nodes_world - cam_t) @ cam_R
        _ = render_unprinted_twin(rgb, depth, intr, cam_nodes, constraints, self._appearance_seed)
        self.twin_frames += 1


def _run_live_episode(port, stage, base_cfg, scene_path, ep, unprinted_twin):
    cfg = deepcopy(base_cfg)
    cfg['cut'].update(advance_m=ep['advance_m'], length_m=ep['target_length_m'], control_source='truth')
    if unprinted_twin:
        sheet_cfg, perc_cfg = make_simworld_sheet_and_perception_cfg(ep['guide_band_m'])
        cfg['sheet'] = sheet_cfg
        cfg['perception'].update(perc_cfg)
    else:
        cfg['sheet'] = {'seam_mode': 'surface', 'ruler_print': False, 'indexed_print': False}
        if ep['guide_band_m'] is not None:
            cfg['sheet']['guide_band_m'] = float(ep['guide_band_m'])
        cfg['perception'].update(mode='shadow', markers=True, material_pattern=False, exclude_tcp_marker=True)
    events = scenario_events(cfg, ep['scenario'])
    args = SimpleNamespace(
        host='127.0.0.1', port=port, timeout=180.0, stage_dir=stage,
        scene=scene_path, scenario=ep['scenario'], mode='full',
        initial_view=[ep['yaw_deg'], ep['pitch_deg']],
        initial_view_insertion_m=ep['insertion_m'],
        run_id=uuid.uuid4().hex, report_name='g0_verify', occlusion_probe=None,
    )
    client, sim = connect(args)
    trace = []
    try:
        world = _TwinTraceWorld(
            client, sim, args, cfg, mode='full', events=events,
            appearance_seed=ep['appearance_seed'], render_twin=unprinted_twin,
        )
        fsm = CutTaskFSM(world, cfg)
        orig_observe = world.observe

        def traced_observe(**kwargs):
            obs = orig_observe(**kwargs)
            with world.truth.purpose('safety_monitor'):
                digest = hashlib.sha256(
                    np.asarray(world.call('tissueNodes'), dtype=float).tobytes()
                ).hexdigest()
            trace.append(dict(tick=int(world.tick), nodes_sha256=digest))
            return obs

        world.observe = traced_observe
        fsm.run()
        return dict(state=fsm.state.name, ticks=int(world.tick), twin_frames=world.twin_frames, trace=trace)
    finally:
        try:
            stop_simulation(client, sim)
        finally:
            client.socket.close(linger=0)
            client.context.term()


def run_live_g0(port, out_path):
    if out_path.exists():
        raise SystemExit(f'refusing to overwrite existing report: {out_path}')
    proto = load_registered_protocol()
    base_cfg = json.loads((REPO / proto['references']['base_config']).read_bytes())
    scene_path = REPO / proto['references']['scene']
    cases = _g0_cases(proto)

    stage = Path(tempfile.gettempdir()) / f'markerless_g0_{port}'
    stage.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix('.sim.log')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    proc, log, _ = launch(port, f'_markerless_g0_{port}', log_path)
    results = []
    try:
        for ep in cases:
            base_run = _run_live_episode(port, stage, base_cfg, scene_path, ep, unprinted_twin=False)
            twin_run = _run_live_episode(port, stage, base_cfg, scene_path, ep, unprinted_twin=True)
            match = base_run['trace'] == twin_run['trace']
            results.append(dict(
                scenario=ep['scenario'],
                index=ep['index'],
                guide_band_m=ep['guide_band_m'],
                baseline_ticks=base_run['ticks'],
                twin_ticks=twin_run['ticks'],
                twin_frames=twin_run['twin_frames'],
                nodes_sha256_identical=match,
            ))
    finally:
        shutdown(proc, log)

    report = dict(
        protocol_id=proto['id'],
        gate='G0_trace_identity',
        cases=results,
        passed=all(r['nodes_sha256_identical'] for r in results) and len(results) >= 3,
    )
    write_json(out_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='run offline G0 config/protocol checks only')
    parser.add_argument('--port', type=int, default=24810)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.dry_run:
        summary = run_dry_check()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary['passed'] else 1
    if not args.out:
        parser.error('--out is required unless --dry-run is set')
    report = run_live_g0(args.port, args.out)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
