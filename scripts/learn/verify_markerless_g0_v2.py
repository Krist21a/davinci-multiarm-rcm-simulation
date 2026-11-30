"""Fail-closed G0 verifier for markerless_stage1_v1; v1 evidence is immutable."""
import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import verify_markerless_g0 as baseline
from render_twin_unprinted import PROTOCOL_PATH, render_unprinted_twin
from throughput_probe import port_open


class _TwinTraceWorld(baseline._TwinTraceWorld):
    def __init__(self, *args, **kwargs):
        self.sheet_twin_frames = 0
        super().__init__(*args, **kwargs)

    def _perception_tick(self):
        if not self._render_twin:
            return
        sim = self.sim
        R, t = self.camera()
        sim.setObjectMatrix(self._hd_sensor, -1, np.column_stack((R, t)).flatten().tolist())
        sim.handleVisionSensor(self._hd_sensor)
        raw, rgb_res = sim.getVisionSensorImg(self._hd_sensor)
        raw_depth, depth_res = sim.getVisionSensorDepth(self._hd_sensor, 1)
        W, H = baseline.HD_RESOLUTION
        if tuple(rgb_res) != (W,H) or tuple(depth_res) != (W,H):
            raise ValueError('HD sensor resolution mismatch')
        rgb = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(H,W,3)[::-1]
        depth = np.frombuffer(bytes(raw_depth), dtype='<f4').reshape(H,W)[::-1]
        self.twin_frames += 1
        if self.sheet_origin is None:
            return
        f = (W/2)/math.tan(math.radians(self.endo['camera']['view_angle_deg'])/2)
        intr = np.array([W,H,f,self.far])
        with self.truth.purpose('dataset_label'):
            nodes = self.truth.nodes().reshape(-1,3)
            edges = np.asarray(self.call('tissueConstraints'), dtype=np.int64).reshape(-1,3)
        render_unprinted_twin(rgb, depth, intr, (nodes-t)@R, edges, self._appearance_seed)
        self.sheet_twin_frames += 1


def _episode(port, stage, cfg, scene, ep, twin):
    cfg = deepcopy(cfg)
    cfg['cut'].update(advance_m=ep['advance_m'], length_m=ep['target_length_m'], control_source='truth')
    cfg['sheet'], perception = baseline.make_simworld_sheet_and_perception_cfg(ep['guide_band_m'])
    cfg['perception'].update(perception, markers=not twin)
    args = SimpleNamespace(host='127.0.0.1', port=port, timeout=180., stage_dir=stage, scene=scene,
                           scenario=ep['scenario'], mode='full', occlusion_probe=None,
                           initial_view=[ep['yaw_deg'],ep['pitch_deg']], initial_view_insertion_m=ep['insertion_m'])
    client, sim = baseline.connect(args)
    trace = []
    try:
        world = _TwinTraceWorld(client, sim, args, cfg, mode='full',
                                events=baseline.scenario_events(cfg, ep['scenario']),
                                appearance_seed=ep['appearance_seed'], render_twin=twin)
        fsm = baseline.CutTaskFSM(world,cfg)
        observe = world.observe

        def traced(**kwargs):
            obs = observe(**kwargs)
            with world.truth.purpose('safety_monitor'):
                nodes = np.asarray(world.call('tissueNodes'), dtype=float)
            trace.append(dict(tick=world.tick, nodes_sha256=hashlib.sha256(nodes.tobytes()).hexdigest()))
            return obs

        world.observe = traced
        fsm.run()
        return dict(state=fsm.state.name, ticks=world.tick, trace=trace, twin_frames=world.twin_frames,
                    sheet_twin_frames=world.sheet_twin_frames,
                    errors=[e for e in world.event_log if e.get('event')=='perception_error'])
    finally:
        try:
            baseline.stop_simulation(client, sim)
        finally:
            client.socket.close(linger=0)
            client.context.term()


def case_passes(row):
    return (row['nodes_sha256_identical'] is True
            and row['baseline_ticks'] == row['twin_ticks'] > 0
            and row['baseline_state'] == row['twin_state'] in ('DONE','FAILED')
            and row['twin_frames'] == row['twin_ticks']
            and 0 < row['sheet_twin_frames'] <= row['twin_frames']
            and row['perception_errors'] == 0)


def _compare(ep, a, b):
    result = dict(scenario=ep['scenario'], index=ep['index'], seed=ep['seed'], guide_band_m=ep['guide_band_m'],
                  baseline_ticks=a['ticks'], twin_ticks=b['ticks'], baseline_state=a['state'], twin_state=b['state'],
                  twin_frames=b['twin_frames'], sheet_twin_frames=b['sheet_twin_frames'],
                  perception_errors=len(a['errors'])+len(b['errors']),
                  baseline_errors=a['errors'], twin_errors=b['errors'],
                  nodes_sha256_identical=a['trace']==b['trace'] and
                  len(a['trace'])==a['ticks'] and len(b['trace'])==b['ticks'],
                  baseline_trace=a['trace'], twin_trace=b['trace'])
    return dict(result, passed=case_passes(result))


def run_live_g0(port, out):
    historical = baseline.REPO/'validation/task/markerless_stage1_v1/g0_trace_identity.json'
    if out.resolve()==historical.resolve() or out.exists() or out.with_suffix('.sim.log').exists():
        raise ValueError(f'refusing to overwrite G0 evidence: {out}')
    if port_open(port):
        raise RuntimeError(f'dedicated port already in use: {port}')
    protocol = baseline.load_registered_protocol()
    cfg = json.loads((baseline.REPO/protocol['references']['base_config']).read_bytes())
    scene = baseline.REPO/protocol['references']['scene']
    cases = baseline._g0_cases(protocol)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(protocol_id=protocol['id'], gate='G0_trace_identity', verifier='verify_markerless_g0_v2',
                  protocol_sha256=hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  render_twin_sha256=hashlib.sha256(Path(render_unprinted_twin.__code__.co_filename).read_bytes()).hexdigest(),
                  port=port, cases=[], error=None)
    proc = log = None
    try:
        with TemporaryDirectory(prefix=f'markerless_g0_v2_{port}_') as directory:
            proc, log, _ = baseline.launch(port, f'_markerless_g0_{port}', out.with_suffix('.sim.log'))
            try:
                for ep in cases:
                    a = _episode(port,Path(directory),cfg,scene,ep,False)
                    b = _episode(port,Path(directory),cfg,scene,ep,True)
                    report['cases'].append(_compare(ep,a,b))
            finally:
                baseline.shutdown(proc,log)
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    report['simulator_exited'] = proc is not None and proc.poll() is not None
    report['port_free'] = not port_open(port)
    rows = report['cases']
    report['passed'] = (report['error'] is None and report['simulator_exited'] and report['port_free']
                        and tuple(r['scenario'] for r in rows)==baseline.G0_SCENARIOS
                        and all(r['passed'] for r in rows))
    with out.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=24810)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    result = run_live_g0(args.port,args.out)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)
