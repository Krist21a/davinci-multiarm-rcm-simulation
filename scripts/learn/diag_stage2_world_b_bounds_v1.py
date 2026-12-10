"""S2-U2-Diag: two write-once, simulation-only physical probes; no D2 dispatcher."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import hashlib
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import audit_markerless_stage2_d2_v2 as audit
import stage2_d2_protocol_v2 as cfg
import stage2_world_b_driver_v2 as driver


u1 = driver.u1
OUT = cfg.OUT.parent / 'd2_v2_diag'
SOURCE = Path(__file__).resolve()
HEAD = '1c65d8274c5710d7da00807ec0bf53dabcdfeafa'
U2 = '08f3af2c65f603b6fd683386fe6def84db25560a607d931503648284587033fa'
PORTS = (24950, 24951, 24952, 24953)
MAXIMA = (4.5, 4., 3.5)
PITCH = (-1.5, 4.5)
INSERT = (.078, .088)
MODES = {'abrupt_1p5': (1500, 1), 'ramped_1p5': (1500, 5), 'abrupt_1p2': (1200, 1)}
PAIRS = ((1, 22), (1, 14), (9, 22))
ROWS = [4, 6, 8, 10]
PURPOSES = {'dataset_label', 'safety_monitor', 'retractor_planning'}
require = driver.require


def lock_io():
    def hook(ev, args):
        if ev not in ('open', 'os.listdir', 'os.scandir', 'os.mkdir', 'os.remove',
                      'os.rename', 'os.rmdir', 'os.truncate', 'os.chdir'):
            return
        for item in args[:2 if ev == 'os.rename' else 1]:
            if not isinstance(item, (str, bytes, os.PathLike)):
                continue
            path = Path(os.path.abspath(os.fsdecode(item)))
            if {s.casefold() for s in path.parts} & {
                'h1_holdout', 'holdout_h1', 'h2_confirm', 'd_train', 'd_cal', 'd_val',
                'markerless_stage2_d2_v1', 'markerless_stage2_d2_preflight_v2',
            }:
                raise PermissionError('closed data path')
            write = (args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
                     if ev == 'open' else ev not in ('os.listdir', 'os.scandir', 'os.chdir'))
            if write and (path.is_relative_to(cfg.ROOT) or path.drive.lower() == 'f:'):
                if path.is_relative_to(OUT) and (ev == 'os.mkdir' or ev == 'open' and args[2] & os.O_EXCL):
                    continue
                raise PermissionError('write outside new diagnostic evidence')
    sys.addaudithook(hook)


def history():
    seal = cfg.OUT / 'delivery_manifest.json'
    assert cfg.sha(seal) == U2
    parent = cfg.verify_parents()
    pins = (cfg.read(cfg.parent.OUT / 'preflight.json')['frozen'] | parent['sha256']
            | cfg.read(cfg.parent.PROTO)['parent_sha256'] | cfg.read(seal)['sha256'])
    for folder, manifest in ((cfg.OUT, cfg.read(seal)), (cfg.parent.OUT, parent)):
        archived = {n for n in manifest['sha256'] if (cfg.ROOT / n).is_relative_to(folder)}
        archived.add((folder / 'delivery_manifest.json').relative_to(cfg.ROOT).as_posix())
        assert archived == {p.relative_to(cfg.ROOT).as_posix() for p in folder.rglob('*') if p.is_file()}
    for name, expected in pins.items():
        assert cfg.sha(cfg.ROOT / name) == expected, name
    git = lambda *args: subprocess.check_output(['git', '--no-optional-locks', *args], cwd=cfg.ROOT).decode()
    assert git('rev-parse', 'HEAD').strip() == HEAD
    dirty = git('status', '--short', '--untracked-files=no')
    assert dirty == cfg.read(seal)['initial_and_final_dirty']
    return dict(head=HEAD, dirty=dirty, verified_files=len(pins), u1_sha256=cfg.sha(cfg.PARENT),
                u2_sha256=cfg.sha(seal), v1_sha256=cfg.sha(cfg.parent.PROTO), v2_sha256=cfg.sha(cfg.PROTO))


def measurements(w):
    with w.truth.purpose('dataset_label'):
        t = w.truth.tissue_stats()
        return dict(max_strain=t['max_strain'], cut_line_tension=w.cut_line_tension(),
                    torn=t['torn'], torn_events=list(t['torn_events'] or []))


def spans(w):
    with w.truth.purpose('dataset_label'):
        n = w.truth.nodes()
    return {f'{a},{b}': 1000 * np.linalg.norm(n[ROWS, a] - n[ROWS, b], axis=1) for a, b in PAIRS}


def gaps(reference, w):
    result = {}
    for key, current in spans(w).items():
        d = reference[key] - current
        med = float(np.median(d))
        result[key] = dict(by_row_mm=d.tolist(), median_mm=med, mad_mm=float(np.median(np.abs(d - med))))
    return result


class ObservedStage(u1.Stage):
    """Keep original commands and settling ticks; observe each commanded arm separately."""
    active_arm = None
    pull_phase = None

    def call(self, name, *args):
        if name == 'tissueCreate':
            assert 'tear_ratio' not in args[0]
            assert args[0].get('guide_band_m') == self.sheet_cfg.get('guide_band_m')
            assert ('guide_band_m' in args[0]) == ('guide_band_m' in self.sheet_cfg)
        return super().call(name, *args)

    def retract(self, arm, step):
        if self.pull_phase is None:
            return super().retract(arm, step)
        row = dict(phase=self.pull_phase, arm=arm, command_mm=1000 * step, ticks=[],
                   target_before=self.target_of(arm), completed=False)
        self.diag['substeps'].append(row)
        self.active_arm = row
        try:
            row['completed'] = bool(super().retract(arm, step))
            return row['completed']
        finally:
            self.active_arm = None
            row.update(target_after=self.target_of(arm), **measurements(self))
            row['peak_step_strain'] = max((t['max_strain'] for t in row['ticks']), default=None)

    def steps(self, n):
        if self.active_arm is None:
            return super().steps(n)
        for _ in range(n):
            super().steps(1)
            with self.truth.purpose('dataset_label'):
                tissue = self.truth.tissue_stats()
            self.active_arm['ticks'].append(dict(tick=self.ticks, max_strain=tissue['max_strain'],
                                                torn=tissue['torn']))
            if tissue['torn']:
                self.diag['tear_tick'] = self.ticks
                self.probe_port.guard(recovering=True)
                raise AssertionError('frozen guard did not veto a torn constraint')


def ecm_readback(w, q):
    cfg_ecm = w.arm_cfg[w.view]
    s = w.sim
    M = np.asarray(s.getObjectMatrix(w.by[cfg_ecm['shaft_frame']], -1)).reshape(3, 4)
    xy = np.tan(np.deg2rad(q[:2]))
    axis = (np.array(cfg_ecm['axis_home']) + xy[0] * np.array(cfg_ecm['transverse_x'])
            + xy[1] * np.array(cfg_ecm['transverse_y']))
    axis /= np.linalg.norm(axis)
    tip = np.array(cfg_ecm['rcm_world']) - axis * (cfg_ecm['rcm_distance_home'] - (q[2] - cfg_ecm['insertion_home']))
    insert = s.getJointPosition(w.by[cfg_ecm['insertion_joint']])
    target = w.target_of(w.view)
    dp = float(np.linalg.norm(M[:, 3] - tip))
    da = float(np.linalg.norm(M[:, 2] - axis))
    return dict(target=target, insert_encoder_m=insert, shaft_position_error_m=dp, shaft_axis_error=da,
                consistent=bool(np.allclose(q, target, atol=1e-6, rtol=0) and abs(q[2]-insert) <= 1e-6
                                and dp <= 1e-7 and da <= 1e-6))


def check_leg(port, name, target, entrance, r):
    w = port.w
    q0 = w._tool_q(w.cutter)[0].copy()
    row = dict(name=name, from_q=w.target_of(w.view), to_q=target, cutter_q=q0.tolist(), passed=False)
    r['legs'].append(row)
    try:
        port.guard()
        require(port.closed() and (not entrance or port.stationary()), 'camera pose precondition')
        (port.protected_ecm if entrance else port.ecm)(target)
        port.guard()
    except ValueError as exc:
        raise driver.MotionVeto(str(exc)) from exc
    finally:
        rs = w.call('getRCMStats')
        row.update(rcm=rs, readback=ecm_readback(w, target), closed=port.closed(),
                   cutter_unchanged=bool(np.allclose(w._tool_q(w.cutter)[0], q0, atol=1e-6, rtol=0)))
    require(row['readback']['consistent'] and row['closed'] and row['cutter_unchanged']
            and all(v['failures'] == v['collision_blocks'] == 0 and v['max_drift_m'] <= .0005 for v in rs),
            'camera path readback veto')
    row['passed'] = True


def hd_exposure(port):
    w = port.w
    s = w.sim
    t0 = s.getSimulationTime()
    R, t = w.camera()
    assert port.stationary() and port.geometry()[1] == 0
    assert abs(s.getObjectFloatParam(w.cam, s.visionfloatparam_perspective_angle) - np.deg2rad(70)) < 1e-6
    assert list(s.getVisionSensorRes(w.cam)) == [640, 480]
    assert len(w.green) == 3 and all(u1.optics(s, w.by[g['alias']]) == g['after'] for g in w.green.values())
    with w.truth.purpose('dataset_label'):
        n = w.truth.nodes()
        Y = np.asarray(s.getObjectMatrix(w.by['psm2_dvrk_yaw_frame'], -1)).reshape(3, 4)
        jaw_rad = w.call('getWristState', w.index[w.cutter])['jaw']
    with np.load(audit.prior.CAD, allow_pickle=False) as cad:
        pin, v, side = audit.points(cad, cfg.read(cfg.ROOT / cfg.parent.FEAT)['features'])
        assert cad['420179_hinge_slope_m_per_rad'] == 0
    c, sn = np.cos(side * jaw_rad / 2), np.sin(side * jaw_rad / 2)
    jaw = (np.column_stack((c*v[:, 0]-sn*v[:, 1], sn*v[:, 0]+c*v[:, 1], v[:, 2])) + pin) @ Y[:, :3].T + Y[:, 3]
    material = n[np.ix_([0, 2, 4, 6, 8, 10], [1, 9, 14, 22])].reshape(-1, 3)
    try:
        s.setIntArray2Property(w.cam, 'resolution', [1280, 960])
        s.handleVisionSensor(w.cam)
        dep, shape = s.getVisionSensorDepth(w.cam, 1)
        assert list(shape) == [1280, 960]
        z = np.frombuffer(dep, '<f4').reshape(960, 1280)[::-1]
        assert np.isfinite(z).all()
    finally:
        s.setIntArray2Property(w.cam, 'resolution', [640, 480])
    assert t0 == s.getSimulationTime() and all(np.array_equal(a, b) for a, b in zip((R, t), w.camera()))
    port.guard()
    intr = np.array([1280, 960, 640 / np.tan(np.deg2rad(35)), w.far])
    views = [('384', 384, 1), ('512', 512, 1), ('384@2', 384, 2)]
    result = {}
    for fam, points, tol in (('material', material, .003), ('jaw', jaw, .0005)):
        crops = audit.prior.crop_stats((points - t) @ R, z, intr, tol, views, strict=(fam == 'material'))
        base = crops['384']
        result[fam] = dict(total=base['total'], on_sensor=base['on_sensor'], visible=base['visible'],
                           on_sensor_fraction=base['on_sensor']/base['total'], crops=crops)
    return dict(time=t0, ecm_q=w.target_of(w.view), depth_sha256=hashlib.sha256(dep).hexdigest(), **result)


def probe_a(w, r, geo):
    # Do not home the entire robot once tissue is grasped. Keep the ECM at its
    # measured home while loading; all three test legs start with a loaded sheet.
    require(w.check_roles()[0] and w.call('homeRCM') is True, 'home refused')
    w.steps(20)
    home = [0., 0., w.arm_cfg[w.view]['insertion_home']]
    for q in w.task['planning']['command_sequence_checked'][:2]:
        require(w.call('setRCMTarget', w.index[w.cutter], *q) is True, 'ready refused')
    w.steps(30)
    require(w.jaws_closed() and w.command(w.view, *home, 25), 'initial home readback refused')
    require(np.array_equal(w._tool_q(w.cutter)[0], geo['ready_q']), 'not at registered ready')
    baseline = w.fixture(geo)
    for arm in (w.primary, w.assist):
        ok, why = w.grasp(arm, w.grasp_points[arm])
        require(ok, why)
    for arm in (w.primary, w.assist):
        require(w.retract(arm, .0002), 'preload refused')
    w.steps(30)
    p = driver.OfflinePort(w, baseline, {'terminal_target_mm': 9})
    r['legs'] = []
    p.guard()
    require(ecm_readback(w, home)['consistent'] and np.array_equal(w._tool_q(w.cutter)[0], geo['ready_q']),
            'not at loaded ready / ECM home')
    check_leg(p, 'ready:home_to_corner', r['corner'], False, r)
    centres, k = p.geometry()
    require(k == 0, 'damaged at load')
    q = p.solve(centres[0] - .005*w.v)
    p.tool(q, True)
    p.report['entrance_q'] = r['entrance_q'] = q.tolist()
    r['exposure'] = hd_exposure(p)
    check_leg(p, 'entrance:corner_to_review', u1.REVIEW, True, r)
    check_leg(p, 'entrance:review_to_corner', r['corner'], True, r)
    require(p.stationary() and p.closures == 0 and p.geometry()[1] == 0, 'not loaded at finish')


class ProbeFinished(Exception):
    """Stop the frozen generative loop at the final measured entrance; do not park."""


class RelaxPort(driver.OfflinePort):
    def pull(self, step, n):
        w = self.w
        assert self.closures == 2 and self.stationary() and self.geometry()[1] == 5
        if step < 0:
            self.guard()
            with w.truth.purpose('dataset_label'):
                nodes = w.truth.nodes()
                edges = np.asarray(w.call('tissueConstraints'), dtype='<i8')
            w.diag['pre_injection'] = dict(closures=2, prefix_mm=5, closed=self.closed(), ecm_q=w.target_of(w.view),
                nodes_sha256=hashlib.sha256(nodes.astype('<f8').tobytes()).hexdigest(),
                edges_sha256=hashlib.sha256(edges.tobytes()).hexdigest(), **measurements(w))
            assert np.allclose(w.target_of(w.view), u1.WORK, rtol=0, atol=1e-6)
            n = MODES[w.diag['mode']][1]
        else:
            assert abs(step/n) <= .00015 + 1e-15
        w.pull_phase = 'injection' if step < 0 else 'recovery'
        w.probe_port = self
        try:
            return super().pull(step, n)
        finally:
            w.pull_phase = None


def probe_b(w, r, ep6):
    amplitude, _ = MODES[r['mode']]
    stages = [-amplitude/1000, -.9, -.3, 0.]
    e = dict(ep6, guide_band_m=r['guide_band_m'], ecm_work_ep=u1.WORK, terminal_target_mm=9,
             planned_prefixes=[3, 5], advance_jitter_mm=ep6['advance_jitter_mm'][:2], relax_stages_mm=stages,
             bias_views=[], parallax_q=None)
    reference = {}
    r.update(substeps=[], stops=[], shutters=[])

    def observe(p, folder, rec, role, recovering=False):
        p.guard(recovering=recovering)
        k = p.geometry()[1]
        r['shutters'].append(dict(role=role, tick=w.ticks, closures=p.closures, prefix_mm=k,
                                  closed=p.closed(), at_entrance=p.stationary(), ecm_q=w.target_of(w.view)))
        if role != 'work_open':
            require(p.stationary(), 'not at closed entrance')
        if role == 'loaded_ref':
            require(k == p.closures == 0, 'invalid loaded reference')
            reference.update(spans(w))
            r['loaded_reference_chords_mm'] = {name: x.tolist() for name, x in reference.items()}
        if role != 'relax_hold':
            return
        offset = stages[len(r['stops'])]
        travel = {a: 1000*(x[0]-.0002) for a, x in p.travel.items()}
        assert k == 5 and all(abs(x-offset) < 1e-8 for x in travel.values())
        row = dict(per_arm_offset_mm=travel, planned_offset_mm=offset, prefix_mm=k, **measurements(w),
                   gaps=gaps(reference, w))
        r['stops'].append(row)
        if offset == 0:
            r['final_guard'] = bool(p.guard())
            r['final_gaps_within_0p12'] = all(abs(x['median_mm']) <= .12 for x in row['gaps'].values())
            raise ProbeFinished

    # The only replacements are the label shutter (no disk/image IO) and
    # injection subdivision. Use v2's own loading, IK, jaw and review sequence.
    w.diag = r
    with patch.object(driver, 'OfflinePort', RelaxPort), patch.object(driver, 'shutter', observe):
        try:
            driver.collect(w, e, None, {})
        except ProbeFinished:
            return
    raise AssertionError('did not observe final recovery hold')


def pid_list():
    data = subprocess.check_output(['tasklist', '/FI', 'IMAGENAME eq coppeliaSim.exe', '/FO', 'CSV', '/NH'])
    return [int(row[1]) for row in csv.reader(data.decode(errors='replace').splitlines())
            if row and row[0].lower() == 'coppeliasim.exe']


def worker(job, port_id, source_hash):
    lock_io()
    assert cfg.sha(SOURCE) == source_hash and port_id in PORTS
    plan = cfg.read(OUT / 'plan.json')
    assert job in plan['jobs']
    task = cfg.read(cfg.ROOT / 'config/task/cut_task.json')
    task['sheet'] = u1.staging.sheet(job['guide_band_m'])
    task['perception'].update(markers=False, mode='off', exclude_tcp_marker=True, material_pattern=False)
    model = u1.CutterFK(**{k: np.array(v) if isinstance(v, list) else v
                           for k, v in cfg.read(cfg.ROOT / cfg.parent.FK)['calibration'].items()})
    r = dict(job, port=port_id, ws_port=port_id+20, start_s=time.time(), outcome='infrastructure_error')
    proc = client = sim = w = None
    with TemporaryDirectory(prefix=f"s2diag_{port_id}_") as tmp:
        a = SimpleNamespace(host='127.0.0.1', port=port_id, timeout=90., stage_dir=Path(tmp),
            scene=cfg.ROOT / cfg.parent.SCENE, trace=False, printed=False, model=model, scenario='nominal',
            occlusion_probe=None)
        with (Path(tmp) / 'sim.log').open('xb') as log:
            try:
                assert not any(u1.port_open(p) for p in (port_id, port_id+20))
                proc = subprocess.Popen([str(u1.SIM_EXE), '-h', f'-GzmqRemoteApi.rpcPort={port_id}',
                    f'-GwsRemoteApi.port={port_id+20}'], stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX=f'_s2diag_{port_id}'))
                r['pid'] = proc.pid
                deadline = time.monotonic() + a.timeout
                while not u1.port_open(port_id):
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise TimeoutError('dedicated simulator startup')
                    time.sleep(.25)
                client, sim = u1.connect(a)
                w = ObservedStage(client, sim, a, task, mode='full')
                src = sim.getStringProperty(w.ctrl, 'code').replace('\r\n', '\n')
                assert w.truth.strict and not w.markers and not w.vision and w.perc_mode == 'off'
                assert w.controller_sha256 == plan['stage_sha256'] == u1.digest(src.encode())
                assert 'tear_ratio=spec.tear_ratio or 1.5,' in src and 'if L>T.p.tear_ratio*s.rest then' in src
                if r['probe'] == 'A':
                    probe_a(w, r, cfg.read(cfg.PROTO)['fixture'])
                else:
                    probe_b(w, r, plan['ep6'])
                r['outcome'] = ('gap_failure' if r.get('final_gaps_within_0p12') is False else 'complete')
            except driver.MotionVeto as exc:
                r.update(outcome='physical_veto', error=str(exc))
            except Exception:
                r['error'] = traceback.format_exc()
            finally:
                try:
                    if w is not None:
                        w.hold()
                        r.update(stop_tick=w.ticks, stage_sha256=w.controller_sha256, rcm=w.call('getRCMStats'))
                        if w.sheet_origin is not None:
                            r['final_model'] = measurements(w)
                        tagged = w.truth.reads_by_purpose
                        total = sum(w.truth.reads.values())
                        allowed = sum(sum(v.values()) for k, v in tagged.items() if k in PURPOSES)
                        r.update(truth=tagged, truth_strict=w.truth.strict, unauthorized_truth_reads=total-allowed)
                    if client is not None:
                        u1.stop_simulation(client, sim)
                except Exception:
                    r.update(outcome='infrastructure_error', cleanup_error=traceback.format_exc())
                finally:
                    try:
                        if client is not None:
                            client.socket.close(linger=0)
                            client.context.term()
                    finally:
                        if proc is not None:
                            if proc.poll() is None:
                                proc.terminate()
                            try:
                                proc.wait(12)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                            proc.stdin.close()
        if r['outcome'] == 'infrastructure_error':
            r['sim_log_tail'] = (Path(tmp)/'sim.log').read_bytes()[-2500:].decode(errors='replace')
    r.update(exited=proc is not None and proc.poll() is not None, end_s=time.time(),
             ports_free=not any(u1.port_open(p) for p in (port_id, port_id+20)))
    dest = OUT / (r['id'] + '.json')
    cfg.put(dest, r)
    return dict(id=r['id'], sha256=cfg.sha(dest), outcome=r['outcome'], error=r.get('error'),
                clean=r['exited'] and r['ports_free'] and r.get('unauthorized_truth_reads') == 0)


def main():
    lock_io()
    before = history()
    assert not OUT.exists() and not pid_list() and cfg.sha(audit.prior.CAD) == audit.prior.CAD_SHA
    assert not any(u1.port_open(p) for k in PORTS for p in (k, k+20))
    ep6 = cfg.read(cfg.OUT/'D2_preflight/ep00006.json')
    bjobs = [dict(probe='B', id=f'B_{j}_{mode}', guide_band_m=g, mode=mode)
             for mode in MODES for j, g in enumerate(cfg.BANDS)]
    ajobs = [dict(probe='A', id=f'A_{j:02}', guide_band_m=.0001, corner=list(q))
             for j, q in enumerate(product((-2., *MAXIMA), PITCH, INSERT))]
    jobs = bjobs + ajobs
    plan = dict(scope='Offline diagnostic only; no protocol change, data dispatch, training or control.',
        source_sha256=cfg.sha(SOURCE), before=before, ep6=ep6['episode'], stage_sha256=ep6['stage_sha256'],
        cad_sha256=audit.prior.CAD_SHA, jobs=jobs, ports=PORTS, jaw_and_shaft_readback='Frozen native convergence bounds; target atol=1e-6.',
        A='Fresh loaded scene per unique vertex; identical negative-yaw vertices shared across boxes. Home to corner at ready; corner-review-corner at closed entrance. All 3 legs, zero raw collision/failure counters on all arms and max drift <=0.0005 m. Rank discrete candidate maxima only. Unreached legs are untested.',
        optics='HD only; native raw depth before crop. 24 material stations (<3 mm), 32 jaw features (<=0.5 mm). Signed visible-only margins; no image saved.',
        B='V2 ep6 first two advances at fixed WORK; require actual prefix 5 after two closures. Record every arm command and tick strain. On first torn tick invoke frozen guard and issue no further command. Compare four-row medians relative to uncut loaded WORK reference, unscaled MAD. Stops at -0.9, -0.3, 0 mm for both amplitudes. Final normal guard plus all three |median gaps|<=0.12 mm.',
        tear='No override: frozen default length/rest ratio 1.5; event strain is length/rest-1 (threshold 0.50, not 0.75).',
        model_units='PBD strains are model quantities; 3D chord differences are geometric mm, not force.')
    OUT.mkdir(exist_ok=False)
    cfg.put(OUT/'plan.json', plan)
    start = time.monotonic()
    todo = iter(jobs)
    records = {}
    halt = None
    with ProcessPoolExecutor(max_workers=4) as pool:
        active = {}
        def submit(slot):
            job = next(todo, None)
            if job is not None:
                active[pool.submit(worker, job, slot, plan['source_sha256'])] = (slot, job['id'])
        for slot in PORTS:
            submit(slot)
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            free = []
            for fut in done:
                slot, key = active.pop(fut)
                try:
                    result = fut.result()
                    assert result['id'] == key
                    records[key] = result['sha256']
                    if not result['clean'] or result['outcome'] == 'infrastructure_error':
                        halt = halt or key
                    print(key, result['outcome'], result['error'] or '', flush=True)
                except Exception:
                    halt = halt or key
                    print(key, traceback.format_exc(), flush=True)
                free.append(slot)
            if not halt:
                for slot in free:
                    submit(slot)

    rows = {}
    for key, digest in records.items():
        path = OUT / (key+'.json')
        assert cfg.sha(path) == digest
        rows[key] = cfg.read(path)
    boxes = []
    for yaw in MAXIMA:
        corners = [r for r in rows.values() if r['probe'] == 'A' and r['corner'][0] in (-2., yaw)]
        corners.sort(key=lambda r: r['corner'])
        ok = sum(r['outcome'] == 'complete' and len(r['legs']) == 3 and all(x['passed'] for x in r['legs']) for r in corners)
        boxes.append(dict(yaw_max=yaw, tested=len(corners), passed_vertices=ok, passes=ok == 8,
                          vertex_ids=[r['id'] for r in corners]))
    after = history()
    assert before == after and cfg.sha(SOURCE) == plan['source_sha256']
    pids = pid_list()
    free = {str(p): not u1.port_open(p) for k in PORTS for p in (k, k+20)}
    b = [rows[j['id']] for j in bjobs if j['id'] in rows]
    peak = max((sum(s['start_s'] <= r['start_s'] < s['end_s'] for s in b) for r in b), default=0)
    verified = (not halt and len(rows) == len(jobs) and not pids and all(free.values()) and
                peak == 4 and all(r['exited'] and r['ports_free'] and r['unauthorized_truth_reads'] == 0 for r in rows.values()))
    report = dict(scope=plan['scope'], plan_sha256=cfg.sha(OUT/'plan.json'), script_sha256=cfg.sha(SOURCE),
        case_sha256=records, history_before=before, history_after=after, integrity_complete=bool(verified),
        halt=halt, stage_sha256=plan['stage_sha256'], tear=plan['tear'], boxes=boxes,
        largest_tested_passing_yaw_max=next((x['yaw_max'] for x in boxes if x['passes']), None),
        vertices=[rows[j['id']] for j in ajobs if j['id'] in rows], relaxation_matrix=b,
        unauthorized_truth_reads=sum(r.get('unauthorized_truth_reads', 0) for r in rows.values()),
        simulator_pids_after=pids, ports_free=all(free.values()), port_readbacks=free, peak_B_workers=peak,
        elapsed_s=time.monotonic()-start, full_batch_dispatched=False, next_protocol_registered=False)
    dest = OUT / 'bounds_diag.json'
    cfg.put(dest, report)
    cfg.put(OUT/'receipt.json', dict(bounds_diag_sha256=cfg.sha(dest), source_sha256=cfg.sha(SOURCE)))
    print('diagnostic', report['integrity_complete'], 'boxes', boxes, 'sha256', cfg.sha(dest), flush=True)
    return verified


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
