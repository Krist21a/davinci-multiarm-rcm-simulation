"""Run only the four-stratum Stage 1 development pilot. H1 is hard-locked."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

import verify_markerless_g0_v2 as g0
from markerless_stage1_capture import run_job
from render_twin_unprinted import (
    GUIDE_STRATA, PROTOCOL_PATH, REPO, build_split_plan, load_registered_protocol, sample_episode,
)
from throughput_probe import port_open, sha256, write_json

REPORT_ROOT = REPO/'validation/task/markerless_stage1_v1'
G0_FILE = REPORT_ROOT/'g0_trace_identity_v2.json'
G0_SHA256 = '3bb0139b541408208b0303e3d4e04216d7405fa4f8457e721357aa71479d0d48'
DEV_COUNTS = {'D_train':320,'D_cal':40,'D_val':40}
SIGMAS = (0.,.0005,.001)


def verify_g0(proto):
    if sha256(G0_FILE) != G0_SHA256:
        raise ValueError('G0 v2 evidence hash mismatch')
    d = json.loads(G0_FILE.read_bytes())
    missing = not (d['protocol_id']==proto['id'] and d['gate']=='G0_trace_identity'
                   and d['verifier']=='verify_markerless_g0_v2'
                   and d['protocol_sha256']==sha256(PROTOCOL_PATH)
                   and d['verifier_sha256']==sha256(g0.__file__)
                   and d['render_twin_sha256']==sha256(Path(g0.render_unprinted_twin.__code__.co_filename))
                   and d['error'] is None and d['passed'] is True
                   and d['simulator_exited'] and d['port_free'])
    if missing or tuple(row['scenario'] for row in d['cases']) != g0.baseline.G0_SCENARIOS:
        raise ValueError('missing qualified G0 v2 runs')
    for row in d['cases']:
        trace = row['twin_trace']
        if (not g0.case_passes(row) or row['baseline_errors'] or row['twin_errors']
                or row['baseline_trace'] != trace or len(trace)!=row['twin_ticks']
                or [x['tick'] for x in trace]!=list(range(1,row['twin_ticks']+1))):
            raise ValueError(f"unqualified G0 pair: {row['scenario']}")


def pilot_plan(proto, n_frames):
    # Build only the three development splits; never resolve a holdout index or seed.
    counts = proto['splits_and_budget']['episode_counts']
    if {k:counts[k] for k in DEV_COUNTS} != DEV_COUNTS:
        raise ValueError('registered development split counts changed')
    plan = build_split_plan({'splits_and_budget': {'episode_counts': DEV_COUNTS}})
    for split, strata in plan.items():
        if any(strata.count(value)!=DEV_COUNTS[split]//4 for value in GUIDE_STRATA):
            raise ValueError(f'unbalanced guide strata: {split}')
    episodes = []
    for value in GUIDE_STRATA:
        index = plan['D_train'].index(value)
        ep = sample_episode('D_train',index,proto=proto,split_plan=plan)
        depth_rng = np.random.default_rng(ep['rgbd_seed'])
        fk_rng = np.random.default_rng(ep['fk_seed'])
        sigma = float(depth_rng.choice(SIGMAS))
        ep['frame_seeds'] = [dict(rgbd_seed=int(depth_rng.integers(0,2**63)), sigma_m=sigma,
                                  fk_seed=int(fk_rng.integers(0,2**63))) for _ in range(n_frames)]
        episodes.append(ep)
    return episodes


def run_pilot(base_port, stage_root):
    proto = load_registered_protocol()
    verify_g0(proto)
    storage = Path(proto['splits_and_budget']['storage']['root'])
    if not storage.is_absolute() or not storage.parent.is_dir():
        raise ValueError(f'registered external storage unavailable: {storage}')
    free_bytes = shutil.disk_usage(storage.parent).free
    if free_bytes < 80*10**9:
        raise ValueError('less than the registered 80 GB upper storage estimate available')
    if not stage_root.is_absolute() or not stage_root.is_dir() or not str(stage_root).isascii():
        raise ValueError('stage directory parent must exist and have an absolute ASCII path')
    if not 1024 <= base_port <= 65532 or any(port_open(base_port+i) for i in range(4)):
        raise ValueError('four consecutive idle ports required')

    cfg = json.loads((REPO/proto['references']['base_config']).read_bytes())
    scene = REPO/proto['references']['scene']
    # Seed reserve for nested observations; it does not affect simulator tick budgets.
    episodes = pilot_plan(proto,4*cfg['budgets']['total_ticks']+16)
    audit = REPORT_ROOT/'pilot_v1'
    review = storage/'_pilot_v1_review'
    jobs = []
    for i, ep in enumerate(episodes):
        tag = f"ep{ep['index']:05d}"
        jobs.append(dict(episode=ep, out=storage/'D_train'/tag, review=review/tag, stage_root=stage_root,
                         port=base_port+i, log=audit/'logs'/f'{tag}.sim.log', cfg=cfg,
                         scene=scene, manifest=audit/f'{tag}.json'))
    for path in [audit,review,*(j['out'] for j in jobs)]:
        if path.exists():
            raise FileExistsError(f'preserving existing capture: {path}')

    sources = (
        'scripts/learn/collect_markerless_stage1.py', 'scripts/learn/markerless_stage1_capture.py',
        'scripts/learn/audit_markerless_stage1_pilot.py', 'scripts/learn/verify_markerless_g0_v2.py',
        'scripts/learn/render_twin_unprinted.py', 'scripts/learn/collect.py', 'scripts/learn/throughput_probe.py',
        'scripts/task/sim_world.py', 'scripts/task/cut_fsm.py', 'scripts/task/ground_truth.py',
        'scripts/task/run_cut_task.py', 'scripts/build/simtools.py', 'config/endoscope/endoscope.json',
        'config/instruments/rcm_config.json', 'src/endoscope/rcm_controller.lua',
    )
    audit.mkdir(exist_ok=False)
    (audit/'logs').mkdir()
    review.mkdir(parents=True,exist_ok=False)
    registration = dict(
        protocol='markerless_stage1_v1', protocol_sha256=sha256(PROTOCOL_PATH), g0_v2_sha256=G0_SHA256,
        protocol_references=proto['references'], purpose='4 deterministic D_train pilot cells; no redraw',
        source_sha256={p:sha256(REPO/p) for p in sources}, data_root=storage.as_posix(),
        free_bytes_at_start=free_bytes, workers=4, split_counts=DEV_COUNTS, guide_strata=GUIDE_STRATA,
        selected=[dict(episode={k:v for k,v in j['episode'].items() if k!='frame_seeds'},port=j['port'],
                       manifest=j['manifest'].name) for j in jobs],
        streams=dict(
            raw='Same-exposure primary and HD RGB/depth, extrinsics and [W,H,f,far]; raw metric depth is immutable.',
            stream_rgbd='Offline registered depth corruption via make_stream_rgbd using manifest sigma/seed.',
            stream_rgb_fk='Stored backlash-corrupted pose and jaw; no clean priors in sensor input.',
        ),
        pilot_checks=('All four capture manifests; all frames frozen and same-pose; no render or cleanup error; '
                      'representative rendered sheet support and unchanged nearer foreground, registered stream '
                      'checks, and explicit review before scaling. DONE and FAILED are retained.'),
    )
    write_json(audit/'registration.json',registration)
    outcomes = {}
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        pending = {pool.submit(run_job,j):j for j in jobs}
        for future in as_completed(pending):
            job = pending[future]
            try:
                result = future.result()
                outcomes[job['manifest'].name] = dict(
                    manifest_sha256=sha256(job['manifest']), state=result['final_state'],
                    error=result['error'] or result['startup_error'] or result['cleanup_error']
                    or ('perception error' if result['perception_errors'] else None))
            except Exception as exc:
                outcomes[job['manifest'].name] = dict(error=f'{type(exc).__name__}: {exc}')
            print(job['manifest'].name,outcomes[job['manifest'].name],flush=True)
    wall = time.monotonic()-started
    ports_free = all(not port_open(j['port']) for j in jobs)
    write_json(audit/'capture.json',dict(registration_sha256=sha256(audit/'registration.json'),outcomes=outcomes,
                                        wall_s=wall,ports_free=ports_free))
    return 0 if ports_free and all(x['error'] is None for x in outcomes.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',default='D_train',choices=[*DEV_COUNTS,'H1_holdout'])
    parser.add_argument('--pilot',action='store_true',help='collect the first registered D_train index in each stratum')
    parser.add_argument('--port',type=int,default=24820,help='base of four dedicated RPC ports')
    parser.add_argument('--stage-dir',type=Path,default=Path(tempfile.gettempdir()))
    args = parser.parse_args()
    if args.split=='H1_holdout':
        parser.error('H1_holdout is hard-locked; no holdout collection or seed resolution')
    if args.split!='D_train' or not args.pilot:
        parser.error('only the four-cell --pilot in D_train is enabled before review')
    return run_pilot(args.port,args.stage_dir.resolve())


if __name__=='__main__':
    raise SystemExit(main())
