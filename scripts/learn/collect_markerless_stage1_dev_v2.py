"""Collect the registered 400-episode development set without overwriting Pilot or opening H1."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

import collect_markerless_stage1 as pilot
import probe_markerless_retractor_markers as probe
from markerless_stage1_capture import run_job
from render_twin_unprinted import (
    GUIDE_STRATA, PROTOCOL_PATH, REPO, build_split_plan, load_registered_protocol, sample_episode,
)
from throughput_probe import port_open, write_json

ROOT = pilot.REPORT_ROOT/'development_v2'
RAW_VERSION = 'markerless_v2'
OPTICS_DECISION = probe.OUT/'decision_v2.json'
OPTICS_SHA = '796b6da07d22d2a224ad036f4b79fdc3fc9064c6a5d3e3af7d4a03a93405f590'
PILOT_AUDIT = pilot.REPORT_ROOT/'pilot_v1/audit_v2.json'
SPLITS = tuple(pilot.DEV_COUNTS)
require, digest = probe.require, probe.digest


def verify_prerequisites():
    proto = load_registered_protocol()
    pilot.verify_g0(proto)
    require(digest(PILOT_AUDIT)==probe.PILOT_AUDIT_SHA and json.loads(PILOT_AUDIT.read_bytes())['passed'],
            'Pilot v2 gate not qualified')
    require(digest(OPTICS_DECISION)==OPTICS_SHA,'unbound retractor-marker probe')
    decision = json.loads(OPTICS_DECISION.read_bytes())
    adopted = probe.OUT/'run.json'
    require(decision['passed'] and all(decision['gates'].values()) and
            decision['engine_sha256']==digest(REPO/'scripts/learn/markerless_stage1_capture.py') and
            decision['run_sha256']==digest(adopted),'marker-free capture differs from the qualified probe')
    return proto, adopted


def development_plan(proto, frame_seed_reserve):
    counts = {k:proto['splits_and_budget']['episode_counts'][k] for k in SPLITS}
    require(counts==pilot.DEV_COUNTS,'registered development counts changed')
    plan = build_split_plan({'splits_and_budget': {'episode_counts': counts}})
    seen = set()
    for split, strata in plan.items():
        require(all(strata.count(v)==counts[split]//len(GUIDE_STRATA) for v in GUIDE_STRATA),
                f'unbalanced development strata: {split}')
        for index in range(counts[split]):
            ep = sample_episode(split,index,proto=proto,split_plan=plan)
            require(ep['seed'] not in seen,'seed already present in another episode')
            seen.add(ep['seed'])
            depth = np.random.default_rng(ep['rgbd_seed'])
            fk = np.random.default_rng(ep['fk_seed'])
            sigma = float(depth.choice(pilot.SIGMAS))
            ep['frame_seeds'] = [
                dict(rgbd_seed=int(depth.integers(0,2**63)),sigma_m=sigma,fk_seed=int(fk.integers(0,2**63)))
                for _ in range(frame_seed_reserve)
            ]
            yield ep


def episode_config(ep):
    return {k:v for k,v in ep.items() if k!='frame_seeds'}


def raw_dir(storage, ep):
    return storage/ep['split']/f"ep{ep['index']:05d}"/RAW_VERSION


def job_error(result):
    for key in ('error','startup_error','cleanup_error'):
        if result[key] is not None:
            return result[key]
    if result['perception_errors']:
        return 'perception_error during capture'
    if not (result['simulator_exited'] and result['port_free'] and
            result['final_state'] in ('DONE','FAILED') and probe.optics_ok(result['retractor_marker_optics']) and
            len(result['frames'])==result['ticks']>0):
        return 'incomplete capture, optical readback, or cleanup'
    return None


def adopt(source, job):
    rec = json.loads(source.read_bytes())
    require(rec['episode']==episode_config(job['episode']) and job_error(rec) is None,'probe episode not adoptable')
    require(all(all(frame[k]==seed[k] for k in seed) for frame,seed in
                zip(rec['frames'],job['episode']['frame_seeds'])),'probe sensor draws differ')
    original = Path(rec['out'])
    target = job['out']
    target.mkdir(parents=True,exist_ok=False)
    for frame in rec['frames']:
        src, dst = original/frame['name'],target/frame['name']
        require(not dst.exists() and digest(src)==frame['sha256'],'changed probe frame')
        shutil.copyfile(src,dst)
        require(digest(dst)==frame['sha256'],'copied probe frame differs')
    rec.update(out=target.as_posix(),manifest=job['manifest'].as_posix(),adopted_from=source.as_posix(),
               adopted_run_sha256=digest(source))
    write_json(job['manifest'],rec)
    return rec


def run(port, stage):
    proto, adoption = verify_prerequisites()
    storage = Path(proto['splits_and_budget']['storage']['root'])
    free = shutil.disk_usage(storage).free
    require(free>=80*10**9,'insufficient space for the registered storage estimate')
    require(stage.is_dir() and str(stage).isascii(),'absolute ASCII staging parent required')
    ports = tuple(port+i for i in range(4))
    require(1024<=port<=65532 and not any(port_open(p) for p in ports),'need four consecutive idle ports')
    external = storage/'_development_v2'
    require(not ROOT.exists() and not external.exists(),'refusing to overwrite any development batch')
    cfg = json.loads((REPO/proto['references']['base_config']).read_bytes())
    scene = REPO/proto['references']['scene']
    episodes = tuple(development_plan(proto,4*cfg['budgets']['total_ticks']+16))
    names = [f"{e['split']}/ep{e['index']:05d}.json" for e in episodes]
    require(not any(raw_dir(storage,e).exists() for e in episodes),'development frame folder already exists')
    sources = tuple(dict.fromkeys((
        *json.loads((pilot.REPORT_ROOT/'pilot_v1/registration.json').read_bytes())['source_sha256'],
        'scripts/learn/audit_markerless_stage1_pilot_v2.py',
        'scripts/learn/probe_markerless_retractor_markers.py',
        'scripts/learn/score_markerless_retractor_probe_v2.py',
        'scripts/learn/collect_markerless_stage1_dev_v2.py',
        'scripts/learn/audit_markerless_stage1_dev_v2.py',
    )))
    source_hashes = {p:digest(REPO/p) for p in sources}
    ROOT.mkdir(exist_ok=False)
    external.mkdir(exist_ok=False)
    for split in SPLITS:
        (ROOT/split).mkdir()
        (external/split).mkdir()
    registered = ROOT/'registration.json'
    write_json(registered,dict(
        protocol=proto['id'],protocol_sha256=digest(PROTOCOL_PATH),protocol_references=proto['references'],
        g0_sha256=pilot.G0_SHA256,pilot_audit_sha256=probe.PILOT_AUDIT_SHA,retractor_probe_sha256=OPTICS_SHA,
        source_sha256=source_hashes,storage=storage.as_posix(),raw_version=RAW_VERSION,
        free_bytes_at_start=free,ports=ports,workers=4,split_counts=pilot.DEV_COUNTS,
        adopted_run_sha256=digest(adoption),adopted_manifest=names[0],
        episodes=[dict(manifest=n,episode=episode_config(e)) for n,e in zip(names,episodes)],
        integrity_rule='Keep DONE and FAILED. No resampling. Stop dispatching on infrastructure, perception, '
                       'or cleanup error. No H1 seed or path is resolved. All NPZ labels are never model inputs. '
                       'Only this manifest version identifies the marker-free frame payloads.',
    ))
    root_sha = digest(registered)
    outcomes = {}
    halt = None
    launched = set()
    started = time.monotonic()

    def build(i,p):
        ep = episodes[i]
        dst = raw_dir(storage,ep)
        return dict(episode=ep,out=dst,review=external/ep['split']/dst.parent.name,
                    stage_root=stage,port=p,log=(external/names[i]).with_suffix('.sim.log'),
                    cfg=cfg,scene=scene,manifest=ROOT/names[i],save_reviews=False)

    def note(i, rec, err):
        path = ROOT/names[i]
        outcomes[names[i]] = dict(state=rec.get('final_state'),error=err,port=rec.get('port'),
                                  frames=len(rec.get('frames',[])),bytes=sum(f['bytes'] for f in rec.get('frames',[])),
                                  port_free=rec.get('port_free'),manifest_sha256=digest(path) if path.is_file() else None)
        write_json(ROOT/'progress.json',dict(registration_sha256=root_sha,finished=len(outcomes),total=len(names),
                                             outcomes=outcomes,halt=halt,wall_s=time.monotonic()-started))
        print(f"{len(outcomes)}/{len(names)} {names[i]} {rec.get('final_state')} {err or ''}",flush=True)

    seed = adopt(adoption,build(0,ports[0]))
    note(0,seed,None)
    waiting = iter(range(1,len(episodes)))
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        tasks = {}

        def send(p):
            i = next(waiting,None)
            if i is not None:
                tasks[pool.submit(run_job,build(i,p))] = (i,p)
                launched.add(i)

        for p in ports:
            send(p)
        while tasks:
            complete,_ = wait(tasks,return_when=FIRST_COMPLETED)
            freed = []
            for f in sorted(complete,key=lambda x:tasks[x][0]):
                i,p = tasks.pop(f)
                freed.append(p)
                try:
                    rec = f.result()
                    error = job_error(rec)
                except Exception as exc:
                    rec,error = {},f'{type(exc).__name__}: {exc}'
                if error and not halt:
                    halt = f'{names[i]}: {error}'
                note(i,rec,error)
            if halt is None:
                for p in freed:
                    send(p)
    ports_free = not any(port_open(p) for p in ports)
    result = dict(registration_sha256=root_sha,adopted=1,dispatched=len(launched),outcomes=outcomes,halt=halt,
                  not_attempted=[n for i,n in enumerate(names) if i!=0 and i not in launched],
                  ports_free=ports_free,wall_s=time.monotonic()-started,
                  capture_complete=halt is None and ports_free and len(outcomes)==len(names))
    write_json(ROOT/'capture.json',result)
    return int(not result['capture_complete'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('development',*SPLITS,'H1_holdout'),default='development')
    p.add_argument('--collect',action='store_true',help='start the complete registered development set')
    p.add_argument('--port',type=int,default=24830)
    p.add_argument('--stage-dir',type=Path,default=Path(tempfile.gettempdir()))
    a = p.parse_args()
    if a.split=='H1_holdout':
        p.error('H1_holdout is hard-locked; no paths, seeds or data resolved')
    if a.split!='development' or not a.collect:
        p.error('only the full registered --collect development batch is supported')
    return run(a.port,a.stage_dir.resolve())


if __name__=='__main__':
    raise SystemExit(main())
