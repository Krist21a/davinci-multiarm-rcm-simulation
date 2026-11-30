"""Continue the interrupted development batch with its exact allocation; never read H1."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np

import audit_markerless_stage1_dev_v2 as auditor
import collect_markerless_stage1_dev_v2 as dev
from render_twin_unprinted import PROTOCOL_PATH, REPO
from throughput_probe import port_open, write_json

INTERRUPTED = dev.ROOT
OUT = INTERRUPTED.with_name('development_v2_continued')
RAW_VERSION = 'markerless_v2_continued'
OLD_REG = 'b5b9aefdc0859b721289d07459ec4634dd1472f0b2141edc02ad0ccceabba98b'
OLD_PROGRESS = '7de370ffb2846527583d9408c831929c4533931259e5a7716fe1dc3f704e0673'
OLD_DONE = '95ce4493eebeab2e4799584f4f86abf8331e07eb64fd7f5f9e3dc7b7b9d4c72e'
PARTIAL = (1,2,3,4)
audit_one = auditor.audit_episode
digest, check = dev.digest, dev.require


def run_one(job, interrupted_prefix):
    rec = dev.run_job(job)
    if interrupted_prefix and dev.job_error(rec) is None:
        path, expected_hash = interrupted_prefix
        first = rec['frames'][0]
        target = Path(rec['out'])/first['name']
        check(digest(path)==expected_hash and digest(target)==first['sha256'],'unbound continuation prefix')
        with np.load(path,allow_pickle=False) as a,np.load(target,allow_pickle=False) as b:
            check(a.files==b.files and all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files),
                  'continued episode does not match its existing first frame')
    return rec


def audit_one_continued(job):
    with patch.multiple(dev,ROOT=OUT,RAW_VERSION=RAW_VERSION):
        return audit_one(job)


def run(port, stage):
    proto, _ = dev.verify_prerequisites()
    old_reg = INTERRUPTED/'registration.json'
    old_progress = INTERRUPTED/'progress.json'
    old_done = INTERRUPTED/'D_train/ep00000.json'
    check((digest(old_reg),digest(old_progress),digest(old_done))==(OLD_REG,OLD_PROGRESS,OLD_DONE)
          and not (INTERRUPTED/'capture.json').exists(),'interrupted batch changed or is already complete')
    plan = json.loads(old_reg.read_bytes())
    progress = json.loads(old_progress.read_bytes())
    check(progress['finished']==1 and set(progress['outcomes'])=={'D_train/ep00000.json'},
          'more than one completed receipt in the interrupted batch')
    for rel,value in plan['source_sha256'].items():
        check(digest(REPO/rel)==value,f'historical collection source changed: {rel}')
    storage = Path(proto['splits_and_budget']['storage']['root'])
    meters = shutil.disk_usage(storage)
    ports = tuple(port+i for i in range(4))
    check(1024<=port<=65532 and not any(port_open(p) for p in (*ports,*plan['ports'])),'a dedicated port is busy')
    check(stage.is_dir() and str(stage).isascii(),'absolute ASCII staging parent required')
    check(meters.free>=80*10**9,'insufficient disk space')
    cfg = json.loads((REPO/proto['references']['base_config']).read_bytes())
    scene = REPO/proto['references']['scene']
    episodes = tuple(dev.development_plan(proto,4*cfg['budgets']['total_ticks']+16))
    names = [f"{ep['split']}/ep{ep['index']:05d}.json" for ep in episodes]
    check(plan['episodes']==[dict(manifest=n,episode=dev.episode_config(ep)) for n,ep in zip(names,episodes)],
          'continuation must reproduce the exact registered cohort')
    external = storage/'_development_v2_continued'
    check(not OUT.exists() and not external.exists(),'refusing to overwrite continuation evidence')
    check(not any((OUT/n).exists() for n in names),'continuation manifest exists')
    prefixes = {}
    old_log_root = storage/'_development_v2'
    for i in PARTIAL:
        previous = dev.raw_dir(storage,episodes[i])
        first = previous/'frame_0001.npz'
        check(not (INTERRUPTED/names[i]).exists() and list(previous.iterdir())==[first],
              'interrupted episode is no longer a single incomplete frame')
        with np.load(first,allow_pickle=False) as f:
            check(f['label_nodes'].size==f['label_tissue_alive'].size==0,'interrupted prefix was not pre-sheet')
        prefixes[i] = (first,digest(first))
    check(all(not dev.raw_dir(storage,episodes[i]).exists() for i in range(1,len(episodes)) if i not in PARTIAL),
          'unregistered raw output from another episode')

    OUT.mkdir(exist_ok=False)
    external.mkdir(exist_ok=False)
    for split in dev.SPLITS:
        (OUT/split).mkdir()
        (external/split).mkdir()
    sealed = OUT/'registration.json'
    plan.update(ports=ports,raw_version=RAW_VERSION,free_bytes_at_start=meters.free,
                interrupted_registration_sha256=OLD_REG,interrupted_progress_sha256=OLD_PROGRESS,
                interrupted_done_sha256=OLD_DONE,
                interruption=('Only a pre-sheet frame remained in four cells after the collector session disappeared. '
                              'Record and retain original artifacts. Re-execute those four exact seeds only as '
                              'infrastructure continuation with matching frame arrays, not as resampling.'),
                interrupted_prefixes={names[i]:dict(path=p.as_posix(),sha256=d,sim_log_sha256=
                    digest((old_log_root/names[i]).with_suffix('.sim.log'))) for i,(p,d) in prefixes.items()})
    plan['source_sha256'][Path(__file__).resolve().relative_to(REPO).as_posix()] = digest(Path(__file__))
    check(plan['protocol_sha256']==digest(PROTOCOL_PATH),'protocol changed')
    write_json(sealed,plan)
    reg_sha = digest(sealed)
    started = time.monotonic()
    outcomes, launched = {}, set()
    halt = None

    def build(i,p):
        ep = episodes[i]
        base = storage/ep['split']/Path(names[i]).stem
        target = base/RAW_VERSION
        return dict(episode=ep,out=target,review=external/ep['split']/base.name,stage_root=stage,port=p,
                    log=(external/names[i]).with_suffix('.sim.log'),cfg=cfg,scene=scene,
                    manifest=OUT/names[i],save_reviews=False)

    def receipt(i, rec, err):
        path = OUT/names[i]
        outcomes[names[i]] = dict(state=rec.get('final_state'),error=err,port=rec.get('port'),
                                  frames=len(rec.get('frames',[])),bytes=sum(f['bytes'] for f in rec.get('frames',[])),
                                  port_free=rec.get('port_free'),manifest_sha256=digest(path) if path.exists() else None)
        write_json(OUT/'progress.json',dict(registration_sha256=reg_sha,finished=len(outcomes),total=len(episodes),
                                           outcomes=outcomes,halt=halt,wall_s=time.monotonic()-started))
        print(f"{len(outcomes)}/{len(episodes)} {names[i]} {rec.get('final_state')} {err or ''}",flush=True)

    retained = json.loads(old_done.read_bytes())
    check(dev.job_error(retained) is None and retained['episode']==dev.episode_config(episodes[0]),
          'first complete episode cannot be reused')
    first_job = build(0,ports[0])
    target = first_job['out']
    target.mkdir(parents=True,exist_ok=False)
    for f in retained['frames']:
        from_path = Path(retained['out'])/f['name']
        check(digest(from_path)==f['sha256'],'changed complete episode')
        shutil.copyfile(from_path,target/f['name'])
        check(digest(target/f['name'])==f['sha256'],'complete episode copy differs')
    retained.update(out=target.as_posix(),manifest=first_job['manifest'].as_posix(),
                    previous_batch_manifest_sha256=OLD_DONE)
    write_json(first_job['manifest'],retained)
    receipt(0,retained,None)

    queue = iter(range(1,len(episodes)))
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        pending = {}

        def submit(p):
            i = next(queue,None)
            if i is not None:
                pending[pool.submit(run_one,build(i,p),prefixes.get(i))] = (i,p)
                launched.add(i)

        for p in ports:
            submit(p)
        while pending:
            completed,_ = wait(pending,return_when=FIRST_COMPLETED)
            freed = []
            for f in sorted(completed,key=lambda x:pending[x][0]):
                i,p = pending.pop(f)
                freed.append(p)
                try:
                    rec = f.result()
                    error = dev.job_error(rec)
                except Exception as exc:
                    rec,error = {},f'{type(exc).__name__}: {exc}'
                if error and not halt:
                    halt = f'{names[i]}: {error}'
                receipt(i,rec,error)
            if not halt:
                for p in freed:
                    submit(p)
    free_ports = not any(port_open(p) for p in ports)
    finished = halt is None and free_ports and len(outcomes)==len(episodes)
    write_json(OUT/'capture.json',dict(registration_sha256=reg_sha,adopted=1,dispatched=len(launched),outcomes=outcomes,
                                      halt=halt,not_attempted=[n for i,n in enumerate(names) if i and i not in launched],
                                      ports_free=free_ports,capture_complete=finished,wall_s=time.monotonic()-started))
    return int(not finished)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('development',*dev.SPLITS,'H1_holdout'),default='development')
    p.add_argument('--port',type=int,default=24840)
    p.add_argument('--stage-dir',type=Path,default=Path(tempfile.gettempdir()))
    p.add_argument('--audit-only',action='store_true')
    args = p.parse_args()
    if args.split!='development':
        p.error('only the registered development split is allowed; H1 remains hard-locked')
    if not args.audit_only:
        status = run(args.port,args.stage_dir.resolve())
        if status:
            return status
    with patch.multiple(dev,ROOT=OUT,RAW_VERSION=RAW_VERSION),patch.object(auditor,'audit_episode',audit_one_continued):
        return auditor.main()


if __name__=='__main__':
    raise SystemExit(main())
