"""Full integrity audit of the immutable development_v2 manifest; no holdout access."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import re
import time

import numpy as np

import audit_markerless_stage1_pilot_v2 as pilot_audit
import collect_markerless_stage1_dev_v2 as dev
from render_twin_unprinted import GUIDE_STRATA, PROTOCOL_PATH, REPO
from throughput_probe import port_open, write_json

digest, require = dev.digest, dev.require


def audit_episode(job):
    entry, observed, seeds, storage, allowed_ports, adopted_sha = job
    name = entry['manifest']
    result = dict(manifest=name,episode=entry['episode'],error=None)
    try:
        require(observed is not None,'episode not attempted')
        require(observed['error'] is None,observed['error'])
        manifest = dev.ROOT/name
        require(digest(manifest)==observed['manifest_sha256'],'unbound episode manifest')
        rec = json.loads(manifest.read_bytes())
        episode = rec['episode']
        require(episode==entry['episode'] and episode['split'] in dev.SPLITS,'wrong split, seed or stratum')
        require(dev.job_error(rec) is None and rec['final_state']==observed['state'],'invalid episode/cleanup state')
        if name=='D_train/ep00000.json':
            require(rec['adopted_run_sha256']==adopted_sha,'unbound adopted frame source')
        else:
            require(rec['port'] in allowed_ports and not rec['reviews'],'invalid production port or review path')
        root = dev.raw_dir(storage,episode)
        require(Path(rec['out']).resolve()==root.resolve(),'frame path does not match versioned split')
        frames = rec['frames']
        filenames = [f['name'] for f in frames]
        require(len(frames)==observed['frames'] and filenames==sorted(f.name for f in root.iterdir())
                and all(re.fullmatch(r'frame_\d{4}\.npz',f) for f in filenames),'invalid or incomplete frame set')
        require(rec['final_state']!='DONE' or rec['reference_frame'] in filenames,'DONE without loaded reference')
        require(len({row['name'] for row in frames})==len(frames),'duplicate exposures')
        sheet_frames = sum(r['has_sheet'] for r in frames)
        reads = rec['truth_reads_by_purpose'].get('dataset_label',{})
        require(reads.get('cut_front',0)==sheet_frames and reads.get('nodes',0)>=sheet_frames,
                'dataset_label reads do not account for the sheet frames')
        far_codes = set()
        rejected = 0
        backlash = []
        for i, row in enumerate(frames):
            require(i<len(seeds) and all(row[k]==v for k,v in seeds[i].items()),'unexpected stream corruption draw')
            path = root/row['name']
            require(path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],'changed raw data')
            with np.load(path,allow_pickle=False) as frame:
                n, maximums = pilot_audit.audit_depth(frame,row,far_codes,decode=True)
            rejected += n
            backlash.append(maximums)
        size = sum(f['bytes'] for f in frames)
        require(size==observed['bytes'],'manifest and capture byte counts differ')
        result.update(state=rec['final_state'],reason=rec['reason'],completion_issues=rec['completion_issues'],
                      frames=len(frames),bytes=size,missing_loaded_reference=rec['reference_frame'] is None,
                      far_codes=sorted(far_codes),far_pixels_rejected=rejected,
                      max_backlash_mm_deg_deg=np.max(backlash,axis=0).tolist(),
                      perception_errors=len(rec['perception_errors']),port_free=rec['port_free'])
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result


def main():
    root = dev.ROOT
    output = root/'audit_v2.json'
    require(not output.exists(),'refusing to rewrite a completed audit')
    proto, adoption = dev.verify_prerequisites()
    reg, capture_file = root/'registration.json',root/'capture.json'
    plan = json.loads(reg.read_bytes())
    capture = json.loads(capture_file.read_bytes())
    require(capture['registration_sha256']==digest(reg) and plan['protocol_sha256']==digest(PROTOCOL_PATH)
            and plan['protocol']==proto['id'] and plan['protocol_references']==proto['references']
            and plan['adopted_run_sha256']==digest(adoption) and plan['raw_version']==dev.RAW_VERSION,
            'registration/protocol mismatch')
    for relative, expected in plan['source_sha256'].items():
        require(digest(REPO/relative)==expected,f'collection source changed: {relative}')
    cfg = json.loads((REPO/proto['references']['base_config']).read_bytes())
    storage = Path(proto['splits_and_budget']['storage']['root'])
    require(storage.as_posix()==plan['storage'],'storage changed since registration')
    manifests, jobs = set(), []
    for ep, entry in zip(dev.development_plan(proto,4*cfg['budgets']['total_ticks']+16),
                         plan['episodes'],strict=True):
        name = f"{ep['split']}/ep{ep['index']:05d}.json"
        require(entry==dict(manifest=name,episode=dev.episode_config(ep)),'registered allocation differs')
        manifests.add(name)
        jobs.append((entry,capture['outcomes'].get(name),ep['frame_seeds'],storage,plan['ports'],digest(adoption)))
    require(set(capture['outcomes'])<=manifests,'unregistered episode in capture')
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(audit_episode,jobs,chunksize=2):
            results.append(row)
            if row['error'] or len(results)%40==0:
                print(f"audit {len(results)}/{len(jobs)} {row['manifest']} {row['error'] or ''}",flush=True)
    bins, states = {}, {}
    for split in dev.SPLITS:
        complete = [r for r in results if r['episode']['split']==split and r['error'] is None]
        bins[split] = {str(g):sum(r['episode']['guide_band_m']==g for r in complete) for g in GUIDE_STRATA}
        states[split] = dict(Counter(r['state'] for r in complete))
    far_codes = sorted({c for row in results for c in row.get('far_codes',[])})
    perrors = sum(r.get('perception_errors',0) for r in results)
    ports_free = capture['ports_free'] and not any(port_open(p) for p in plan['ports'])
    balanced = all(all(v==dev.pilot.DEV_COUNTS[k]//4 for v in counts.values()) for k,counts in bins.items())
    gates = dict(capture_complete=capture['capture_complete'],all_400_verified=len(results)==400 and
                 all(r['error'] is None for r in results),balanced_strata=balanced,zero_perception_errors=perrors==0,
                 port_cleanup=ports_free,one_far_code=far_codes==[0x3e9999df])
    decision = dict(registration_sha256=digest(reg),capture_sha256=digest(capture_file),gates=gates,
                    passed=all(gates.values()),strata=bins,states=states,perception_errors=perrors,
                    episodes=len(results),frames=sum(r.get('frames',0) for r in results),
                    bytes=sum(r.get('bytes',0) for r in results),far_codes=[hex(c) for c in far_codes],
                    capture_wall_s=capture['wall_s'],audit_wall_s=time.monotonic()-started,rows=results)
    write_json(output,decision)
    print(json.dumps({k:v for k,v in decision.items() if k!='rows'},indent=2))
    return int(not decision['passed'])


if __name__=='__main__':
    raise SystemExit(main())
