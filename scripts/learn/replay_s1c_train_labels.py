"""Add training-only shaft/pitch labels via exact same-seed replays; never replace original frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import markerless_stage1_capture as capture
import markerless_stage1_data as data
from cache_s1b_v2 import DIAG, DIAG_SHA, write
from throughput_probe import port_open

OUT = data.ROOT.parent/'s1c_replay_v1'
PORTS = (24852,24853)


class LabelWorld(capture.CaptureWorld):
    def _perception_tick(self):
        super()._perception_tick()
        # The replay's original NPZ is compared independently with the archived capture.
        with self.truth.purpose('dataset_label'):
            shaft = self.by['psm2_tool_main_respondable_visual']
            if len(self.frames)==1:
                v,f = self.sim.getShapeMesh(shaft)[:2]
                with (self.out/'shaft_mesh.npz').open('xb') as file:
                    np.savez(file,v=np.asarray(v).reshape(-1,3),f=np.asarray(f,dtype=int).reshape(-1,3))
            def mat(handle):
                return np.array(self.sim.getObjectMatrix(handle,-1)).reshape(3,4)
            with (self.out/('label_'+self.frames[-1]['name'])).open('xb') as file:
                np.savez(file,label_pitch=mat(self.by['psm2_dvrk_pitch_frame']),label_shaft=mat(shaft))


def lane(jobs):
    for ep,manifest,job in jobs:
        with patch.object(capture,'CaptureWorld',LabelWorld):
            rec = capture.run_job(job)
        if (any(rec[k] for k in ('error','startup_error','cleanup_error','perception_errors'))
                or not rec['simulator_exited'] or not rec['port_free'] or rec['final_state']!=ep['state']
                or len(rec['frames'])!=len(ep['frames']) or rec['reference_frame']!=manifest['reference_frame']):
            raise RuntimeError(f"unqualified replay {ep['index']}: {job['manifest']}")
        labels = []
        for old,new in zip(ep['frames'],rec['frames'],strict=True):
            if (old['name'],old['sha256'])!=(new['name'],new['sha256']):
                raise ValueError(f"replay frame mismatch {ep['index']} {old['name']}")
            label = job['out']/('label_'+new['name'])
            labels.append(dict(name=label.name,sha256=data.sha(label),frame_sha256=old['sha256']))
        write(OUT/f"ep{ep['index']:05d}_verified.json",dict(index=ep['index'],frames=labels,
              replay_sha256=data.sha(job['manifest']),mesh_sha256=data.sha(job['out']/'shaft_mesh.npz')))
        print(f"verified D_train/{ep['index']}, {len(labels)} identical frames",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',default='D_train')
    if p.parse_args().split!='D_train':
        p.error('label replay only supports D_train')
    data.checked(DIAG,DIAG_SHA)
    eps = data.split_manifest('D_train')
    chosen = [e for g in (.0001,.0005,.0015,None) for e in [x for x in eps if x['guide_band_m']==g][:4]]
    external = eps[0]['folder'].parents[2]/'_s1c_replay_v1'
    proto = data.load_registered_protocol()
    cfg = json.loads((data.REPO/proto['references']['base_config']).read_bytes())
    stage = Path(tempfile.gettempdir()).resolve()
    if OUT.exists() or external.exists() or not str(stage).isascii() or any(port_open(p) for p in PORTS):
        raise ValueError('need fresh paths and two idle dedicated ports')
    OUT.mkdir()
    external.mkdir()
    write(OUT/'registration.json',dict(split='D_train',indices=[e['index'] for e in chosen],
          diagnostic_sha256=DIAG_SHA,source_sha256=data.sha(__file__),capture_sha256=data.sha(capture.__file__),
          gate='Every original frame SHA256, terminal state, loaded reference, cleanup must agree; no replacement.'))
    lanes = [[],[]]
    for i,ep in enumerate(chosen):
        name = f"ep{ep['index']:05d}"
        manifest = json.loads((data.ROOT/'D_train'/(name+'.json')).read_bytes())
        # Use the registered frame draws, not newly sampled noise.
        seeds = [{k:r[k] for k in ('sigma_m','rgbd_seed','fk_seed')} for r in ep['frames']]
        job = dict(episode={**manifest['episode'],'frame_seeds':seeds},cfg=cfg,port=PORTS[i%2],
                   scene=data.REPO/proto['references']['scene'],out=external/name,review=external/'unused',
                   save_reviews=False,stage_root=stage,log=external/(name+'.log'),manifest=OUT/(name+'.json'))
        lanes[i%2].append((ep,manifest,job))
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(lane,lanes))
    if any(port_open(p) for p in PORTS):
        raise RuntimeError('replay ports not free')
    write(OUT/'replay.json',dict(registration_sha256=data.sha(OUT/'registration.json'),ports_free=True,
          verified={str(e['index']):data.sha(OUT/f"ep{e['index']:05d}_verified.json") for e in chosen}))


if __name__=='__main__':
    main()
