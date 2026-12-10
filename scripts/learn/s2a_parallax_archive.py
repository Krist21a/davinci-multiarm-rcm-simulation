"""Additional descriptive native-HD view probe; no simulation, no qualification claim."""
from pathlib import Path

import numpy as np

import s2a_inventory as inv
import s2a_replay as replay
from s2a_timing import setup

RUNS={
    'm6_hinge_parallax_probe_v4_r2/occlusion_persistent':'edbdaaaec652bb3689cdb10854de955c9665a08245636c937431cf7e9f72a3f5',
    'm6_hinge_parallax_probe_v4_r2/occlusion_moving':'1405b72a482ce042c6719cca22292085f99bac26e2776922300c0592fa6b9c8f',
    'm6_hinge_parallax_probe_v5_1/live/occlusion_persistent':'2338a3db4b2fd0c6160d28895f26efe736dbed61f72ea7c48940c65b648c61c9'}


def bind():
    pinned={};plans=[]
    for path,h in RUNS.items():
        folder=inv.M6.parent/path;p=folder/'run.json'
        d=inv.read(inv.checked(p,h));pinned[p]=h
        assert d['closures']==2 and d['closed'] and d['probe']['edges_unchanged'] and d['probe']['cutter_stationary']
        for name,sha in (('uncut.json',d['uncut_sha256']),('final.json',d['final_sha256'])):
            pinned[folder/name]=sha
        pinned[folder.parent/'registration.json']=d['registration_sha256']
        order=['001_work']+[Path(m['file']).stem for m in d['probe']['steps']]
        seq=[]
        for n in order:
            cap=d['captures'][n];side=d['scoring_sidecars'][n]
            assert cap['closed'] and cap['closures']==(0 if n==order[0] else 2)
            for a in (cap,side):
                f=folder/a['file'];assert f.resolve().is_relative_to(folder)
                pinned[f]=a['sha256']
            seq.append(dict(frame=inv.key(folder/cap['file']),nodes=inv.key(folder/side['file']),
                            tick=cap['tick'],ecm=cap['ecm']))
        plans.append(dict(run=path,frames=seq,uncut=inv.key(folder/'uncut.json'),final=inv.key(folder/'final.json')))
    for p,h in pinned.items():
        inv.checked(p,h)
    inv.put(inv.OUT/'parallax_registration.json',dict(source_sha256=inv.sha(Path(__file__)),inputs={inv.key(p):h for p,h in pinned.items()},
        plan='Supplement after discovering primary review resolution is unsupported, before any predictions on these probes. Use all actual closed native-HD probe moves in both archived v4 cases and v5.1 extension, no best-view selection; report duplicate image hashes. Only transformed archived sensor fixtures, not native unmarked acquisitions. Consecutive changed-pose pairs, same structural edges; median of both finite, supported lengths or abstain. Evaluate HD RGB-D and RGB-only tissue shadow (no tool FK in this archive).',runs=plans))
    return plans


def main():
    inv.bind()
    plans=bind();models=setup()
    outputs=[];unique=set()
    for run in plans:
        prev=None;prev_pose=None;refs={};rows=[];pairs=[]
        for j,m in enumerate(run['frames']):
            e=np.array(inv.read(inv.ROOT/run['final' if j else 'uncut'])).reshape(-1,3)
            with np.load(inv.ROOT/m['nodes'],allow_pickle=False) as sc:
                nodes=sc['nodes_world']
                assert int(sc['tick'])==m['tick'] and bool(sc['closed']) and str(sc['frame_sha256'])==inv.sha(inv.ROOT/m['frame'])
            with np.load(inv.ROOT/m['frame'],allow_pickle=False) as a:
                rgb=a['rgb'];depth=a['depth'];h,w=depth.shape;assert (w,h)==(1280,960)
                intr=np.array([w,h,float(a['focal']),float(a['far'])])
                cam=(nodes.reshape(-1,3)-a['cam_t'])@a['cam_R']
                pose=np.r_[a['cam_R'].ravel(),a['cam_t']]
                rgb=replay.render_unprinted_twin(rgb,depth,intr,cam,e,0)
            rgb,depth,erased=replay.redact(rgb,depth)
            _,z,_=replay.data.make_stream_rgbd(rgb,depth,intr,0.,0);crop,k=replay.data.native_crop(intr)
            out={};sig=replay.digest(rgb);duplicate=sig in unique;unique.add(sig)
            for s in replay.STREAMS:
                ref,ans=replay.optical_read(models,'hd',s,rgb[crop],z[crop] if s=='rgbd' else None,k,refs.get(s))
                if not j:
                    refs[s]=ref
                out[s]=dict(s_mm=None if ans['s_m'] is None else 1000*ans['s_m'],reason=ans['reason'],aperture=bool(ans['aperture_supported']))
            truth=1000*replay.length(e)
            rows.append(dict(tick=m['tick'],ecm=m['ecm'],truth_mm=truth,rgb_sha256=sig,duplicate=duplicate,redacted=erased,reads=out))
            if j>=2:
                assert not np.allclose(pose,prev_pose,atol=1e-7,rtol=0)
                for s in replay.STREAMS:
                    vals=[a[s]['s_mm'] if a[s]['aperture'] else None for a in (prev,out)]
                    pairs.append(dict(ticks=[run['frames'][j-1]['tick'],m['tick']],stream=s,readings_mm=vals,
                        single_error_mm=None if vals[-1] is None else vals[-1]-truth,
                        fused_error_mm=None if None in vals else float(np.median(vals))-truth))
            prev=out;prev_pose=pose
        outputs.append(dict(run=run['run'],records=rows,changed_view_pairs=pairs))
    inv.put(inv.OUT/'changed_view_probe.json',dict(scope='Real ECM pose changes on conditionally reconstructed archive images; repeated prefixes are not independent. No calibration.',runs=outputs))


if __name__=='__main__':
    main()
