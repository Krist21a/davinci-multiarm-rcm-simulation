"""Retain the original camera refusal; finish other authorized offline observations."""
from collections import Counter

import numpy as np

import s2a_inventory as inv
import s2a_replay as replay
from s2a_timing import setup


def m6(reg,models,radii):
    cases={}
    for scenario in ('nominal','relax_large'):
        folder=inv.M6/scenario
        run=inv.read(folder/'run.json')
        loads={r['tick']:r for r in run['load']}
        if scenario=='relax_large':
            assert set(run['event']['arms'])=={'psm1','psm3'}
            assert all(x==dict(accepted=True,step_m=-.0015) for x in run['event']['arms'].values())
        reviews={}; rows=[]; paired=[]
        for name,f in run['captures'].items():
            if name.endswith('_review'):
                entry=run['review_sidecars'][name]
                with np.load(inv.checked(folder/entry['file'],entry['sha256']),allow_pickle=False) as side:
                    assert (str(side['frame_sha256']),int(side['tick']),int(side['closures']),bool(side['closed']))==(
                        f['sha256'],f['tick'],f['closures'],True)
                    edges=side['edges'].reshape(-1,3)
                with np.load(inv.checked(folder/f['file'],f['sha256']),allow_pickle=False) as a:
                    h,w=a['depth'].shape
                    assert a['rgb'].shape==(h,w,3) and (w,h)==(2560,1920)
                    intr=[w,h,float(a['focal']),float(a['far'])]
                try:
                    replay.data.native_crop(intr)
                except ValueError as err:
                    assert str(err)=='unregistered camera'
                else:
                    raise ValueError('unexpected narrow camera support')
                reviews[f['closures']]=(edges,dict(tick=f['tick'],file=f['file'],sha256=f['sha256'],
                    intrinsics=intr,s_mm=None,reason='unregistered camera (no resizing or substitute)'))
        ref=None
        for name,f in run['captures'].items():
            tick=f['tick']
            if not name.endswith('_work') or tick not in {1,*loads}:
                continue
            entry=run['scoring_sidecars'][name]
            with np.load(inv.checked(folder/entry['file'],entry['sha256']),allow_pickle=False) as side:
                assert (str(side['frame_sha256']),int(side['tick']),bool(side['closed']))==(f['sha256'],tick,True)
                nodes=side['nodes_world']
            edges,review=reviews[f['closures']]
            with np.load(inv.checked(folder/f['file'],f['sha256']),allow_pickle=False) as a:
                rgb=a['rgb'];depth=a['depth'];h,w=depth.shape
                assert (w,h)==(1280,960)
                intr=np.array([w,h,float(a['focal']),float(a['far'])])
                cam=(nodes.reshape(-1,3)-a['cam_t'])@a['cam_R']
                twin=replay.render_unprinted_twin(rgb,depth,intr,cam,edges,0)
            clean,z,erase=replay.redact(twin,depth)
            _,z,_=replay.data.make_stream_rgbd(clean,z,intr,0.,0)
            crop,k=replay.data.native_crop(intr)
            current,res=replay.optical_read(models,'hd','rgbd',clean[crop],z[crop],k,ref)
            if ref is None:
                assert tick==1 and f['closures']==0
                ref=current;span0=replay.spans(nodes)
            truth_mm=1000*replay.length(edges)
            rows.append(dict(tick=tick,closures=f['closures'],file=f['file'],sha256=f['sha256'],
                source_ink_px=int((replay.inks(rgb)>=0).sum()),twin_sha256=replay.digest(clean),
                decoded_z_sha256=replay.digest(z),redaction=erase,reference_reason=ref[1][1],
                optical=replay.deficit(res),slit=replay.slim(res,radii['hd_stream_rgbd']),
                geometry=replay.score_spans(span0,nodes),structure_mm=truth_mm,
                old_printed_observer_mm=1000*loads[tick]['deficit_m'] if tick in loads else None))
        for closure,(_,review) in reviews.items():
            if closure:
                a=next(r for r in reversed(rows) if r['closures']==closure and r['tick']<review['tick'])
                paired.append(dict(work_tick=a['tick'],review=review,truth_mm=a['structure_mm'],
                    work_mm=a['slit']['s_mm'],review_mm=None,fused_error_mm=None))
        cases[scenario]=dict(records=rows,actual_changed_view_pairs=paired,
            sampled_work_actions=Counter(r['optical']['action'] for r in rows if r['tick'] in loads),
            pre_recovery_event=next(r for r in rows if r['tick']==11),historical_event=run['event'])
    inv.put(inv.OUT/'relax_and_views.json',dict(row_order=replay.ROWS,cases=cases,
        scope='Offline reconstructed HD work sheet and redacted marker holes; not native marker-free large-relax. Same-closure edge table from the primary review; no nodes borrowed for narrow inference. Actual 2560x1920 reviews rejected at frozen native_crop. No computable changed-view residual.'))


def main():
    reg=inv.bind()
    assert inv.sha(inv.OUT/'registration.json')=='bcbc8958819263d811e8fc0c84a2f48ab12db4dabf21ff2926b0338c7438e7ea'
    inv.put(inv.OUT/'continuation.json',dict(source_sha256=inv.sha(inv.HERE/'s2a_native_continuation.py'),
        registration_sha256=inv.sha(inv.OUT/'registration.json'),preserved_control_sha256=inv.sha(inv.OUT/'controls_g6.json'),
        first_execution='M6 first 2560x1920 narrow camera raised native_crop: unregistered camera. No quantitative M6 output was produced. Narrow frames now retain native refusal, no thresholds or camera preprocessing modified; no repeat of G6 or blank tests. Timing independent.'))
    models=setup()
    radii={k:v['slit']['calibration']['radius_m'] for k,v in inv.read(inv.BASE/'stage1_closeout_v1.json')['domains'].items()}
    m6(reg,models,radii)
    replay.train(reg,models,radii)


if __name__=='__main__':
    main()
