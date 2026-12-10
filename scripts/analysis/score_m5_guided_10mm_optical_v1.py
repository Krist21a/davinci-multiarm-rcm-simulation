"""Freeze narrow RGB-D verdicts before inspecting structural visibility at 10 mm."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import DATA, ROOT, depths, digest, load, material_state, write
from replay_m5_guided_reverse_v1 import events
from m5_guided_bank_corridor_v3 import measure

SPEC = ROOT/'config/task/m5_guided_10mm_optical_capture_v1.json'
REFERENCE = DATA/'m5_guided_10mm_closed_reacquire_v1'
PHASES = ('closed','backoff','entrance')


def registration(out):
    run,lock = out/'nominal.json',out/'registration.json'
    r = load(lock)
    if (r['policy']!=load(SPEC)['id'] or load(run)['registration_sha256']!=digest(lock)
            or any(digest(ROOT/k)!=v for k,v in r['sources'].items())):
        raise ValueError('unregistered sources or acquisition')
    return dict(run_sha256=digest(run),registration_sha256=digest(lock),
                score_source_sha256=digest(Path(__file__)))


def exposure(folder,event,kind):
    p = folder/event[kind]
    if p.name!=event[kind] or digest(p)!=event[kind+'_sha256']:
        raise ValueError('unsealed '+kind+' exposure')
    return p


def predict(out,frames):
    reg = registration(out)
    raw = load(out/'nominal.json')
    rows = []
    camera = None
    for e in events(raw,'ten_mm_optical_pair'):
        with np.load(exposure(frames,e,'wide'),allow_pickle=False) as w, np.load(
                exposure(frames,e,'narrow'),allow_pickle=False) as n:
            for f,h,wid,hfov in ((w,960,1280,70),(n,1920,2560,20)):
                if (f['rgb'].shape!=(h,wid,3) or f['rgb'].dtype!=np.uint8 or f['depth'].shape!=(h,wid)
                        or abs(f['hfov_rad'].item()-np.deg2rad(hfov))>1e-6):
                    raise ValueError('unexpected registered optics')
            transform = [w[k] for k in ('cam_R','cam_t')]
            same = all(np.array_equal(w[k],n[k]) for k in ('cam_R','cam_t','far'))
            if camera is not None:
                same &= all(np.array_equal(a,b) for a,b in zip(camera,transform,strict=True))
            camera = transform
            z = n['measured']
            if not np.array_equal(z,n['depth']):
                raise ValueError('unregistered acquisition noise')
            result = [dict(sigma=sigma,**measure(n['rgb'],d,far=n['far'].item(),sigma=sigma))
                      for sigma,d in depths(z)]
        rows.append(dict(phase=e['phase'],tick=e['tick'],same_camera=bool(same),
                         wide=e['wide_sha256'],narrow=e['narrow_sha256'],
                         wide_state=e['wide_state'],variants=result))
    write(out/'predictions.json',dict(registration=reg,rows=rows))


def visibility(nodes,faces,wide):
    """Sample interior points of the surviving central triangles of rows 10 and 11."""
    depth,rgb = wide['depth'],wide['rgb']
    R,t,f = wide['cam_R'],wide['cam_t'],wide['focal'].item()
    height,width = depth.shape
    weights = np.array([[1/3,1/3,1/3],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    samples = []
    for j in (10,11):
        a,b,d,e = nodes[j,11],nodes[j,12],nodes[j+1,11],nodes[j+1,12]
        for face,vertices in enumerate(((a,b,e),(a,d,e))):
            if not faces[j][face]:
                continue
            for i,p in enumerate(weights@np.array(vertices)):
                pc = R.T@(p-t)
                if not np.isfinite(pc).all() or pc[2]<=0:
                    raise ValueError('nonfinite/nonpositive terminal geometry')
                u,v = np.rint([width/2-f*pc[0]/pc[2],height/2-f*pc[1]/pc[2]]).astype(int)
                sample = dict(row=j,face=face,sample=i,uv=[int(u),int(v)],
                              target_z_mm=float(pc[2]*1000),status='outside')
                if 1<=u<width-1 and 1<=v<height-1:
                    window = depth[v-1:v+2,u-1:u+2]
                    valid = np.isfinite(window)&(window>0)&(window<wide['far'].item()*.999)
                    if valid.all():
                        delta = (window-pc[2])*1000
                        sample.update(delta_center_mm=float(delta[1,1]),min_delta_mm=float(delta.min()),
                                      max_delta_mm=float(delta.max()),rgb=rgb[v,u].tolist(),
                                      status='nearer_all' if delta.max()<-.5 else
                                      'surface_compatible_center' if abs(delta[1,1])<=.5 else 'ambiguous')
                    else:
                        sample['status'] = 'invalid'
                samples.append(sample)
    return samples


def score(out,frames):
    path = out/'predictions.json'
    p,raw = load(path),load(out/'nominal.json')
    if p['registration']!=registration(out):
        raise ValueError('unsealed predictions')
    ref = load(REFERENCE/'nominal.json')
    pairs = events(raw,'ten_mm_optical_pair')
    first_tick = pairs[0]['tick'] if pairs else ref['observations'][-2]['tick']
    matched = ([o for o in raw['observations'] if o['tick']<=first_tick]
               ==[o for o in ref['observations'] if o['tick']<=first_tick])
    for name in ('closure','advance_reserve','guided_v2_camera','guided_visual_cap','guided_v2_optical'):
        matched &= ([o for o in events(raw,name) if o['tick']<=first_tick]
                    ==[o for o in events(ref,name) if o['tick']<=first_tick])
    cuts = events(raw,'closure')
    moves = [e for e in events(raw,'guided_v2_segment') if e['phase'].startswith('optical_reverse_')]
    optical = []
    initial_edges = None
    unchanged = True
    for e,r in zip(pairs,p['rows'],strict=True):
        if (e['phase'],e['tick'],e['wide_sha256'],e['narrow_sha256'])!=(r['phase'],r['tick'],r['wide'],r['narrow']):
            raise ValueError('optical pairing changed')
        structure = exposure(out,e,'structure')
        with np.load(structure,allow_pickle=False) as f:
            edges,nodes = f['edges'],f['nodes'].reshape(14,24,3)
        s = material_state(edges)
        if initial_edges is None:
            initial_edges = edges
        unchanged &= np.array_equal(initial_edges,edges)
        with np.load(exposure(frames,e,'wide'),allow_pickle=False) as wide:
            samples = visibility(nodes,s['faces'],wide)
        optical.append(dict(phase=e['phase'],tick=e['tick'],sim_time=e['sim_time'],
                            same_camera=r['same_camera'],actual_mm=s['prefix_rows'],
                            farthest_row_end_mm=s['farthest_row_end'],wide_state=r['wide_state'],
                            narrow=[{k:v[k] for k in ('sigma','verdict','prefix_mm','reason')}
                                    for v in r['variants']],wide_terminal_projection=samples))
    verified = bool(matched and unchanged and [r['phase'] for r in optical]==list(PHASES)
                    and len(cuts)==3 and 2<=len(moves)<=7
                    and moves[0]['phase']=='optical_reverse_first'
                    and all(e['accepted'] for e in moves)
                    and all(r['actual_mm']==r['farthest_row_end_mm']==10 and r['same_camera'] for r in optical)
                    and raw.get('actual_closed') and not raw.get('actual_ready') and raw['final_state']=='FAILED'
                    and raw.get('reason')=='optical capture complete; held closed' and not raw['error']
                    and not raw['cleanup_error'] and not events(raw,'guided_v2_withdrawal')
                    and not events(raw,'perception_error') and not any(
                        o['torn'] or o['faults'] or o['cut_length_m']>.010+1e-12 for o in raw['observations']))
    qualified = bool(verified and {(r['sigma'],r['verdict'],r['prefix_mm']) for r in optical[-1]['narrow']}
                     =={(0.,'TARGET',10),(.0005,'TARGET',10)})
    d = dict(predictions_sha256=digest(path),matched_approach=bool(matched),
             acquisition_verified=verified,structure_unchanged=bool(unchanged and optical),
             entrance_optical_10_mm_pass=qualified,authorizes_motion=False,
             disturbances_tested=False,pairs=optical)
    write(out/'decision.json',d)
    print({k:v for k,v in d.items() if k!='pairs'},flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    if a.stage=='predict':
        predict(a.out,a.frames)
    else:
        score(a.out,a.frames)


if __name__=='__main__':
    main()
