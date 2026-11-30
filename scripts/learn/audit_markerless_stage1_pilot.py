"""Audit sealed Stage 1 pilot captures and export review images outside the repository."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from collect_markerless_stage1 import G0_SHA256, REPORT_ROOT, SIGMAS, verify_g0
from render_twin_unprinted import GUIDE_STRATA, PROTOCOL_PATH, REPO, load_registered_protocol, make_stream_rgbd

CAPTURE = REPORT_ROOT/'pilot_v1'
VIEWS = (('',640,480),('hd_',1280,960))
LABELS = {'label_tcp_M','label_yaw_M','label_grip','label_jaw_rad','label_nodes','label_tissue_alive',
          'label_cut_length','label_cut_front'}
KEYS = LABELS|{'sensor_fk_tcp_M','sensor_fk_jaw_rad'}|{
    prefix+key for prefix,_,_ in VIEWS for key in ('rgb','depth','cam_R','cam_t','intrinsics')
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def sensor_audit(a, row):
    """Read explicit arrays for this decoder audit; labels never enter a model."""
    require(set(a.files)==KEYS,'frame has missing keys or unregistered metadata')
    require(np.array_equal(a['cam_R'],a['hd_cam_R']) and np.array_equal(a['cam_t'],a['hd_cam_t']),
            'HD image was not captured at the main-camera pose')
    require(np.isfinite(a['cam_R']).all() and np.isfinite(a['cam_t']).all(),'non-finite camera')
    for prefix,W,H in VIEWS:
        rgb, depth, intr = (a[prefix+k] for k in ('rgb','depth','intrinsics'))
        require(rgb.shape==(H,W,3) and rgb.dtype==np.uint8 and depth.shape==(H,W)
                and depth.dtype==np.float32 and intr.shape==(4,) and tuple(intr[:2])==(W,H)
                and np.isfinite(intr).all() and min(intr[2:])>0
                and np.isfinite(depth).all() and depth.min()>=0 and depth.max()<=intr[3]+1e-7,
                f'invalid {prefix}RGB-D geometry/depth')
    require(a['hd_intrinsics'][2]==2*a['intrinsics'][2],'incorrect HD optics scaling')
    nodes, edges = a['label_nodes'], a['label_tissue_alive']
    if row['has_sheet']:
        require(nodes.shape==(14,24,3) and np.isfinite(nodes).all()
                and edges.ndim==2 and edges.shape[1]==3 and len(edges)>0,
                'missing sheet geometry or edge labels')
        require(np.isfinite(a['label_cut_front']).all() and np.isfinite(a['label_cut_length']),
                'missing sheet endpoint labels')
    else:
        require(nodes.size==edges.size==0,'pre-sheet frame has tissue labels')
    clean, noisy = a['label_tcp_M'],a['sensor_fk_tcp_M']
    require(clean.shape==noisy.shape==(4,4) and np.isfinite(clean).all() and np.isfinite(noisy).all()
            and np.isfinite(a['label_yaw_M']).all(), 'invalid TCP or yaw transform')
    translation = float(np.max(np.abs((clean-noisy)[:3,3])))
    relative = noisy[:3,:3]@clean[:3,:3].T
    orientation = float(np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))))
    jaw = float(np.rad2deg(abs(a['sensor_fk_jaw_rad']-a['label_jaw_rad'])))
    require(translation<=.0025+1e-12 and orientation<=3.5+1e-8 and jaw<=2.+1e-8
            and not np.array_equal(clean,noisy),'clean FK or out-of-range backlash')
    require(row['sigma_m'] in SIGMAS,'unregistered RGB-D noise level')
    return np.array([translation*1000,orientation,jaw])


def review_images(episode, raw_info, frame, storage, review, name):
    source = storage/'D_train'/episode/frame['name']
    raw_path = Path(raw_info['raw_path'])
    require(raw_path.parent.resolve()==(review/episode).resolve(),'invalid review source')
    require(digest(raw_path)==raw_info['sha256'],'raw review SHA-256 mismatch')
    cells, metrics = [], {}
    with np.load(source,allow_pickle=False) as a, np.load(raw_path,allow_pickle=False) as raw:
        support = (a['label_nodes'].reshape(-1,3)-a['cam_t'])@a['cam_R']
        min_z = float(np.min(support[:,2]))
        for prefix,_,_ in VIEWS:
            rgb, depth, intr, before = a[prefix+'rgb'], a[prefix+'depth'], a[prefix+'intrinsics'], raw[prefix+'rgb']
            nearer = (depth>0)&(depth<min_z-.0015)
            changed = np.any(before!=rgb,axis=-1)
            require(not np.any(changed&nearer),'render overwrote protected nearer foreground')
            require(changed.any(),'no observed tissue texture in sampled exposure')
            metrics[prefix or 'main'] = dict(shaded_px=int(changed.sum()),protected_px=int(nearer.sum()),rgbd={})
            for sigma in SIGMAS:
                _, output, valid = make_stream_rgbd(rgb,depth,intr,sigma,frame['rgbd_seed'])
                require(valid.shape==depth.shape and np.all(output[~valid]==0) and np.isfinite(output).all()
                        and output.min()>=0 and output.max()<=intr[3]+1e-7,'invalid RGB-D output or hole encoding')
                observed = np.isfinite(depth)&(depth>0)&(depth<=intr[3])
                holes = observed&~valid
                metrics[prefix or 'main']['rgbd'][str(sigma)] = dict(
                    dropout_px=int(holes.sum()), raw_valid_px=int(observed.sum()))
                if sigma==.0005:
                    overlay = rgb.copy()
                    overlay[holes] = (10,210,245)
            cells.append((before,rgb,overlay))
        nodes = a['label_nodes']

    height, width, banner = 240,320,22
    panel = Image.new('RGB',(3*width,2*(height+banner)),(20,24,30))
    draw = ImageDraw.Draw(panel)
    for i,row in enumerate(cells):
        y = i*(height+banner)
        for j, (rgb,title) in enumerate(zip(row,('Simulator RGB','Unprinted randomized twin','RGB-D holes (cyan, 0.5 mm)'))):
            draw.text((j*width+6,y+4),('HD: ' if i else 'Main: ')+title,fill='white')
            panel.paste(Image.fromarray(rgb).resize((width,height),resample=Image.Resampling.LANCZOS),
                        (j*width,y+banner))
    target = review/episode/f'{name}_comparison.png'
    with target.open('xb') as stream:
        panel.save(stream,format='PNG')
    return dict(image=target.as_posix(),sha256=digest(target),metrics=metrics),nodes


def audit():
    proto = load_registered_protocol()
    verify_g0(proto)
    outcome = CAPTURE/'audit.json'
    require(not outcome.exists(),'will not overwrite pilot audit')
    reg = json.loads((CAPTURE/'registration.json').read_bytes())
    capture = json.loads((CAPTURE/'capture.json').read_bytes())
    require(capture['registration_sha256']==digest(CAPTURE/'registration.json')
            and reg['protocol_sha256']==digest(PROTOCOL_PATH) and reg['g0_v2_sha256']==G0_SHA256,
            'unbound registration')
    for source, expected in reg['source_sha256'].items():
        require(digest(REPO/source)==expected,f'{source} changed after pilot registration')
    require(tuple(r['episode']['guide_band_m'] for r in reg['selected'])==GUIDE_STRATA
            and {r['manifest'] for r in reg['selected']}==set(capture['outcomes']),'incomplete strata')
    storage = Path(reg['data_root'])
    review = storage/'_pilot_v1_review'
    rows = []
    for registered in reg['selected']:
        name = registered['manifest']
        tag = Path(name).stem
        summary = dict(episode=registered['episode'],manifest=name,error=None,previews={})
        rows.append(summary)
        try:
            manifest = CAPTURE/name
            require(digest(manifest)==capture['outcomes'][name]['manifest_sha256'], 'unbound episode')
            rec = json.loads(manifest.read_bytes())
            frames = rec['frames']
            summary.update(state=rec['final_state'],reason=rec['reason'],wall_s=rec['wall_s'],frames=len(frames),
                           bytes=sum(r['bytes'] for r in frames),capture_error=capture['outcomes'][name]['error'],
                           perception_errors=rec['perception_errors'],reference_frame=rec['reference_frame'])
            require(rec['episode']==registered['episode'] and rec['port']==registered['port'],'episode unregistered')
            root = storage/'D_train'/tag
            require(len(frames)==rec['ticks']>0
                    and sorted(p.name for p in root.glob('*.npz'))==[r['name'] for r in frames],
                    'incomplete frame inventory')
            bounds = []
            for row in frames:
                path = root/row['name']
                require(path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],'frame hash mismatch')
                with np.load(path,allow_pickle=False) as a:
                    bounds.append(sensor_audit(a,row))
            summary['observed_max_backlash_mm_deg_deg'] = np.max(bounds,axis=0).tolist()
            reviews = rec['reviews']
            items = {r['name']:r for r in frames}
            poses = {}
            for key,info in reviews.items():
                summary['previews'][key],poses[key] = review_images(tag,info,items[info['frame']],storage,review,key)
            require('first_sheet' in poses and 'last_sheet' in poses,'no sheet preview pair')
            summary['sheet_node_rms_displacement_mm'] = float(1000*np.sqrt(np.mean(
                np.sum((poses['first_sheet']-poses['last_sheet'])**2,axis=-1))))
            require(all(any(v['protected_px']>0 for v in p['metrics'].values())
                        and all(x['dropout_px']>0 for v in p['metrics'].values() for x in v['rgbd'].values())
                        for p in summary['previews'].values()),'no exercised foreground or dropout control')
            require(summary['capture_error'] is None and not rec['perception_errors'] and rec['simulator_exited']
                    and rec['port_free'] and rec['final_state'] in ('DONE','FAILED'),
                    'capture, perception or cleanup failure')
            require(rec['final_state']!='DONE' or rec['reference_frame'] in items,
                    'completed episode without a loaded intact reference')
        except Exception as exc:
            summary['error'] = f'{type(exc).__name__}: {exc}'
    wall = capture['wall_s']
    size = sum(r.get('bytes',0) for r in rows)
    result = dict(registration_sha256=digest(CAPTURE/'registration.json'),capture_sha256=digest(CAPTURE/'capture.json'),
                  captures=rows,wall_s=wall,frames=sum(r.get('frames',0) for r in rows),raw_bytes=size,
                  trajectories_per_hour=4*3600/wall,linear_400_episode_size_gb=(size/4)*400/1e9,
                  passed=capture['ports_free'] and all(r['error'] is None for r in rows),
                  release='Manual visual review required before any scale-up; H1 remains locked.')
    with outcome.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='captures'},indent=2))
    for row in rows:
        print(row['manifest'],row.get('state'),row.get('frames'),row['error'])
    return int(not result['passed'])


if __name__=='__main__':
    raise SystemExit(audit())
