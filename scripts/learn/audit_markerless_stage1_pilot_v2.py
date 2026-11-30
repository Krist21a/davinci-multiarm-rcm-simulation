"""Versioned review of the original four captures, separating raw depth from the sensor stream."""
import json
from pathlib import Path

import numpy as np

import audit_markerless_stage1_pilot as v1
from render_twin_unprinted import make_stream_rgbd
from throughput_probe import write_json

PILOT = v1.CAPTURE
PARENTS = {
    'registration.json': '7e801d65a8c6283de19138e79e6b7db3b5881c08b78a82f606c2c06ea9af4b1a',
    'audit.json': '6e384bd274e1f3d8991b8b16a0edc8f44dfebca423271377a4ff720ffd71d312',
    'depth_diagnostic.json': 'f9e68a315b490c0097e8effa17e6c6b410317aa7990f8eb1e900e63a2491e5bf',
}
FAR_OVERRUN_LIMIT_M = 1e-5


class DepthView:
    """Reuse the v1 schema checks with the already-rejected raw sentinel masked."""
    def __init__(self, archive):
        self.archive = archive
        self.files = archive.files
        self.depth = {}

    def __getitem__(self, key):
        return self.depth[key] if key in self.depth else self.archive[key]


def audit_depth(archive, row, far_codes, decode):
    adapted = DepthView(archive)
    rejected = 0
    for prefix, _, _ in v1.VIEWS:
        key = prefix+'depth'
        depth, intr = archive[key], archive[prefix+'intrinsics']
        far = float(intr[3])
        above = depth.astype(np.float64)>far
        if np.any(above):
            values = depth[above]
            v1.require(float(values.max())<=far+FAR_OVERRUN_LIMIT_M,'raw far value exceeds bound')
            far_codes.update(int(x) for x in np.unique(values.view(np.uint32)))
            v1.require(len(far_codes)==1,'multiple raw far codes')
        if decode:
            _, metric, valid = make_stream_rgbd(archive[prefix+'rgb'],depth,intr,row['sigma_m'],row['rgbd_seed'])
            v1.require(not valid[above].any() and np.all(metric[above]==0.0),
                       'raw far code was not invalidated and zeroed by the sensor stream')
            v1.require(np.isfinite(metric).all() and metric.min()>=0 and metric.max()<=float(np.float32(far))
                       and np.all(metric[~valid]==0),'invalid sensor stream range or missing-depth encoding')
        rejected += int(above.sum())
        adapted.depth[key] = np.where(above,np.float32(0),depth)
    bounds = v1.sensor_audit(adapted,row)
    return rejected,bounds


def run():
    out = PILOT/'audit_v2.json'
    spec = PILOT/'audit_v2_registration.json'
    v1.require(not out.exists() and not spec.exists(),'refusing to replace Pilot evidence')
    for name,digest in PARENTS.items():
        v1.require(v1.digest(PILOT/name)==digest,f'changed historical evidence: {name}')
    proto = v1.load_registered_protocol()
    v1.verify_g0(proto)
    reg = json.loads((PILOT/'registration.json').read_bytes())
    for name,digest in reg['source_sha256'].items():
        v1.require(v1.digest(v1.REPO/name)==digest,f'changed pilot source before review: {name}')
    capture = json.loads((PILOT/'capture.json').read_bytes())
    v1.require(capture['registration_sha256']==PARENTS['registration.json'],'unbound pilot capture')
    diagnostic = json.loads((PILOT/'depth_diagnostic.json').read_bytes())
    write_json(spec,dict(parent_sha256=PARENTS,capture_sha256=v1.digest(PILOT/'capture.json'),
                         source_sha256=v1.digest(Path(__file__)),far_overrun_limit_m=FAR_OVERRUN_LIMIT_M,
                         scope='Read-only review of every archived view; requires one raw far code, exact '
                               'existing decoder abstention, and unchanged remaining Pilot checks.'))
    far_codes, cases = set(), []
    storage = Path(reg['data_root'])
    v1.require(tuple(x['episode']['guide_band_m'] for x in reg['selected'])==v1.GUIDE_STRATA,'incomplete strata')
    for entry in reg['selected']:
        name = entry['manifest']
        path = PILOT/name
        tag = path.stem
        row = dict(episode=tag,guide_band_m=entry['episode']['guide_band_m'],error=None)
        cases.append(row)
        try:
            sealed = capture['outcomes'][name]
            v1.require(v1.digest(path)==sealed['manifest_sha256'] and sealed['error'] is None,'unbound capture')
            rec = json.loads(path.read_bytes())
            frames = rec['frames']
            root = storage/'D_train'/tag
            v1.require(rec['episode']==entry['episode'] and rec['port']==entry['port']
                       and rec['simulator_exited'] and rec['port_free'] and not rec['perception_errors']
                       and rec['final_state'] in ('DONE','FAILED') and rec['error'] is None
                       and rec['startup_error'] is None and rec['cleanup_error'] is None,'capture failed')
            v1.require(len(frames)==rec['ticks']>0 and sorted(f.name for f in root.glob('*.npz'))==
                       [f['name'] for f in frames],'incomplete frame inventory')
            v1.require(rec['final_state']!='DONE' or rec['reference_frame'] in {f['name'] for f in frames},
                       'missing loaded reference')
            bounds, rejected = [], 0
            for frame in frames:
                file = root/frame['name']
                v1.require(file.stat().st_size==frame['bytes'] and v1.digest(file)==frame['sha256'],'changed raw NPZ')
                with np.load(file,allow_pickle=False) as a:
                    n, limit = audit_depth(a,frame,far_codes,decode=True)
                    rejected += n
                    bounds.append(limit)
            prior = next(c for c in diagnostic['cases'] if c['episode']==tag)
            v1.require(prior['error'] is None and rejected==prior['removed_native_far_pixels'] and
                       {'first_sheet','last_sheet'}<=set(prior['previews']),'unbound visual diagnostics')
            for panel in prior['previews'].values():
                v1.require(v1.digest(Path(panel['image']))==panel['sha256']
                           and any(m['protected_px']>0 for m in panel['metrics'].values())
                           and all(x['dropout_px']>0 for m in panel['metrics'].values() for x in m['rgbd'].values()),
                           'unexercised or unbound foreground/dropout check')
            row.update(state=rec['final_state'],frames=len(frames),views_decoded=2*len(frames),
                       far_pixels_rejected=rejected,max_backlash_mm_deg_deg=np.max(bounds,axis=0).tolist())
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
    decision = dict(registration_sha256=v1.digest(spec),parent_audit_sha256=PARENTS['audit.json'],cases=cases,
                    far_codes=[f'0x{c:08x}' for c in sorted(far_codes)],capture_ports_free=capture['ports_free'],
                    passed=len(cases)==4 and len(far_codes)==1 and capture['ports_free']
                    and all(c['error'] is None for c in cases))
    write_json(out,decision)
    print(json.dumps(decision,indent=2),flush=True)
    return int(not decision['passed'])


if __name__=='__main__':
    raise SystemExit(run())
