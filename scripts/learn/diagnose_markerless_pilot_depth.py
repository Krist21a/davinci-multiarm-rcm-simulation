"""Post-failure diagnostics only; never converts the registered pilot audit into a pass."""
import json
from pathlib import Path

import numpy as np

import audit_markerless_stage1_pilot as qa
from render_twin_unprinted import make_stream_rgbd
from throughput_probe import write_json

AUDIT_SHA = '6e384bd274e1f3d8991b8b16a0edc8f44dfebca423271377a4ff720ffd71d312'
OBSERVED_FAR_CODE = 0x3e9999df


class DiagnosticView:
    """Expose an in-range read-only view for secondary checks; raw NPZ remains unchanged."""
    def __init__(self, frame):
        self.frame = frame
        self.files = frame.files
        self.outside = {}

    def __getitem__(self,key):
        value = self.frame[key]
        return self.outside.get(key,value)


def diagnose():
    root = qa.CAPTURE
    original = root/'audit.json'
    qa.require(qa.digest(original)==AUDIT_SHA and not json.loads(original.read_bytes())['passed'],
               'missing original failed audit')
    registration, output = root/'depth_diagnostic_registration.json',root/'depth_diagnostic.json'
    qa.require(not registration.exists() and not output.exists(),'diagnostic evidence already exists')
    reg = json.loads((root/'registration.json').read_bytes())
    capture = json.loads((root/'capture.json').read_bytes())
    qa.require(capture['registration_sha256']==qa.digest(root/'registration.json'),'unbound acquisition')
    for path, expected in reg['source_sha256'].items():
        qa.require(qa.digest(qa.REPO/path)==expected,f'source mismatch: {path}')
    write_json(registration,dict(
        parent_audit_sha256=AUDIT_SHA,script_sha256=qa.digest(Path(__file__)),
        capture_sha256=qa.digest(root/'capture.json'),raw_outside_code=hex(OBSERVED_FAR_CODE),
        scope='Post-failure diagnostics, not a replacement pilot gate. No resampling or raw edits.',
        procedure=('Identify exact out-of-range depth code; prove existing model-stream conversion rejects '
                   'those pixels at the unchanged far boundary. Check remaining raw schema using a temporary '
                   'view with only those invalid values set to zero, then render the original QA panels.'),
    ))
    storage = Path(reg['data_root'])
    review_root = storage/'_pilot_v1_review'
    rows = []
    for req in reg['selected']:
        manifest = root/req['manifest']
        qa.require(qa.digest(manifest)==capture['outcomes'][manifest.name]['manifest_sha256'],'unbound episode')
        rec = json.loads(manifest.read_bytes())
        folder = storage/'D_train'/manifest.stem
        by_name = {r['name']:r for r in rec['frames']}
        result = dict(episode=manifest.stem, guide_band_m=rec['episode']['guide_band_m'],
                      scenario=rec['episode']['scenario'], state=rec['final_state'], frames=len(by_name),
                      removed_native_far_pixels=0, previews={}, error=None)
        rows.append(result)
        extremes = []
        try:
            for name, receipt in by_name.items():
                path = folder/name
                qa.require(qa.digest(path)==receipt['sha256'],'changed frame')
                with np.load(path,allow_pickle=False) as frame:
                    diagnostic = DiagnosticView(frame)
                    for prefix,_,_ in qa.VIEWS:
                        key = prefix+'depth'
                        depth, intr = frame[key],frame[prefix+'intrinsics']
                        above = depth>intr[3]
                        qa.require(np.all(depth[above].view(np.uint32)==OBSERVED_FAR_CODE),'other native far values')
                        result['removed_native_far_pixels'] += int(above.sum())
                        diagnostic.outside[key] = np.where(above,np.float32(0),depth)
                        if name==rec['reference_frame']:
                            _, d_model, valid = make_stream_rgbd(frame[prefix+'rgb'],depth,intr,
                                                                receipt['sigma_m'],receipt['rgbd_seed'])
                            qa.require((~valid[above]).all() and (d_model[above]==0).all(),
                                       'out-of-range raw leaked into RGB-D model stream')
                    extremes.append(qa.sensor_audit(diagnostic,receipt))
            qa.require(rec['reference_frame'] in by_name,'missing loaded reference')
            result['max_backlash_mm_deg_deg'] = np.max(extremes,axis=0).tolist()
            poses = {}
            for name, info in rec['reviews'].items():
                result['previews'][name],poses[name] = qa.review_images(
                    manifest.stem,info,by_name[info['frame']],storage,review_root,name)
            result['sheet_node_rms_displacement_mm'] = float(1000*np.sqrt(np.mean(
                np.sum((poses['first_sheet']-poses['last_sheet'])**2,axis=-1))))
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
    write_json(output,dict(registration_sha256=qa.digest(registration), cases=rows,
                           diagnostic_checks_complete=all(row['error'] is None for row in rows),
                           collection_release=False))
    print(json.dumps([{k:v for k,v in r.items() if k!='previews'} for r in rows],indent=2))
    return int(any(r['error'] for r in rows))


if __name__=='__main__':
    raise SystemExit(diagnose())
