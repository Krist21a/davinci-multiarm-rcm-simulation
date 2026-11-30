"""Repeat only the optical scoring of the sealed marker-removal probe."""
import json
from pathlib import Path

import numpy as np

import probe_markerless_retractor_markers as probe
from throughput_probe import port_open, write_json

OUT = probe.OUT
PARENT_DECISION = '6497a768ea029515140746086beabb95093b90270cd9ed4bf387eccf7ec9a72d'
PROBE_RUN = 'd80132c27cde3d50483879ac28167783e8ea112b85f33acc107f9289814bd75a'
digest, check = probe.digest, probe.require


def main():
    target = OUT/'decision_v2.json'
    check(not target.exists(),'decision already exists')
    before = OUT/'decision.json'
    check(digest(before)==PARENT_DECISION and digest(OUT/'run.json')==PROBE_RUN,'unbound probe evidence')
    d1 = json.loads(before.read_bytes())
    check(d1['error']=='TypeError: RemoteAPIClient.require() takes 2 positional arguments but 3 were given'
          and not d1['passed'] and d1['registration_sha256']==digest(OUT/'registration.json'),
          'unexpected unqualified probe')
    reg = json.loads((OUT/'registration.json').read_bytes())
    check(digest(probe.REPO/'scripts/learn/markerless_stage1_capture.py')==reg['engine_sha256']
          and digest(Path(probe.__file__))==reg['source_sha256'],'source changed after live probe')
    proto = probe.load_registered_protocol()
    probe.collector.verify_g0(proto)
    baseline = next(r for r in json.loads(probe.collector.G0_FILE.read_bytes())['cases'] if r['index']==0)
    current = json.loads((OUT/'run.json').read_bytes())
    archived_path = probe.audit.PILOT/'ep00000.json'
    check(digest(archived_path)==reg['archived_manifest_sha256'],'changed archived optical control')
    archived = json.loads(archived_path.read_bytes())
    shots = [capture['reviews']['loaded'] for capture in (archived,current)]
    check(shots[0]['frame']==shots[1]['frame'] and all(digest(Path(x['raw_path']))==x['sha256'] for x in shots),
          'unmatched or unbound loaded exposure')
    frames = []
    for c,s in zip((archived,current),shots):
        p = Path(c['out'])/s['frame']
        receipt = next(f for f in c['frames'] if f['name']==p.name)
        check(digest(p)==receipt['sha256'],'changed loaded frame')
        frames.append(p)
    with np.load(frames[0],allow_pickle=False) as a,np.load(frames[1],allow_pickle=False) as b:
        same_pose = all(np.array_equal(a[k],b[k]) for k in ('cam_R','cam_t','label_nodes'))
    with np.load(shots[0]['raw_path'],allow_pickle=False) as a,np.load(shots[1]['raw_path'],allow_pickle=False) as b:
        counts,image = probe._visual(a,b,Path(current['out']).parent,'loaded_marker_comparison_v2.png')
    ref = current['retractor_marker_optics']
    gates = dict(
        optics_readback=probe.optics_ok(ref),
        nodes_sha256_identical=current['nodes_trace']==baseline['baseline_trace'],
        ticks_and_state=current['ticks']==baseline['baseline_ticks'] and
        current['final_state']==baseline['baseline_state'],
        capture_complete=len(current['frames'])==current['ticks']>0 and not current['perception_errors']
        and all(current[k] is None for k in ('error','startup_error','cleanup_error')),
        cleanup=current['simulator_exited'] and current['port_free'] and not port_open(current['port']),
        same_loaded_pose=same_pose,
        green_removed=all(v['before']>0 and v['after']==0 for v in counts.values()))
    decision = dict(parent_decision_sha256=PARENT_DECISION,registration_sha256=d1['registration_sha256'],
                    source_sha256=digest(Path(__file__)),run_sha256=PROBE_RUN,engine_sha256=reg['engine_sha256'],
                    g0_sha256=reg['g0_sha256'],pilot_audit_sha256=reg['pilot_audit_sha256'],
                    gates=gates,ticks=current['ticks'],green_px=counts,image=image,passed=all(gates.values()))
    write_json(target,decision)
    print(json.dumps(decision,indent=2))
    return int(not decision['passed'])


if __name__=='__main__':
    raise SystemExit(main())
