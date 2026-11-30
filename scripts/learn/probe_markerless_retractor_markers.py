"""One fixed-seed check of the Stage 1-only retractor marker exclusion."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

import audit_markerless_stage1_pilot_v2 as audit
import collect_markerless_stage1 as collector
from markerless_stage1_capture import RETRACTOR_MARKERS, run_job
from render_twin_unprinted import REPO, load_registered_protocol
from throughput_probe import port_open, write_json

PILOT_AUDIT_SHA = 'df898130d797d028a8766bf540da255205f36ba29a35038bb4d3d997ea7fe5c8'
OUT = collector.REPORT_ROOT/'retractor_marker_probe_v1'
digest, require = audit.v1.digest, audit.v1.require


def optics_ok(rows):
    return (tuple(r['alias'] for r in rows)==RETRACTOR_MARKERS and
            all(r['render_bit']>0 and r['layer_after']==0 and
                r['properties_after']==r['properties_before'] & ~r['render_bit'] for r in rows))


def _green(rgb):
    r,g,b = np.moveaxis(rgb,-1,0)
    return (r==0)&(b==0)&(g>=100)


def _visual(old, new, storage, image):
    masks, counts = {}, {}
    for k in ('rgb','hd_rgb'):
        before, after = _green(old[k]),_green(new[k])
        counts[k] = dict(before=int(before.sum()),after=int(after.sum()))
        masks[k] = before
    b, a = old['hd_rgb'],new['hd_rgb']
    yy, xx = np.where(masks['hd_rgb'])
    require(yy.size>0,'archived exposure has no positive green-marker control')
    x,X = max(0,int(xx.min())-48),min(b.shape[1],int(xx.max())+49)
    y,Y = max(0,int(yy.min())-48),min(b.shape[0],int(yy.max())+49)
    w,h = X-x,Y-y
    img = Image.new('RGB',(2*w,h+21),(20,25,30))
    draw = ImageDraw.Draw(img)
    draw.text((5,4),'Archived markers',fill='white')
    draw.text((w+5,4),'Stage 1 render only',fill='white')
    img.paste(Image.fromarray(b[y:Y,x:X]),(0,21))
    img.paste(Image.fromarray(a[y:Y,x:X]),(w,21))
    target = storage/image
    with target.open('xb') as stream:
        img.save(stream,format='PNG')
    return counts,dict(path=target.as_posix(),sha256=digest(target))


def main(port):
    proto = load_registered_protocol()
    collector.verify_g0(proto)
    pilot = audit.PILOT/'audit_v2.json'
    require(digest(pilot)==PILOT_AUDIT_SHA and json.loads(pilot.read_bytes())['passed'],'Pilot v2 not qualified')
    require(not OUT.exists() and not port_open(port),'probe exists or port is in use')
    stage = Path(tempfile.gettempdir()).resolve()
    require(str(stage).isascii(),'ASCII staging path required')
    root = Path(proto['splits_and_budget']['storage']['root'])
    storage = root/'_retractor_marker_probe_v1'
    require(not storage.exists(),'probe raw path already exists')
    cfg = json.loads((REPO/proto['references']['base_config']).read_bytes())
    ep = next(x for x in collector.pilot_plan(proto,4*cfg['budgets']['total_ticks']+16) if x['index']==0)
    baseline = next(x for x in json.loads(collector.G0_FILE.read_bytes())['cases'] if x['index']==0)
    require(ep['seed']==baseline['seed'] and ep['scenario']==baseline['scenario'],'inconsistent G0 pairing')
    archived = audit.PILOT/'ep00000.json'
    capture = json.loads((audit.PILOT/'capture.json').read_bytes())
    require(digest(archived)==capture['outcomes'][archived.name]['manifest_sha256'],'unbound marker positive control')
    old = json.loads(archived.read_bytes())
    tag = 'ep00000'
    OUT.mkdir(exist_ok=False)
    storage.mkdir(exist_ok=False)
    engine = REPO/'scripts/learn/markerless_stage1_capture.py'
    reg = OUT/'registration.json'
    write_json(reg,dict(g0_sha256=collector.G0_SHA256,pilot_audit_sha256=PILOT_AUDIT_SHA,
                        engine_sha256=digest(engine),source_sha256=digest(Path(__file__)),
                        archived_manifest_sha256=digest(archived),port=port,
                        episode={k:v for k,v in ep.items() if k!='frame_seeds'},
                        vision=('Same loaded exposure as archived D_train/0; require positive prior pure green '
                                'pixels (R=B=0,G>=100) and zero after exclusion in both camera resolutions.'),
                        mechanics='Identical full nodes_sha256 trace and final FSM state vs sealed G0 v2 nominal.'))
    result = run_job(dict(episode=ep,out=storage/tag,review=storage/'review',stage_root=stage,
                          log=storage/'sim.log',port=port,cfg=cfg,scene=REPO/proto['references']['scene'],
                          manifest=OUT/'run.json',trace_nodes=True))
    error = result['error'] or result['startup_error'] or result['cleanup_error']
    gates = dict(
        optics_readback=optics_ok(result['retractor_marker_optics']),
        nodes_sha256_identical=result['nodes_trace']==baseline['baseline_trace'],
        ticks_and_state=result['ticks']==baseline['baseline_ticks'] and result['final_state']==baseline['baseline_state'],
        capture_complete=len(result['frames'])==baseline['baseline_ticks'] and not result['perception_errors'],
        cleanup=result['simulator_exited'] and result['port_free'] and not port_open(port),
        same_loaded_pose=False, green_removed=False,
    )
    colors, image = {}, None
    try:
        a,b = old['reviews']['loaded'],result['reviews']['loaded']
        require(a['frame']==b['frame'],'unaligned loaded frame')
        require(all(digest(Path(x['raw_path']))==x['sha256'] for x in (a,b)),'changed RGB positive control')
        with np.load(root/'D_train'/tag/a['frame'],allow_pickle=False) as f, \
             np.load(storage/tag/b['frame'],allow_pickle=False) as g:
            old_frame = next(x for x in old['frames'] if x['name']==a['frame'])
            new_frame = next(x for x in result['frames'] if x['name']==b['frame'])
            require(digest(root/'D_train'/tag/a['frame'])==old_frame['sha256']
                    and digest(storage/tag/b['frame'])==new_frame['sha256'],'unbound loaded captures')
            gates['same_loaded_pose'] = all(np.array_equal(f[k],g[k]) for k in ('cam_R','cam_t','label_nodes'))
        with np.load(a['raw_path'],allow_pickle=False) as f, np.load(b['raw_path'],allow_pickle=False) as g:
            colors,image = _visual(f,g,storage,'loaded_marker_comparison.png')
        gates['green_removed'] = all(c['before']>0 and c['after']==0 for c in colors.values())
    except Exception as exc:
        error = error or f'{type(exc).__name__}: {exc}'
    decision = dict(registration_sha256=digest(reg),run_sha256=digest(OUT/'run.json'),gates=gates,
                    green_px=colors,image=image,ticks=result['ticks'],error=error,
                    passed=error is None and all(gates.values()))
    write_json(OUT/'decision.json',decision)
    print(json.dumps(decision,indent=2),flush=True)
    return int(not decision['passed'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=24825)
    raise SystemExit(main(parser.parse_args().port))
