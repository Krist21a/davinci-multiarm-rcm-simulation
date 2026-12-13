"""Observe station and depth predicates on known stock replays. No certificates."""
from pathlib import Path
import sys

import numpy as np


def worker():
    import json
    import torch
    import s2q2_optics_v1 as opt
    from s2q2_pipe_v1 import receive
    from s2q3_refdiag_tap_v1 import observe
    from s2q3_refdiag_worker_v1 import witness
    opt.assets.install_numeric_shims()
    sys.path.insert(0,str(opt.assets.REPO/'scripts/vision'))
    opt.install_audit(opt.assets.BUNDLE,dict(slit=opt.MODEL))
    import s2u3b1_slit_reader_v5_1 as r
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    r.strict_slit_math()
    net = SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(opt.assets.checked(opt.MODEL,opt.PIN),map_location='cpu',
                                   weights_only=True)['model'])
    net = net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps(dict(ready=True)),flush=True)
    with torch.inference_mode():
        while (msg:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now) = msg
            k = np.array([focal,focal,255.5,255.5],np.float32)
            token, p = r.forward(net,[(None,*ref,k)])
            first = next(r.decode(p))
            _,loc = observe(r.read_geometry,first,ref[1],k,work=False,prior=None)
            _,vis,_,_,off,mask,_,_ = first
            x = loc['pts']
            w = witness(loc)
            w.update(seen=vis[3:].reshape(6,2).tolist(), cycle=loc['cycle'].tolist(),
                     banks=r.geometry.optical.paired_banks(mask,x,loc['r']).tolist(),
                     station=(x+off).tolist(),depth=np.isfinite(loc['lifted']).all(2).tolist())
            # Diagnostic operands only. Never commit an unavailable reference,
            # evaluate an interval or let an observation escape to a policy.
            _,q = r.forward(net,[(token,*now,k)])
            out = next(r.decode(q))
            geometry,cur = observe(r.read_geometry,out,now[1],k,work=False,prior=None)
            xy,vis,_,_,off,m,_,_ = out
            depth = cur['depth']
            (_,why),ap = observe(r._aperture,(xy,vis),np.where(m==5,6,m),depth,cur['K'])
            current = dict(reason=geometry['reason'],valid=cur['valid'].tolist(),aperture=why,
                           lips=(xy[:3]+off).tolist())
            if 'local' in ap and 'levels' in ap and len(ap['levels'])==2:
                pts = ap['local']
                z = depth[pts[:,1],pts[:,0]]
                rgb = now[0][pts[:,1]+off[1],pts[:,0]+off[0]]
                veto = (z>0)&(z<=max(ap['levels'])+.002)
                current.update(banks=ap['levels'],local=len(pts),invalid=int((z==0).sum()),
                               foreground=int(veto.sum()),colors=rgb[veto].tolist())
            print(json.dumps(dict(reference=w, current=current),allow_nan=False),flush=True)


def probe(root,out):
    import phase4_station_check as station
    from phase4_station_check import load,emit,require,sha,pf,ROOT
    from s2q2_pipe_v1 import channel
    import traceback
    prior = ROOT/'validation/task/phase4_station_v1'
    reg = load(prior/'registration.json')
    require(sha(prior/'summary.json')=='fb26075991cf1d75f7bb22612d86851b64941f8f395fc320c7908d9af6dd21bb'
            and load(prior/'summary.json')['sha256']==sha(prior/'read.json')
            and load(prior/'read.json')['registration_sha256']==sha(prior/'registration.json')
            and sha(root/'registration.json')==reg['registration_sha256'],'unbound inputs')
    out.mkdir(parents=True,exist_ok=False)
    files = [Path(__file__), Path(station.__file__), ROOT/'scripts/learn/s2q3_refdiag_worker_v1.py',
             ROOT/'scripts/learn/s2q3_refdiag_tap_v1.py']
    emit(out/'registration.json',dict(registration=sha(prior/'registration.json'),
         sources={f.relative_to(ROOT).as_posix():sha(f) for f in files},
         scope='Physical primary view only, both noise models, all known reference/current pairs. '
               'Localize first sight, tracking cycle, bank support, plane depth and foreground vetoes. '
               'No committed reference, new samples, interval, threshold change or authorization.'))
    result = dict(registration=sha(out/'registration.json'), rows={})
    try:
        with channel(pf.v.optical.PY,Path(__file__)) as ask:
            for mode in reg['criteria']['noise']:
                for name,rec in reg['ledger'].items():
                    series = station.packets(root/name/'station', rec['views'],0,mode)
                    cropped = [(im[224:736,384:896],z[224:736,384:896]) for f,im,z in series]
                    rows = [ask(series[0][0]['K'][2],[cropped[0],x]) for x in cropped[1:]]
                    result['rows'][mode+'_'+name] = rows
                    w = rows[0]['reference']
                    print(name,mode,w['seen'][0],w['banks'][0],w['cycle'][0],w['depth'][0],
                          [(r['current']['aperture'],r['current'].get('foreground')) for r in rows])
    except Exception:
        result['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'witness.json',result)


if __name__ == '__main__':
    if len(sys.argv)==1:
        worker()
    else:
        probe(Path(sys.argv[1]),Path(sys.argv[2]))
