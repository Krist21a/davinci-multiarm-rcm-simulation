"""Disaggregate frozen plane terminal-quality rejections on the previous 11 pairs."""
from collections import Counter
from pathlib import Path
import sys
import traceback

import numpy as np

import s2q3_entry_trace_v1 as parent


v=parent.v
NAME='s2q3_entry_quality_v1'
OUT=parent.OUT.with_name(NAME)
PROTO=parent.PROTO.with_name(NAME+'.json')
REG,START,DEC,MAN=[OUT/p.name for p in (parent.REG,parent.START,parent.DEC,parent.MAN)]
PIN='90418764b60851f28db1aaaa2a325d044f81a5132cfc78d61bc19a6258a9c436'
W=v.HERE/'s2q3_entry_quality_worker_v1.py'
SRC=[Path(__file__).resolve(),W,*parent.SRC]


def run(mode):
    writes=[REG,PROTO] if mode=='plan' else [START,DEC,MAN]
    caps=v.restrict(v.ROOT,v.EXT,[parent.MAN,parent.PROTO,parent.DEC,parent.d.old.QM,v.q.PROTO,PROTO,REG,*writes],writes,[OUT] if mode=='plan' else [])
    m=v.read(v.CHECK(parent.MAN,PIN));p=v.read(v.CHECK(parent.PROTO,m['files'][v.KEY(parent.PROTO)]));d=v.read(v.CHECK(parent.DEC,m['files'][v.KEY(parent.DEC)]))
    qm=v.read(v.CHECK(parent.d.old.QM,v.qb.Q1));js=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))['jobs']
    assert d['status']=='ENTRY_STATION_ATTRIBUTED' and d['cleanup']['ok'] and len(p['pairs'])==11
    for path in parent.SRC:v.CHECK(path,m['files'][v.KEY(path)])
    spec=dict(parent=PIN,pairs=p['pairs'],sources={v.KEY(x):v.sha(x) for x in SRC},scope='Exact prior matched train/calibration reference list and order. Reference-only reader, no changed fit, thresholds, geometry or control. Record all four nonexclusive predicates at return of original _station_depth: |fitted center depth - median local measured depth| >3mm, MAD of all residuals >1.5mm, MAD of retained residuals >1.5mm, and fewer than 5 retained absolute residuals <=3mm. Present failed bank and homologous passed control as pairs, both banks in raw evidence. Record signed differences and offset of support for attribution only; evidence of one-sided sampling alone does not prove a corrected depth or justify extrapolation. Exact parent sample counts, retained counts, per-bank acceptance and uncut decisions must match. No native depths, geometry IDs, new proposals or dev predictions. This is not an empirical online latency run; engineering wall time may overlap an independent simulation.')
    if mode=='plan':
        assert not OUT.exists() and not PROTO.exists();OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO)));return
    assert mode=='run' and v.read(v.CHECK(PROTO,v.read(REG)['protocol']))==spec
    v.put(START,dict(protocol=v.sha(PROTO)));rows=[];counts=Counter();err=None
    try:
        with parent.d.channel(v.optical.PY,W) as ask:
            for item in d['rows']:
                i=item['ep'];assert js[i]['split']==item['split'] in ('train','calibration')
                root,rec=v.input_receipt(caps,qm,dict(set='q1',ep=i));path=root/'sensors.json';caps.add(path)
                f=v.read(v.CHECK(path,rec['sensors']))[1]
                assert f['serial']==1 and f['role']=='review_ref' and f['sha256']==item['sha'] and f['file']=='sensor_001.npz'
                caps.add(root/f['file']);rgb,z=v.optical.d.algorithm.pixels(root,f)
                pkt=(rgb[224:736,384:896],z[224:736,384:896]);result=ask(f['K'][2],[pkt,pkt])
                assert result['uncut']==item['control'] and result['reason']==item['observed']['reason']
                for before,now in zip(item['observed']['plane'],result['banks'],strict=True):
                    assert (before['n'],before['keep'])==(now['n'],now['kept'])
                    assert (before['stage']=='fit_quality')==any(now['failed'].values())
                    counts.update(k for k,val in now['failed'].items() if val)
                rows.append(dict(ep=i,control=item['control'],sha=f['sha256'],result=result))
    except Exception:err=traceback.format_exc()
    status='PLANE_QUALITY_ATTRIBUTED' if not err and len(rows)==22 else 'PLANE_QUALITY_HARD_STOP'
    v.put(DEC,dict(status=status,protocol=v.sha(PROTO),start=v.sha(START),rows=rows,failed_predicates=counts,error=err,
        own_worker_exited=(err is None),new_simulator_processes=0,online_actions=0))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(x):v.sha(x) for x in [*SRC,PROTO,REG,START,DEC]}))
    print(status,counts,err,v.sha(MAN))


if __name__=='__main__':run(sys.argv[1])
