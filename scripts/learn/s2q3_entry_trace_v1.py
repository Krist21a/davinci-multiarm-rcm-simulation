"""Attribution of distinct failed reference packets and prespecified accepted controls."""
from collections import Counter
from pathlib import Path
import sys
import traceback

import numpy as np

import s2q3_refdiag_v1 as d


v=d.v
NAME='s2q3_entry_trace_v1'
OUT=d.OUT.with_name(NAME)
PROTO=d.PROTO.with_name(NAME+'.json')
REG,START,DEC,MAN=[OUT/p.name for p in (d.REG,d.START,d.DEC,d.MAN)]
PIN='76c430d9da5e0034ec299f9aab97acb43c9754fdfd75a63b2ab7f2237fe46869'
W=v.HERE/'s2q3_entry_worker_v1.py'
SRC=[Path(__file__).resolve(),W,v.HERE/'s2u3b1_planes.py',v.HERE/'s2u3b1_slit_reader_v5_1.py',*d.SRC]


def run(mode):
    writes=[REG,PROTO] if mode=='plan' else [START,DEC,MAN]
    caps=v.restrict(v.ROOT,v.EXT,[d.MAN,d.LOCK,v.q.PROTO,d.old.QM,PROTO,REG,*writes],writes,[OUT] if mode=='plan' else [])
    m=v.read(v.CHECK(d.MAN,PIN))
    prior=v.read(v.CHECK(d.LOCK,m['files'][v.KEY(d.LOCK)]))
    qm=v.read(v.CHECK(d.old.QM,v.qb.Q1));js=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))['jobs']
    seen={};controls=[];fail=[]
    for row in prior['rows']:
        i=row['ep'];j=js[i];base=row['calls'][0]
        assert j['split'] in ('train','calibration')
        if row['ref'] in seen:continue
        seen[row['ref']]=base['uncut']
        item=dict(ep=i,split=j['split'],band=j['guide_band_m'],sha=row['ref'])
        if base['uncut']:controls.append(item)
        elif base['witness']['stage']=='missing_entry_stations':fail.append(item)
    pairs=[]
    for f in fail:
        c=next(x for x in controls if (x['split'],x['band'])==(f['split'],f['band']))
        controls.remove(c);pairs.append([f,c])
    assert len(pairs)==11
    spec=dict(parent=PIN,pairs=pairs,sources={v.KEY(p):v.sha(p) for p in SRC},
        scope='Post-diagnostic attribution only. All unique baseline entry-station failures from the sealed train/calibration diagnostic plus first unused bound same-split/band reference as control in archive order. Only hashed serial1, only archived noisy RGB-D, no terminal, scorer, geometry truth, native depth, new sim, evaluation or holdout. No new decisions or routing. Trace actual calls of read_geometry and planes_with_quality -> _station_depth. Check row0 validity decomposes exactly into two visibility flags, cycle errors <=1.5, proximity of both endpoints to their predicted bank, and both plane fits. Report overlapping failures and per-bank sample counts/stages; controls must reproduce original uncut. No claim that any one failure can be fixed by weakening that predicate.')
    if mode=='plan':
        assert not OUT.exists() and not PROTO.exists();OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO)));return
    assert mode=='run' and spec==v.read(v.CHECK(PROTO,v.read(REG)['protocol'])) and v.q.p1.process_check()['ok']
    v.put(START,dict(protocol=v.sha(PROTO)));rows=[];err=None;counts=Counter()
    try:
        with d.channel(v.optical.PY,W) as ask:
            for pair in pairs:
                for is_control,item in enumerate(pair):
                    folder,rec=v.input_receipt(caps,qm,dict(set='q1',ep=item['ep']));ix=folder/'sensors.json'
                    caps.add(ix);f=v.read(v.CHECK(ix,rec['sensors']))[1]
                    assert f['file']=='sensor_001.npz' and f['role']=='review_ref' and f['sha256']==item['sha']
                    caps.add(folder/f['file']);img,z=v.optical.d.algorithm.pixels(folder,f);sl=np.s_[224:736,384:896]
                    result=ask(f['K'][2],[(img[sl],z[sl])]*2)
                    assert result['uncut']==result['valid0']==bool(is_control)
                    failures=[]
                    if not all(result['seen']):failures.append('visibility')
                    if max(result['cycle'])>1.5:failures.append('cycle')
                    if not all(result['near']):failures.append('bank_support')
                    for bank,x in enumerate(result['plane']):
                        if x is not None and x['stage']!='passed':failures.append(f"bank{bank}_{x['stage']}")
                    assert bool(failures)!=bool(is_control)
                    counts.update(failures);rows.append(dict(item,control=bool(is_control),observed=result,failed=failures))
    except Exception:err=traceback.format_exc()
    clean=v.q.p1.process_check();status='ENTRY_STATION_ATTRIBUTED' if not err and len(rows)==22 and clean['ok'] else 'ENTRY_TRACE_HARD_STOP'
    v.put(DEC,dict(status=status,error=err,rows=rows,failures=counts,protocol=v.sha(PROTO),start=v.sha(START),cleanup=clean))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,DEC]}))
    print(status,dict(counts),err,v.sha(MAN))


if __name__=='__main__':run(sys.argv[1])
