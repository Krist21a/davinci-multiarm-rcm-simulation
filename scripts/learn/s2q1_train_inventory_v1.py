"""Release training-only supervision after Q1 seal. No calibration or evaluation access."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

import s2q1_pilot_v1 as q
from s2o1_temporal_io_v1_4 import restrict
from seam_damage_v2 import DamageBaseline, within_envelope


OUT=q.OUT.with_name('s2q1_train_inventory_v1')
SELF=Path(__file__).resolve()
REG=OUT/'registration.json'
TABLE=OUT/'training_rows.json'
RESULT=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PROTO_PIN='5f5fc9cae614fad705e199041524f751061551645fa4c8d1f3e6e51c5cea8c3b'
SEAL=q.OUT/'delivery_manifest.json'


def access(plan):
    allowed=[q.PROTO,q.OUT/'registration.json',REG]
    if not plan:allowed.extend((SEAL,q.OUT/'decision.json',q.OUT/'scan_receipt.json',TABLE,RESULT,MAN))
    permits=restrict(q.ROOT,q.EXT,allowed,[REG] if plan else [TABLE,RESULT,MAN],[OUT] if plan else [])
    p=q.read(q.CHECK(q.PROTO,PROTO_PIN))
    assert q.read(q.OUT/'registration.json')['protocol']==PROTO_PIN and p['jobs']==q.jobs()
    # Even a programming mistake adding a capability must not admit an evaluation label.
    js=p['jobs']
    def protect(event,args):
        if event not in ('open','os.scandir','os.listdir') or not isinstance(args[0],(Path,str,bytes)):return
        path=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
        if path.is_relative_to(q.STORE):
            parts=path.relative_to(q.STORE).parts
            if not parts or not parts[0].startswith('ep') or not parts[0][2:].isdigit():
                raise PermissionError('no enumeration')
            index=int(parts[0][2:])
            if index>=len(js) or js[index]['split']!='train' or path.name=='episode.json':
                raise PermissionError('only training sensor index and independent edge tables are released')
    sys.addaudithook(protect)
    return permits,js


def register():
    access(True);assert not OUT.exists();OUT.mkdir()
    q.put(REG,dict(protocol=PROTO_PIN,script=q.sha(SELF),
        release='Only after Q1_ACQUIRED_LABELS_UNOPENED with full cleanup. Entire 48 training families only. No episode.json, calibration/evaluation sidecars, optical predictions or other-split labels. No head training or threshold selection.',
        counts='Enumerate all four actual post-bite classes and both target views on all 384 training episodes. The 192 designated contrasts are matched only within the same family, band and row; opposite (r-1,r)/(r,r) and <=0.15 mm FK, pairwise same precontrast history/views. Other statuses retained. Min two usable contrast pairs per training band and designated row. Do not use phase, family, FK, IDs or labels as inputs to an optical model.',
        unit='Episodes are not 4 independent observations because they have four successive bites. Shared-prefix rows in two paired members are not two independent examples.',holdout_access=False,no_M7=True))


def classification(row,prefix,far):
    if (prefix,far)==(row-1,row):return 'partial'
    if (prefix,far)==(row,row):return 'clean'
    return 'next_partial' if (prefix,far)==(row,row+1) else 'other'


def release():
    permits,js=access(False);reg=q.read(REG)
    assert reg['script']==q.sha(SELF) and reg['protocol']==PROTO_PIN
    m=q.read(SEAL)
    def locked(path):return q.read(q.CHECK(path,m['files'][q.KEY(path)]))
    assert m['files'][q.KEY(q.PROTO)]==PROTO_PIN and m['status']=='Q1_ACQUIRED_LABELS_UNOPENED'
    d=locked(q.OUT/'decision.json');s=locked(q.OUT/'scan_receipt.json')
    assert d['complete']==768 and d['cleanup']['ok'] and d['verified_same_histories']==384 and not d['check_labels_released']
    out=[];families=defaultdict(list);counts=Counter()
    for i,j in enumerate(js):
        if j['split']!='train':continue
        r=s['attempts'][i];p=q.STORE/f'ep{i:03d}'
        permits.update(p/n for n in ('receipt.json','sensors.json','packet_hashes.json',q.MECHANICS))
        rec=q.read(q.CHECK(p/'receipt.json',m['episode_receipts'][str(i)]))
        assert r['index']==i and r['returncode']==0 and rec['outcome']=='complete' and all(r[k]==v for k,v in rec.items())
        hs=q.read(q.CHECK(p/'packet_hashes.json',rec['packets']));fs=q.read(q.CHECK(p/'sensors.json',rec['sensors']))
        assert len(hs)==len(fs)==10
        actual=None
        for serial in range(10):
            f=hs[serial];assert f['scorer']==f'scorer/edges_{serial:03d}.npz'
            path=p/f['scorer'];permits.add(path)
            with np.load(q.CHECK(path,f['scorer_sha256']),allow_pickle=False) as npz:edges=npz['edges']
            if serial==0:baseline=DamageBaseline(edges)
            dm=baseline.score(edges);assert within_envelope(dm,9)
            if serial%2==0:
                work_edges=edges
                continue
            assert np.array_equal(edges,work_edges)
            if serial==1:continue
            row=q.ROWS[serial//2-1];pre,far=dm['prefix_rows'],dm['farthest_partial_row_end']
            cls=classification(row,pre,far)
            counts[(row,cls)]+=1
            out.append(dict(episode=i,family=j['family'],row=row,prefix=pre,farthest_touched=far,cls=cls,
                designated=row==j['contrast_row'],work=fs[serial-1]['sha256'],review=fs[serial]['sha256'],
                previous_review=fs[serial-2]['sha256'],uncut_review=fs[1]['sha256']))
            if row==j['contrast_row']:actual=cls
        assert actual is not None
        with np.load(q.CHECK(p/q.MECHANICS,rec['mechanics']),allow_pickle=False) as z:
            families[j['family'],i%4,j['contrast_row']].append((i,actual,float(z['fk']),str(z['history']),z['K'],z['R'],z['t']))
    assert len(out)==1536 and len(families)==192
    pairs=[];audit=[];matched=Counter()
    for (g,b,row),members in sorted(families.items()):
        a,v=members
        assert a[3]==v[3] and np.array_equal(a[4],v[4]) and all(np.allclose(a[k],v[k],rtol=0,atol=1e-7) for k in (5,6))
        dist=abs(a[2]-v[2]);opposite={a[1],v[1]}=={'partial','clean'}
        audit.append(dict(family=g,band=q.BANDS[b],row=row,episodes=[a[0],v[0]],classes=[a[1],v[1]],fk_mm=dist))
        if opposite and dist<=.15:
            partial,clean=(a,v) if a[1]=='partial' else (v,a)
            pairs.append(dict(family=g,band=q.BANDS[b],row=row,partial=partial[0],clean=clean[0],fk_mm=dist))
            matched[row,b]+=1
    strata=[dict(row=row,band=q.BANDS[b],pairs=matched[row,b]) for row in (5,7,9) for b in range(4)]
    gate=all(a['pairs']>=2 for a in strata)
    q.put(TABLE,dict(training_only=True,rows=out,pairs=pairs,audit=audit))
    q.put(RESULT,dict(status='Q1_TRAIN_PAIRS_AVAILABLE' if gate else 'Q1_INCONCLUSIVE_TRAIN_PAIRS',
        acquisition_manifest=q.sha(SEAL),registration=q.sha(REG),table=q.sha(TABLE),episodes=384,shutters_paired_by_bite=len(out),
        designated_mechanical_pairs=len(families),matched=len(pairs),strata=strata,
        counts_by_row={row:{k:counts[row,k] for k in ('partial','clean','next_partial','other')} for row in q.ROWS},
        calibration_labels_opened=False,evaluation_labels_opened=False,holdout_access=False,no_M7=True))
    q.put(MAN,dict(status=q.read(RESULT)['status'],acquisition_manifest=q.sha(SEAL),
        files={q.KEY(p):q.sha(p) for p in (SELF,REG,TABLE,RESULT)}))
    print(q.read(RESULT)['status'],len(pairs),q.sha(MAN),flush=True)


if __name__=='__main__':
    {'register':register,'release':release}[sys.argv[1]]()
