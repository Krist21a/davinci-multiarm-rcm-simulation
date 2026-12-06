"""Stock-worker oracle for fail-closed reference behavior, calibration packets only."""
from pathlib import Path
import sys
import traceback

import s2q3_read_preflight_v1_1 as pf
import s2q3_release_check_v1 as check


old=pf.old
v=pf.v
NAME='s2q3_reference_equivalence_v1'
OUT=pf.OUT.with_name(NAME)
PROTO=pf.PROTO.with_name(NAME+'.json')
REG,START,DEC,MAN=[OUT/p.name for p in (pf.REG,pf.START,pf.DEC,pf.MAN)]
PIN='704f501bf9c65b00030762c629d01c7492c4abe9209de4762aba50d940a2d918'
SRC=[Path(__file__).resolve(),Path(check.__file__),Path(pf.__file__),Path(old.live.__file__),Path(old.live.runner.__file__),
     v.HERE/'s2c_online_perception_v3_6.py',v.HERE/'s2c_online_perception_v1.py']


def setup(mode):
    writes=[PROTO,REG] if mode=='plan' else [START,DEC,MAN]
    caps=v.restrict(v.ROOT,v.EXT,[*writes,check.MAN,check.DEC,pf.MAN,pf.PRED,pf.DEC,pf.TH,old.QM,v.q.PROTO,REG,PROTO],
        writes,[OUT] if mode=='plan' else [])
    ck=v.read(v.CHECK(check.MAN,PIN));receipt=v.read(v.CHECK(check.DEC,ck['files'][v.KEY(check.DEC)]))
    fm=v.read(v.CHECK(pf.MAN,ck['parents'][v.KEY(pf.MAN)]));rows=v.read(v.CHECK(pf.PRED,fm['files'][v.KEY(pf.PRED)]))['rows']
    decision=v.read(v.CHECK(pf.DEC,fm['files'][v.KEY(pf.DEC)]));assert receipt['refused_episodes']==[r['ep'] for r in rows if not r['frames'][0]['committed']]
    qm=v.read(v.CHECK(old.QM,v.qb.Q1));js=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))['jobs']
    groups={}
    for r in rows:
        if not r['frames'][0]['committed']:groups.setdefault(r['frames'][0]['sha'],[]).append(r['ep'])
    ids=[i for pair in groups.values() for i in pair]
    # Include one successful reference followed by an actual original TARGET on each class.
    for key in ('partial','clean'):
        ids.append(next(r['ep'] for r,tr in zip(rows,decision['rows'],strict=True) if tr['cls']==key and r['frames'][0]['committed']
            and r['frames'][1]['reply']['action']=='TARGET_CERT'))
    assert len(set(ids))==len(ids)==16 and all(js[i]['split']=='calibration' for i in ids)
    spec=dict(parent=PIN,sources={v.KEY(p):v.sha(p) for p in SRC},episodes=ids,protocol='All 14 legitimately unbound Q1 calibration episodes plus first bound raw target on each class. NEW independent process per episode; original unmodified v3.6 binary, no adapter/head, no ability to force commit. Same read-only noisy RGB-D reference and terminal, frozen synthetic warm, existing timed host and READ-reference commit. Replay all 16 once. The oracle is first-shot (not a live station). Require exact actions, raw actions, reasons, intervals, s_hat and commit, including rejected reference -> stale terminal; no timeouts, no missing or error. If oracle agrees, unbound is a verified reference refusal, not an adapter identity discrepancy. Preserve earlier failed unbound-coverage gate; use USER-approved Q3 class definition that refusals are UNKNOWN (never count correct clean or permit target); no changes to thresholds, gates, data or pipeline. Otherwise no Q3. Do not read evaluation files.')
    if mode=='run':assert v.read(v.CHECK(PROTO,v.read(REG)['protocol']))==spec
    return caps,qm,rows,spec


def run(mode):
    caps,qm,rows,spec=setup(mode);assert v.q.p1.process_check()['ok']
    if mode=='plan':
        assert not OUT.exists() and not PROTO.exists();OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO)));return
    v.put(START,dict(protocol=v.sha(PROTO)));data=[];err=None
    try:
        for i in spec['episodes']:
            oldrow=next(r for r in rows if r['ep']==i);e=dict(ep=i,frames=[]);data.append(e)
            pkt=old.packet_pair(caps,qm,i)
            with old.live.pipe() as p:
                for j,(f,img,z) in enumerate(pkt):
                    ref=j==0;r=old.live.timed(p.request,p,dict(state='READ',epoch=0,tick=f['tick'],K=f['K'],R=f['R'],t=f['t'],reference=ref),img,z)
                    if ref:
                        eligible=r['action']=='UNCUT'
                        assert p.request(dict(commit=eligible,state='READ',tick=f['tick']))==dict(committed=eligible)
                        assert eligible==oldrow['frames'][0]['committed']
                    target=oldrow['frames'][j]
                    same=f['sha256']==target['sha'] and all(r.get(k)==target['reply'].get(k) for k in
                        ('action','raw_action','reason','s_hat_mm','interval_mm','certificate'))
                    e['frames'].append(dict(sha=f['sha256'],action=r['action'],reason=r['reason'],match=same,ready_ms=r['ready_to_reply_ms']))
                    assert same and r['action']!='timeout'
    except Exception:err=traceback.format_exc()
    clean=v.q.p1.process_check()
    ok=not err and clean['ok'] and len(data)==16 and all(len(r['frames'])==2 for r in data)
    status='REFERENCE_REFUSAL_REPRODUCED' if ok else 'REFERENCE_EQUIVALENCE_NOT_DEMONSTRATED'
    v.put(DEC,dict(status=status,rows=data,error=err,cleanup=clean,protocol=v.sha(PROTO),start=v.sha(START),evaluation_access=False))
    v.put(MAN,dict(parent=PIN,status=status,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,DEC]}))
    print(status,len(data),err,v.sha(MAN))


if __name__=='__main__':run(sys.argv[1])
