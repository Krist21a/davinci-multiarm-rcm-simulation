"""Read sealed preflight/mechanics results only; never grant access or read Q3 packets."""
from collections import Counter
from pathlib import Path

import numpy as np

import s2q1_reclose_mechanics_v1 as mech
import s2q3_read_preflight_v1_1 as pf


v=pf.v
OUT=pf.OUT.with_name('s2q3_release_check_v1')
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PINS={pf.MAN:'d537c61e6afa0251d81ae667c1f8b2ef188c8c930199cdb0f3f8bba16e7645f7',
      mech.MAN:'59a40f116c4049f4ecbd61696b172bb523d458136d819fa390d2d4dd17705a4b'}


def run():
    v.restrict(v.ROOT,v.EXT,[*PINS,pf.PROTO,pf.DEC,pf.PRED,pf.TH,mech.DEC,DEC,MAN],[DEC,MAN],[OUT])
    assert not OUT.exists()
    def sealed(parent,path):
        m=v.read(v.CHECK(parent,PINS[parent]))
        return v.read(v.CHECK(path,m['files'][v.KEY(path)]))
    opt=sealed(pf.MAN,pf.DEC);cfg=sealed(pf.MAN,pf.PROTO);lock=sealed(pf.MAN,pf.TH)
    predictions=sealed(pf.MAN,pf.PRED);mechanical=sealed(mech.MAN,mech.DEC)
    assert opt['predictions']==v.sha(pf.PRED) and opt['protocol']==v.sha(pf.PROTO)
    assert len(predictions['rows'])==len(opt['rows'])==128 and not predictions['error']
    references={};by_band={};refused=[];latency=[];scores=Counter()
    for row,result in zip(predictions['rows'],opt['rows'],strict=True):
        assert row['ep']==result['ep'];ref,now=row['frames'];key=str(result['band'])
        grp=by_band.setdefault(key,Counter());cls=result['cls'];grp[cls]+=1
        grp['composed_'+cls]+=int(now['certificate']);grp['head_clean_'+cls]+=int(result['estimate'] is not None and result['estimate']<lock['threshold'])
        latency.extend((ref['elapsed_ms'],now['elapsed_ms']))
        references.setdefault(ref['sha'],[]).append(bool(ref['committed']))
        if ref['committed']:
            assert result['agree'];scores['committed_and_reproduced']+=1
        else:
            assert ref['reply']['action']=='UNKNOWN' and ref['reply']['reason']=='no_aperture'
            assert now['reply']['action']=='stale' and result['estimate'] is None and not now['certificate']
            refused.append(row['ep']);scores['unbound_fail_closed']+=1
        if now['reply']['raw_action']=='TARGET_CERT':scores['raw_target_'+cls]+=1
    assert all(len(b)==2 and len(set(b))==1 for b in references.values())
    clean=v.q.p1.process_check()
    assert clean['ok'] and mechanical['complete'] and len(mechanical['rows'])==16
    assert sum(g['composed_partial'] for g in by_band.values())==0 and scores['raw_target_partial']>0
    assert np.max(latency)<=200 and len(refused)==14 and opt['status']=='PREFLIGHT_IDENTITY_FAIL'
    OUT.mkdir();v.put(DEC,dict(status='Q3_NOT_OPENED_PREFLIGHT_REFERENCE_BINDING',parents=PINS_AS_KEYS(),
        preflight=opt['status'],registered_release_rule=cfg['release'],sealed_threshold=lock['threshold'],
        metrology=dict(frames=len(latency),p50_p95_max_ms=np.percentile(latency,[50,95,100]).tolist(),counts=scores,by_band=by_band),
        refused_episodes=refused,distinct_reference_packets=len(references),refused_reference_packets=sum(not b[0] for b in references.values()),
        mechanics=mechanical['status'],samples_predicted=0,evaluation_groups_opened=0,development_groups_reserved=32,cleanup=clean,
        interpretation='Legitimate fail-closed READ reference refusal, not head drift on a bound frame. Original nonbinding release failure is preserved, not silently waived. Mechanical result disqualifies an online reclosure candidate, not a perception score. No Q3/Q4/P2 route verdict.'))
    v.put(MAN,dict(parents=PINS_AS_KEYS(),files={v.KEY(p):v.sha(p) for p in (Path(__file__).resolve(),DEC)}))
    print(v.sha(MAN))


def PINS_AS_KEYS():
    return {v.KEY(p):h for p,h in PINS.items()}


if __name__=='__main__':run()
