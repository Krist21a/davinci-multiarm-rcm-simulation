"""Retrospective scorer-only reconstruction; no simulator or optical policy calls."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import s2o1_partial_v1_1 as old
from s2c_preflight_v3_4 import calibration
from s2c_optical_fsm_v3_6 import sweep_room
from seam_damage_v2 import DamageBaseline
from s2o1_partial_capture_v1 import tip_coordinate


PINS = {
    4: '6988dced861ec542a8f308d57e80f23186e8f3232a69cd84eb28b697d7ac5059',
    5: '4d50038c62b7982c5323fbf17f4f4b1b5eb99a9128af34328d9e8a7ec6e9d15d',
    6: 'ed454208abc00e0ace651b93085b12dd7f3a7d85cc1d53bfdbf84bd2387b1cb5',
    7: 'a2ebfd71b18c1e450e84ec4b9e89b379da90cb78b0f6a1f49e41b3ac767aa6cf',
}
OUT = old.OUT.with_name('s2o1_landing_v1')
PLAN = OUT/'registration.json'


def protocol():
    return dict(sources={str(i):p for i,p in PINS.items()}, script=old.sha(Path(__file__)),
        head=old.base.HEAD, unit='All executed closures v3.4 through v3.7 incl. failed trajectories, v3.6 zero online.',
        join='Close grip.source_tick -> open gate; preceding open grip.source_tick -> closed planning frame; intervening unique open tool_move q, verified by guarded tool readback (not a saved encoder sample).',
        actual='Calibrated FK at guarded q, nearest segment on same-open-shutter nodes[:,11:13] midline; fractional material row, not physical arc length.',
        world_intent='Recompute exact FSM world request tip + amount*d from closed planning shutter and last accepted UNCUT/BELOW_CERT. Report 3D tracking error and station difference on open nodes.',
        material_intent='Controller commands world coordinates, not an explicit material row. Operational nominal material intent = accepted review_mm + 1000*(world_request - closed_chart.front) dot closed_chart.direction. Assumes nominal 1 mm per row; not an exact inverse of the deformed chart. Report anchor registration separately.',
        outcomes='p95 absolute nominal material error <=0.25 mm is a retrospective feasibility screen, never a certificate. Also report signed errors, first/later and per-band, empirical phase outside inclusive [0.1,0.6], and actual independent partial damage at next post-bite exposure.',
        quantile='numpy linear, per closure; descriptive only, no episode-independence assumption',
        holdout_access=False, online_attempts=0, no_M7=True)


def run():
    assert old.read(PLAN)==protocol()
    model,_=calibration()
    result=[]; episodes=[]
    for version,pin in PINS.items():
        name=f's2c_closed_loop_v3_{version}'
        folder=old.OUT.parent/name
        manifest=old.read(old.base.checked(folder/'delivery_manifest.json',pin))
        hashes=manifest['online_external_sha256']
        if version==6:
            assert not hashes and manifest['status']=='OFFLINE_PREFLIGHT_HARD_STOP'
            continue
        store=old.base.EXT/f'markerless_stage2_s2c_v3_{version}'
        for i in range(10):
            def checked(name):
                key=f'ep{i}/{name}'
                return old.base.checked(store/key,hashes[key])
            e=old.read(checked('episode.json'))
            fs=e['frames'];events=e['events'];closes=[g for g in events if g['kind']=='grip' and not g['opened']]
            assert len(closes)==e['closures'] and e['attempt']==1
            episodes.append(dict(version=version,seed=e['job']['seed'],closures=len(closes)))
            if not closes:continue
            def scoring(f):
                key=f"scoring_{f['serial']:03d}.npz"
                assert f['scoring_sha256']==hashes[f'ep{i}/{key}']
                with np.load(checked(key),allow_pickle=False) as a:
                    return a['nodes'].reshape(14,24,3)[:,11:13].mean(1),a['edges']
            _,uncut=scoring(fs[0]);base=DamageBaseline(uncut)
            frames={f['tick']:f for f in fs}
            for n,g in enumerate(closes,1):
                end=frames[g['source_tick']]
                k=events.index(g)
                start_grip=next(x for x in reversed(events[:k]) if x['kind']=='grip')
                assert start_grip['opened'] and end['tag']=='open_closure_gate' and not end['closed']
                t0=start_grip['source_tick'];src=frames[t0]
                moves=[x for x in events[events.index(start_grip)+1:k] if x['kind']=='tool_move']
                assert len(moves)==1 and not moves[0]['closed'] and moves[0]['world_tick']==end['tick']
                q=moves[0]['q']
                cmd=[x for x in e['commands'] if x[1:3]==['setToolPose',2] and start_grip['world_tick']<=x[0]<end['tick']]
                assert len(cmd)==1 and cmd[0][3:]==q and src['closed'] and src['state']=='WORK'
                rev=next(x for x in reversed(events[:k]) if x['kind']=='review' and x['world_tick']<t0 and x['status'] in ('UNCUT','BELOW_CERT'))
                mm=0. if rev['status']=='UNCUT' else rev['primary_mm']
                o=src['decision'];c=o['chart'];t=o['tool']
                tip,jaw,hinge=map(np.asarray,[t['tip'],t['jaw'],t['hinge']])
                d,aim,limit,front=map(np.asarray,[c['direction'],c['aim'],c['limit'],c['front']])
                room=sweep_room(model.blade_local(),tip,jaw,hinge,d,limit)
                step=min(.003 if mm==0 else .002,.001*((9.5 if version==7 else 9.)-mm),float((aim-tip)@d),room-.00015)
                assert step>=.0002 and np.isfinite(step)
                world=tip+step*d;actual=model.pose(q)[:,3]
                centres,_=scoring(end);pre,_=scoring(src)
                station,lateral=tip_coordinate(centres,actual)
                requested,_=tip_coordinate(centres,world)
                anchor,_=tip_coordinate(pre,front)
                nominal=float(mm+1000*((world-front)@d))
                post=next(f for f in fs if f['tick']>=g['world_tick'] and f['closed'])
                _,edges=scoring(post);dm=base.score(edges)
                result.append(dict(version=version,seed=e['job']['seed'],band=e['job']['guide_band_m'],
                    bite=n,plan_tick=t0,gate_tick=end['tick'],post_tick=post['tick'],route=o.get('chart_route'),
                    prior_mm=mm,anchor_fk_material_mm=anchor,advance_mm=step*1000,
                    nominal_intent_mm=nominal,world_request_station=requested,fk_station=station,lateral_mm=lateral,
                    nominal_error_mm=station-nominal,tracking_station_error=station-requested,
                    world_tracking_mm=float(np.linalg.norm(world-actual)*1000),phase=station%1,
                    outside_window=not .1<=station%1<=.6,prefix=dm['prefix_rows'],farthest=dm['farthest_partial_row_end']))
    def stats(rows):
        def quant(key,absolute=False):
            a=[abs(r[key]) if absolute else r[key] for r in rows]
            return [float(v) for v in np.percentile(a,[0,50,95,100])] if a else []
        return dict(n=len(rows),nominal_signed=quant('nominal_error_mm'),nominal_abs=quant('nominal_error_mm',True),
            world_tracking=quant('world_tracking_mm'),outside=sum(r['outside_window'] for r in rows),
            partial=sum(r['farthest']>r['prefix'] for r in rows))
    pooled=stats(result)
    report=dict(registration=old.sha(PLAN),episodes=episodes,closures=result,quantiles=['min','median','p95','max'],
        pooled=pooled,by_version={v:stats([r for r in result if r['version']==v]) for v in PINS},
        by_band={str(b):stats([r for r in result if r['band']==b]) for b in old.BANDS},
        first=stats([r for r in result if r['bite']==1]),later=stats([r for r in result if r['bite']>1]),
        nominal_p95_screen=pooled['nominal_abs'][2]<=.25,holdout_access=False,no_M7=True)
    assert len(result)==sum(r['closures'] for r in episodes)
    old.put(OUT/'decision.json',report)
    old.put(OUT/'delivery_manifest.json',{p.name:old.sha(p) for p in (PLAN,OUT/'decision.json')})
    print(pooled,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='plan':
        OUT.mkdir();old.put(PLAN,protocol())
    elif sys.argv[1]=='score':
        run()
    else:
        raise ValueError('expected plan or score')
