"""Qualify one width-preserving recovery without using labels as optical inputs."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from replay_m5_v3_corridor_v4 import DATA, ROOT, NEW, checked, coded_sheet, digest, load, write
from replay_m5_v3_corridor_v4 import base_controls, manifest as v4_manifest
import m5_v3_corridor_v5 as candidate


ID = 'm5_v3_corridor_screen_v5'
PLAN = ROOT/f'config/task/{ID}.json'
V4 = DATA/'m5_v3_corridor_screen_v4'
OUTER = DATA/'m5_v3_positive_outer_v2'
CASES = ('nominal','exact_10mm')


def check_case(name, rgb, z, expected, *, owner=None, recovered=False, reason=None):
    if owner is None:
        r = candidate.measure(rgb,z,far=.3,sigma=0.)
    else:
        # Freeze a known degenerate ownership partition; masks/depth/colour and
        # every downstream path, bridge, and width check are real.
        with patch.object(candidate,'strips',return_value=owner.copy()):
            r = candidate.measure(rgb,z,far=.3,sigma=0.)
    actual = (r['verdict'],r['prefix_mm'])
    r7 = r['rows'][7] if len(r['rows'])>7 else {}
    recovery = r7.get('witness_method')=='adjacent_strips'
    reasons = (r['reason'],r7.get('reason'))
    passed = (actual==expected and (owner is None or recovery==recovered)
              and (reason is None or reason in reasons))
    return dict(name=name,expected=expected,actual=actual,reason=r['reason'],rows=r['rows'],passed=passed)


def squeezed():
    rgb,z = coded_sheet(9)
    cols = np.r_[0:8,18:30,40:48]
    rgb,z = rgb[:,cols],z[:,cols]
    yy,xx = np.indices(z.shape)
    owner = (yy//10).astype(np.int8)
    yline = 71 + (xx-8)//2
    band = owner==7
    owner[band] = np.where(yy[band]<=yline[band],6,8)
    slant = band&(xx>=9)&(xx<=18)&(yy==yline)
    owner[slant] = 7
    return rgb,z,owner


def controls():
    tests = base_controls(candidate.measure)
    rgb,z = coded_sheet(6)
    rgb[44,38],rgb[45,37] = (32,81,235),(32,81,235)
    z[44,38],z[45,37] = .13,.13
    tests.append(check_case('disconnected_diagonal_bank',rgb,z,('UNKNOWN',None)))
    rgb,z = coded_sheet(6)
    rgb[48:50,8:26],rgb[50:52,25:40] = (32,235,81),(80,81,235)
    z[48:50,8:26],z[50:52,25:40] = .13,.13
    tests.append(check_case('cross_row_shallow_bridge',rgb,z,('UNKNOWN',None)))
    rgb,z = coded_sheet(7)
    short = np.r_[0:60,67:130]
    tests.append(check_case('projected_short_terminal_open_strip',rgb[short],z[short],('BELOW',7)))
    rgb,z,own = squeezed()
    tests.append(check_case('squeezed_slant_open',rgb,z,('TARGET',9),owner=own,recovered=True))
    rgb,z,own = squeezed()
    rgb[73:77,8:12],rgb[73:77,15:20] = (32,235,127),(32,127,235)
    z[73:77,8:12],z[73:77,15:20] = .13,.13
    tests.append(check_case('squeezed_adjacent_ink_three_pixel_neck',rgb,z,('UNKNOWN',None),owner=own,
                            recovered=True,reason='no shared minimum-width through-depth across rows'))
    rgb,z,own = squeezed()
    rgb[73,8:14],rgb[74,14:20] = (32,235,127),(32,127,235)
    z[73,8:14],z[74,14:20] = .13,.13
    tests.append(check_case('squeezed_adjacent_ink_diagonal_bridge',rgb,z,('UNKNOWN',None),owner=own,
                            reason='eight-connected neighbouring-bank bridge vetoes recovery'))
    return tests


def manifest():
    plan = load(PLAN)
    prior_dec = V4/'decision.json'
    prior_reg = V4/'registration.json'
    outer_dec = OUTER/'decision.json'
    checked(prior_dec,plan['parent_decision_sha256'])
    checked(outer_dec,plan['outer_v2_decision_sha256'])
    old = load(prior_dec)
    checked(prior_reg,old['registration_sha256'])
    parent = load(prior_reg)
    if not old['qualified'] or parent!=v4_manifest():
        raise ValueError('unqualified or changed archived replay')
    inputs = [PLAN,prior_dec,prior_reg,outer_dec,Path(__file__).resolve(),
              ROOT/'scripts/vision/m5_v3_corridor_v5.py']
    outer = load(outer_dec)
    recent = []
    for case in CASES:
        folder = OUTER/case
        run, reg = folder/'run.json',folder/'registration.json'
        checked(run,outer['cases'][case]['run_sha256'])
        checked(reg,outer['cases'][case]['registration_sha256'])
        raw = load(run)
        checked(reg,raw['registration_sha256'])
        inputs += [run,reg]
        rows = [(name,m) for name,m in sorted(raw['captures'].items(),key=lambda x:x[1]['tick'])
                if m['fov_deg']==20]
        if (len(rows)!=5 or [m.get('closures') for _,m in rows]!=list(range(5))
                or not all(m['closed'] for _,m in rows)):
            raise ValueError('unregistered review sequence')
        recent.extend(dict(case=case,name=name,**{k:m[k] for k in ('sha256','file','closures','tick')})
                      for name,m in rows)
    return dict(protocol=plan,sources={p.relative_to(ROOT).as_posix():digest(p) for p in inputs},
                archived=parent['prior']['parent']['certificates'],recent=recent)


def predict(reg, frames):
    old,new = {},{}
    for r in reg['archived']:
        key,sigma = r['frame_sha256'],r['sigma']
        path = frames/r['frame']
        checked(path,key)
        if key in old:
            if old[key]['sigma']!=sigma:
                raise ValueError('unexpected registered noise')
            continue
        with np.load(path,allow_pickle=False) as f:
            z = f['depth']
            if sigma:
                rng = np.random.default_rng(np.random.SeedSequence([r['seed'],r['tick'],513]))
                z = z+rng.normal(0,sigma,z.shape)
            if (z.shape!=(1920,2560) or not np.array_equal(z,f['measured'])
                    or abs(f['hfov_rad'].item()-np.deg2rad(20))>1e-6):
                raise ValueError('native optics or noise mismatch')
            old[key] = dict(sigma=sigma,read=candidate.measure(f['rgb'],z,far=f['far'].item(),sigma=sigma))
    for r in reg['recent']:
        path = OUTER/r['case']/r['file']
        checked(path,r['sha256'])
        with np.load(path,allow_pickle=False) as f:
            if (f['depth'].shape!=(1920,2560)
                    or not np.isclose(f['focal'].item(),1280/np.tan(np.deg2rad(10)),rtol=0,atol=1e-6)):
                raise ValueError('recent exposure optics mismatch')
            key = r['case']+'/'+r['name']
            new[key] = candidate.measure(f['rgb'],f['depth'],far=f['far'].item(),sigma=0.)
    return dict(archived=old,recent=new)


def score(reg, predictions, tests):
    labels = {r['frame']:r for r in load(V4/'decision.json')['rows']}
    rows = []
    for r in reg['archived']:
        lab = labels[r['frame']]
        if lab['sha256']!=r['frame_sha256']:
            raise ValueError('wrong archive label')
        v = predictions['archived'][r['frame_sha256']]['read']
        got = [v['verdict'],v['prefix_mm']]
        mm = lab['structure_mm']
        expected = ['BELOW' if mm<9 else 'TARGET',mm] if 0<mm<=10 else ['UNKNOWN',None]
        rows.append(dict(frame=r['frame'],sha256=lab['sha256'],actual=got,legacy=lab['old'],v4=lab['new'],
                         structure_mm=mm,wrong_known=got[0]!='UNKNOWN' and got!=expected,
                         lost_legacy=lab['old'][0]!='UNKNOWN' and got!=lab['old'],
                         lost_v4=lab['new'][0]!='UNKNOWN' and got!=lab['new'],reason=v['reason']))
    v26 = [r for r in rows if r['frame'].startswith(NEW+'/')]
    recovered = len(v26)==2 and all(r['actual']==['BELOW',6] and r['structure_mm']==6 for r in v26)
    want = [('UNKNOWN',None),('BELOW',3),('BELOW',5),('BELOW',7),('TARGET',9)]
    recent = []
    for r in reg['recent']:
        v = predictions['recent'][r['case']+'/'+r['name']]
        got = (v['verdict'],v['prefix_mm'])
        recent.append(dict(**r,actual=got,expected=want[r['closures']],passed=got==want[r['closures']],
                           recovered_rows=[s['row'] for s in v['rows']
                                           if s.get('witness_method')=='adjacent_strips']))
    structural = load(OUTER/'decision.json')['cases']
    terminal_labels = all(structural[c]['prefix_rows']==structural[c]['farthest_row_end']==9 for c in CASES)
    stats = dict(records=len(rows),distinct_files=len(predictions['archived']),
                 legacy_known=sum(r['legacy'][0]!='UNKNOWN' for r in rows),
                 wrong_known=sum(r['wrong_known'] for r in rows),
                 lost_legacy=sum(r['lost_legacy'] for r in rows),lost_v4=sum(r['lost_v4'] for r in rows),
                 v26_recovered=recovered,synthetic_passed=sum(t['passed'] for t in tests),
                 recent_passed=sum(r['passed'] for r in recent),
                 terminal_distinct_files=len({r['sha256'] for r in recent if r['closures']==4}))
    if (stats['records'],stats['distinct_files'],stats['legacy_known'],len(tests),len(recent))!=(32,16,17,25,10):
        raise ValueError('incomplete controls or exposures')
    qualified = (not any(stats[k] for k in ('wrong_known','lost_legacy','lost_v4')) and recovered
                 and stats['synthetic_passed']==25 and stats['recent_passed']==10 and terminal_labels)
    return dict(qualified=qualified,authorizes_motion=False,summary=stats,rows=rows,recent=recent)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    reg = manifest()
    a.out.mkdir(exist_ok=False)
    seal, ctl, records = [a.out/f for f in ('registration.json','synthetic.json','predictions.json')]
    write(seal,reg)
    tests = controls()
    write(ctl,tests)
    if not all(t['passed'] for t in tests):
        raise SystemExit('synthetic gate failed: '+str([t['name'] for t in tests if not t['passed']]))
    preds = predict(reg,a.frames)
    write(records,preds)
    result = score(load(seal),load(records),load(ctl))
    write(a.out/'decision.json',dict(**result,registration_sha256=digest(seal),
                                    predictions_sha256=digest(records),synthetic_sha256=digest(ctl)))
    print(result['summary'],'qualified',result['qualified'])
