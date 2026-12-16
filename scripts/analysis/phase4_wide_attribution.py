"""Decompose genuine 150 mm range estimates on their actual predicted station segments."""
import argparse
from pathlib import Path
import numpy as np

import phase4_wide_bias as bias
from phase4_wide_bias import ROOT,PRIOR,STAGES,load,sha,require,emit,project,station,roll,MODE

RANGE = ROOT/'validation/task/phase4_range_v1'
TILT = ROOT/'validation/task/phase4_tilt_transfer_v1'
ORIGINAL = ROOT/'validation/task/phase4_wide_landmarks_v1'
CTX = 'f11d4c2ad5360f0a6b2d5e1eda747d2f3da687ee8f58ee6a516d254a203c8b57'
TILT_PIN = '9b5138b358f64729f7f0ed005195829581de2ede560e23d9b170c1ca30a81362'
RANGE_PIN = '94593c5cdd5e74f9eacadc8c57a0e8d86954a635ef0ef916b03782b51964605f'


def segment(obs,measured):
    # Use only neighbours in the valid sequence. A permitted final extrapolation is still bounded.
    indices = np.flatnonzero(obs['valid'])
    tip = np.mean(obs['lips'],axis=0)
    candidates = []
    for i,j in zip(indices,indices[1:]):
        centres = np.mean([obs['lifted'][i],obs['lifted'][j]],axis=1)
        uv = project(centres)
        a = uv[1]-uv[0]
        if a@a < .25:
            continue
        weight = 2.*(j-i)*a/(a@a)
        f = float((tip-uv[0])@a/(a@a))
        if not 0 <= f <= (1.08 if j == 5 else 1.):
            continue
        z0,z1 = centres[:,2]
        pos = float(2*i+2*(j-i)*(f/z1)/((1-f)/z0+f/z1))
        if abs(pos-measured) < .0001:
            candidates.append((int(2*i),int(2*j),uv[0],weight,pos))
    require(len(candidates)==1,'no unique match to measured geometry')
    return candidates[0]


def explain(xyz,view,obs,r,measured):
    require(r in STAGES and measured is not None and abs(obs['geometry_mm']-measured)<1.e-5,
            'unreproduced historical read')
    lo,hi,origin,weight,refit = segment(obs,measured)
    cam = (xyz[r]-np.asarray(view['t']))@np.asarray(view['R'])
    at_row = project(cam[[9,14]].mean(0))
    at_lips = project(cam[[11,12]]).mean(0)
    estimate = np.mean(obs['lips'],axis=0)
    bank = float(lo+(at_row-origin)@weight-r)
    physical = float((at_lips-at_row)@weight)
    front = float((estimate-at_lips)@weight)
    perspective = float(refit-(lo+(estimate-origin)@weight))
    residual = float(measured-refit)
    require(abs((bank+physical+front+perspective+residual)-(measured-r)) < 1.e-9,
            'displacements do not account for original read')
    return dict(stage=r,measured=measured,segment=[lo,hi],stations=bank,physical=physical,
                front=front,perspective=perspective,roundoff=residual,total=measured-r)


def tilt_record(tilt,name):
    case = load(TILT/'summary.json')['cases'][name]
    d = tilt/name
    require(sha(d/'result.json') == case['result_sha256'] and sha(d/'run.json') == case['run_sha256'],
            'changed tilt experiment')
    log = load(d/'run.json')
    frames = []
    for j,row in enumerate(log['wide']):
        f = row['views'][0]
        rec = log['captures'][row['key']]
        require(row['key'] == f'{2*j+1:03d}_review' and f['pose'] == [0.,4.5,.088]
                and sha(d/f['file']) == f['sha256'] and abs(f['K'][2]-bias.F)<1.e-8,'changed tilt sensor')
        bias.screen.optics.aligned(f,rec['stamp'],rec)
        frames.append(dict(row,stamp=rec['stamp']))
    require(len(frames)==5,'incomplete tilt comparison')
    return dict(views=frames,result_sha256=case['result_sha256'])


def plan(root,tilt,previous):
    reg = load(PRIOR)['ledger']
    require(sha(PRIOR)==roll.PIN and sha(ORIGINAL/'summary.json') == CTX
            and sha(RANGE/'summary.json') == RANGE_PIN and sha(TILT/'summary.json') == TILT_PIN
            and load(RANGE/'summary.json')['sha256'] == sha(RANGE/'read.json')
            and load(RANGE/'read.json')['registration'] == sha(RANGE/'registration.json')
            and load(RANGE/'registration.json')['registration'] == roll.PIN
            and sha(previous/'lock.json') == load(ORIGINAL/'summary.json')['lock']
            and sha(previous/'pose_09.json') == load(previous/'lock.json')['files']['pose_09.json']
            and sha(previous/'pose_00.json') == load(previous/'lock.json')['files']['pose_00.json'],
            'unverified observations')
    require({k:sha(ROOT/k) for k in load(ORIGINAL/'registration.json')['sources']}
            == load(ORIGINAL/'registration.json')['sources'],'changed landmark pipeline')
    for name,r in reg.items():
        bias.screen.views(root,name,r)
        require(all(sha(root/name/'station'/v['views'][0]['file']) == v['views'][0]['sha256']
                    for v in r['views']),'changed first camera')
    return dict(coordinates=CTX,range=RANGE_PIN,tilt=TILT_PIN,source=sha(Path(__file__)),
                tilted={name:tilt_record(tilt,name) for name in reg},
                design='Use the four stock and four previously tilted trajectories only. Repeat the first and '
                'current optical operands for the archived 150 mm independent-first/correlated-later protocol. '
                'Compare the original all-independent 150 mm operands from the preceding sealed file. '
                'Keep all subjects. Explain each historical numerical read only if the reference was accepted '
                'and the same scalar can be reconstructed within 0.0001 mm on one unique valid segment. '
                'On the original estimated segment, split the signed error into projected true bank row, '
                'physical lip offset, inferred lip offset and inverse-depth perspective correction. '
                'No clipping or correction of any signal or action. Separately compare 300 mm all-independent '
                'geometry on the two physical mounts using the same local axis metric across all stages. '
                'Report four intact counts, optical support and displacement for each, no fitting, controller '
                'or acceptance. Never substitute a tilt observation for a denied original.')


def collect(root,tilt,reg):
    def frame(packet,far):
        _,im,z = packet
        a = z[roll.CROP]
        return im[roll.CROP],np.where(a>far,np.float32(0),a)
    results = {}
    with bias.channel(bias.screen.pf.v.optical.PY,bias.WORKER) as ask:
        for name,rec in load(PRIOR)['ledger'].items():
            d = root/name/'station'
            old = station.packets(d,rec['views'],0,'original_correlated_dropout')
            old[0] = station.packets(d,rec['views'][:1],0,MODE)[0]
            other = station.packets(tilt/name,reg['tilted'][name]['views'],0,MODE)
            item = results[name] = {}
            for method,seq,far in (('mixed',old,.15),('tilted',other,.30)):
                obs = []
                for shot in seq[1:]:
                    ref,after = ask(bias.F,[frame(seq[0],far),frame(shot,far)])
                    if not obs:
                        obs.append(ref)
                    require(ref == obs[0],'unrepeatable reference')
                    obs.append(after)
                item[method] = obs
    return results


def audit(root,tilt,previous,positions,reg):
    historical = load(RANGE/'read.json')['rows']['0.15']
    primary = load(previous/'pose_09.json')
    flat = load(previous/'pose_00.json')
    independent = {r['name']:r for r in load(ORIGINAL/'offsets.json') if r['group']=='range150'}
    require(load(ORIGINAL/'summary.json')['offsets'] == sha(ORIGINAL/'offsets.json'),'changed independent report')
    details,comparisons = {},{}
    for name,rec in load(PRIOR)['ledger'].items():
        here = positions[name]
        control,turned = bias.material(root/name,rec),bias.material(tilt/name,reg['tilted'][name])
        ref = historical[name][0]['committed']
        require(ref == here['mixed'][0]['intact'] == primary[name][0]['intact'] == independent[name]['intact']
                and ref == (historical[name][0]['reply']['action']=='UNCUT')
                and all(row['sha']==f['views'][0]['sha256']
                        for row,f in zip(historical[name],rec['views'],strict=True)),'wrong historical pair')
        audit = comparisons[name] = {}
        for mount,items,data,shots in (('original',rec,control,flat[name]),
                                       ('tilted',reg['tilted'][name],turned,here['tilted'])):
            audit[mount] = dict(intact=shots[0]['intact'],entry=shots[0]['entry'],rows=[
                bias.offsets(data[j][0],items['views'][j]['views'][0],shots[j],r)
                for j,r in enumerate(STAGES,1)])
        if not ref:
            require(all(t['reply'].get('s_hat_mm') is None for t in historical[name]),'uncommitted value')
            continue
        details[name] = {}
        for method,obs in [('mixed',here['mixed']),('independent',primary[name])]:
            rows = []
            for j,r in enumerate(STAGES,1):
                val = (historical[name][j]['reply']['s_hat_mm'] if method=='mixed'
                       else independent[name]['measures'][j-1]['raw_mm'])
                measured = explain(control[j][0],rec['views'][j]['views'][0],obs[j],r,val)
                rows.append(dict(measured,broken=control[j][1]))
            details[name][method] = rows
    require(len(details)==1,'wrong original reference count')
    return dict(millimetres=details,comparison=comparisons)


def run(root,tilt,previous,out):
    reg = plan(root,tilt,previous)
    out.mkdir(exist_ok=False)
    emit(out/'start.json',reg)
    emit(out/'landmarks.json',collect(root,tilt,reg))
    emit(out/'lock.json',dict(start=sha(out/'start.json'),positions=sha(out/'landmarks.json')))
    seal = sha(out/'lock.json')
    print('locked',seal,flush=True)
    result = audit(root,tilt,previous,load(out/'landmarks.json'),reg)
    require(reg == plan(root,tilt,previous) and sha(out/'lock.json') == seal
            and load(out/'lock.json') == dict(start=sha(out/'start.json'),positions=sha(out/'landmarks.json')),
            'changed positions')
    emit(out/'summary.json',dict(lock=seal,new_families=0,online=False,motion_authority=False,**result))
    print(sha(out/'summary.json'))
    for pair in result['millimetres'].values():
        for key,values in pair.items():
            print(key,values[-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','tilt','previous','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    run(args.root,args.tilt,args.previous,args.out)
