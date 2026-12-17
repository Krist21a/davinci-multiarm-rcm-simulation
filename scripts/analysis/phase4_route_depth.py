"""After the decision lock, separate rendered depth, sensor noise and inferred ray depth."""
from pathlib import Path
import numpy as np

import phase4_route_reference as study
from phase4_route_reference import ROOT,HOME,DATA,read,sha,check,emit,SLOTS,STUDIES,diag,original,WINDOW
import phase4_reference_edge as edge

ID = 'phase4_route_depth_v1'
PIN = '290a9960e0da421a82d1cca3922ab5daecfc5b8b559148f98159f86633b299c4'
BASE = HOME/study.ID
OUT = DATA/ID
probe = diag.experiment


def registration():
    r = read(BASE/'summary.json')
    lock = read(BASE/'lock.json')
    spec = read(BASE/'start.json')
    check(sha(BASE/'summary.json')==PIN and r['scores']==sha(BASE/'scores.json')
          and r['lock']==sha(BASE/'lock.json') and spec==study.registration()
          and lock==dict(start=sha(BASE/'start.json'),observations=sha(BASE/'observations.json')),
          'changed ray trace')
    check(sha(diag.PROBE/'summary.json')==read(diag.live.SPEC)['camera_probe']
          and sha(diag.PROBE/'lock.json')==sha(probe.OUT/'lock.json')==read(diag.PROBE/'summary.json')['lock']
          and read(diag.PROBE/'summary.json')['passed'],'unbound source pixels')
    files = [Path(__file__),Path(study.__file__),Path(edge.__file__),Path(edge.geometry.__file__),
             Path(edge.geometry.surface.__file__),Path(probe.__file__),diag.live.SPEC,
             diag.PROBE/'summary.json',diag.PROBE/'lock.json']
    files += [BASE/(k+'.json') for k in ('start','lock','observations','scores','summary')]
    sources = dict(spec['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,trace=PIN,
          design='Retrospective analysis only. A preliminary whole-frame comparison failed on all '
                 'eight images. Preserve every mismatch and never attribute whole frames to noise. '
                 'Report all rays for both readers. Require camera pose to 1e-8. Only for individual '
                 'pixels with exact RGB, validity and metric depth replay, split measured minus '
                 'predicted depth into the rounded stream contribution and witness minus predicted '
                 'depth. A pixel match does not establish identity of the original clean frame. '
                 'Use the independent step-144 intact geometry only for '
                 'surface attribution. Never pass raw depth to perception or change a decision. '
                 'No motion, new sample, qualification or alternate threshold.')


def decompose(item,depth,clean,hits,agreement):
    sites = original.sites(item)
    observed = []
    for point,(kind,mm) in zip(sites,hits,strict=True):
        x,y = point['sample']
        i,j = x-WINDOW.ORIGIN[1],y-WINDOW.ORIGIN[0]
        check(0<=i<512 and 0<=j<512 and point['measured']==float(depth[j,i])
              and 0.<depth[j,i]<.30 and 0.<clean[j,i]<.30,'missing measured depth')
        native = float(clean[j,i])*1000.
        noise = point['measured']*1000.-native
        bias = native-point['expected']*1000.
        delta = (point['measured']-point['expected'])*1000.
        check(abs(bias+noise-delta)<1.e-9 and (kind=='miss')==(mm is None),'depth decomposition')
        match = bool(agreement[j,i])
        observed.append(dict(pixel=[x,y],allowed=point['allowed'],label=point['label'],kind=kind,sheet_mm=mm,
                             matched=match,witness_mm=native if match else None,noise_mm=noise if match else None,
                             witness_minus_expected_mm=bias if match else None,difference_mm=delta))
    return observed


def one(trial,name,observations,trace):
    folder = trial.OUT/name
    lock = read(trial.OUT/'lock.json')
    for k in ('support.npz','run.json','result.json'):
        check(sha(folder/k)==lock[name+'/'+k],'changed mechanical data')
    seed,pair,images = diag.load(trial,name)
    check(seed==trace['live']['seed'] and pair['wide_hash']==trace['live']['digest']
          and pair['frames']['wide']['noise']==[1,0],'changed input stream')
    prior = probe.OUT/name
    raw = read(probe.OUT/'lock.json')
    check(sha(prior/'run.json')==raw[name+'/run.json'],'unverified source')
    stop = read(prior/'run.json')['stops']['arrival']
    R,t = diag.sensor.validate_camera(pair)
    pose = diag.sensor.validate_camera(stop['stations'][0])
    delta = max(float(np.max(np.abs(a-b))) for a,b in zip((R,t),pose,strict=True))
    source, = [f for f in stop['frames'] if f['role']=='wide' and f['mode']=='resident']
    check(delta<=1.e-8 and raw[name+'/sweep/'+source['file']]==source['sha256'],'wrong source')
    rgb,z = probe.frame(source,prior)
    replay = diag.replay(rgb,z,512,512,seed,0)
    errors = diag.compare(replay,images['wide'])
    rgb2,z2,v2 = images['wide']
    agreement = ((rgb2==replay[0]).all(2) & (z2.view('<u4')==replay[1].view('<u4')) & (v2==replay[2]))
    clean = z.view('<f4').reshape(512,512)[::-1]
    result = read(folder/'result.json')
    sample = result['monitor'][143]
    sheet = result['plain']['sheet']
    mesh = edge.geometry
    faces,counts = mesh.topology([])
    check(sample['time_s']==pair['stamp']==stop['stamp'] and result['plain']['skins']==counts==[1196,144]
          and result['support_sha256']==sha(folder/'support.npz'),'invalid surface witness')
    with np.load(folder/'support.npz',allow_pickle=False) as data:
        vertices = mesh.vertices(data['nodes'][143],[sheet['u'],sheet['v']],result['effective_grip']['layer_m'],
                                 sample['contacts'],data['tcp'][143])
    camera = (vertices-t)@R
    paths = {}
    for method,series in observations.items():
        row = series[trial.ID][name]
        points = [[p['sample'][0]-WINDOW.ORIGIN[1],p['sample'][1]-WINDOW.ORIGIN[0]]
                  for p in original.sites(row)]
        paths[method] = decompose(row,images['wide'][1],clean,mesh.cast(camera,faces,points),agreement)
    return dict(seed=seed,pose_delta=delta,source=source['sha256'],errors=errors,paths=paths)


def summary(records):
    check(list(records)==[t.ID for t in STUDIES] and all(list(s)==SLOTS for s in records.values()),
          'lost series')
    failed,counts = [],[]
    exact = matched = 0
    for study_id,cases in records.items():
        for name,r in cases.items():
            check(r['pose_delta']<=1.e-8 and set(r['errors'])=={'rgb','depth','valid'}
                  and all(type(v) is int and v>=0 for v in r['errors'].values())
                  and list(r['paths'])==list(study.METHODS),
                  'missing or misaligned witness')
            exact += int(not any(r['errors'].values()))
            for method,points in r['paths'].items():
                check(points,'missing path')
                counts.append(len(points))
                for p in points:
                    if p['matched']:
                        matched += 1
                        check(abs(p['noise_mm']+p['witness_minus_expected_mm']-p['difference_mm'])<1.e-9
                              and 0.<p['witness_mm']<300.,'wrong pixel attribution')
                    else:
                        check(p['noise_mm'] is p['witness_mm'] is p['witness_minus_expected_mm'] is None,
                              'unmatched pixel has attribution')
                    check(p['allowed']==(p['label'] in (0,2,3) and abs(p['difference_mm'])<=2.),'changed decision')
                    if not p['allowed']:
                        failed.append(dict(series=study_id,slot=name,method=method,**p))
    return dict(frames=8,exact_frames=exact,paths=len(counts),rays=sum(counts),matched_rays=matched,failed=failed,
                authority=False,qualification=False,new_families=0)


if __name__=='__main__':
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    observations,trace = [read(BASE/(k+'.json')) for k in ('observations','scores')]
    rows = {t.ID:{n:one(t,n,observations,trace[t.ID][n]) for n in SLOTS} for t in STUDIES}
    check(registration()==plan,'changed input')
    emit(OUT/'scores.json',rows)
    result = dict(summary(rows),start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json'))
    emit(OUT/'summary.json',result)
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)
