"""Locked diagnostic of first-shot colour integration on both intact and opened P1 exposures."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_entry_bind as live
from run_phase4_entry_bind import ROOT,HOME,DATA,check,sha,read,emit,origin,host,sensor
import phase4_wide_response as response
import phase4_triplet_read as triplet

ID = 'phase4_wide_response_v1'
OUT = DATA/ID
TRIPLET = HOME/'phase4_triplet_v1'
BIND = HOME/live.ID
CONTROL = '1d5e96445dc785051ae8aba0881f62fd9609ef907d83a893a3246778f41b54b1'
OLDER = 'b2b8a79fd70f831b2d468d85bef66d4359bdf753a069a1a67fccdc36653dbedf'


def plan():
    reg = read(BIND/'registration.json')
    old = read(TRIPLET/'summary.json')
    start = read(TRIPLET/'start.json')
    current = read(BIND/'audit/summary.json')
    check(sha(BIND/'audit/summary.json')==CONTROL and current['physical']==sha(BIND/'lock.json')==
          sha(live.OUT/'lock.json') and sha(BIND/'registration.json')==read(BIND/'lock.json')['registration.json']
          and read(live.PRIOR/'start.json')==origin.design()
          and sha(TRIPLET/'summary.json')==OLDER and old['matched']==40 and old['identical']==8
          and old['lock']==sha(TRIPLET/'lock.json') and read(TRIPLET/'lock.json')['start']==sha(TRIPLET/'start.json')
          and old['audit']==sha(TRIPLET/'audit.json') and old['scores']==sha(TRIPLET/'scores.json')
          and list(start['frames'])==list(triplet.rig.NAMES),'changed archive')
    inputs = [Path(__file__),Path(response.__file__),Path(triplet.__file__),
              BIND/'registration.json',BIND/'lock.json',BIND/'audit/summary.json',
              *[TRIPLET/(k+'.json') for k in ('start','lock','summary','scores','audit')]]
    sources = dict(reg['acquisition_sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in inputs})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'source mismatch')
    names = [root+'/'+n for root in ('origin','binding') for n in live.SLOTS]
    names += [n+'/'+str(i) for n in start['frames'] for i in range(5)]
    return dict(id=ID,names=names,sources=sources,methods=['fixed','integrated'],
                protocol='Use both known sets of four original-pose first exposures and all forty wide '
                'images of the paired stock triplets. Use each independently as a putative first image. '
                'Compare the fixed neutral 0.6 mapping with a single uniform separable binomial colour '
                'response before the same mapping. Alternate order. No depth change, retry, reference '
                'commitment, actuation or modification to the original optical decision. The 32 images '
                'taken after a closure must not be accepted as intact. Require all 16 intact references '
                'and zero opened references accepted, matching the eight prior entrance decisions in '
                'the control and no time >200 ms including preparation. Lock before scoring. A failure '
                'precludes use of the candidate in the next live entrance trial.')


def image(name):
    case,k = name.split('/')
    if case=='origin':
        meta,arrays = origin.images(k)[0]
        return meta,arrays,read(live.PRIOR/'scores.json')[k]['fixed']['wide']
    if case=='binding':
        lock = read(BIND/'lock.json')
        folder = live.OUT/k
        check(sha(folder/'run.json')==lock[k+'/run.json'],'changed first shot')
        item = read(folder/'run.json')['pair']
        with patch.object(sensor,'OUT',live.OUT),patch.dict(sensor.packet.VIEWS,live.camera.VIEWS):
            arrays = sensor.load(folder,'arrival',1,'wide',item['frames'],lock)
        return item,arrays[:2],item['wide']['action']
    key = f'wide/{int(k):03d}_review'
    meta = read(TRIPLET/'start.json')['frames'][case][key]
    return meta,triplet.paired.load(triplet.RAW/case,key,meta),None


def predict(protocol):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    results = {}
    with sensor.ADAPTER.run.__globals__['channel']() as pipe:
        for i,name in enumerate(protocol['names']):
            meta,(rgb,z),_ = image(name)
            R,t = sensor.validate_camera(meta)
            old = host.optics.fingerprint((rgb,z))
            results[name] = {}
            for mode in protocol['methods'][::1 if i%2==0 else -1]:
                check(pipe.request(dict(reset=True))==dict(reset=True),'dirty channel')
                start = perf_counter_ns()
                color = (response.mapped if mode=='fixed' else response.integrate)(rgb)
                digest = host.optics.fingerprint((color,z))
                row = host.wide_read(pipe,(color,z),(0,4),True,dict(R=R,t=t))
                elapsed = (perf_counter_ns()-start)*1.e-6
                check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False)
                      and old==host.optics.fingerprint((rgb,z)),'modified or committed exposure')
                results[name][mode] = dict(raw=old,digest=digest,row=row,elapsed_ms=elapsed)
    emit(OUT/'predictions.json',results)
    check(protocol==plan(),'changed while comparing')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summary(grades):
    check(len(grades)==48 and sum(g['intact'] for g in grades.values())==16,'incomplete comparison')
    modes = {}
    for mode in ('fixed','integrated'):
        yes = [g for g in grades.values() if g[mode]['action']=='UNCUT']
        modes[mode] = dict(intact=sum(g['intact'] for g in yes),opened=sum(not g['intact'] for g in yes),
                           maximum_ms=max(g[mode]['ms'] for g in grades.values()))
    ok = modes['integrated']
    return dict(modes=modes,passed=ok['intact']==16 and ok['opened']==0
                and max(v['maximum_ms'] for v in modes.values())<=200.,authority=False,
                new_families=0,qualification=False,committed=False)


def score(protocol,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==protocol and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')),'wrong predictions')
    results = read(OUT/'predictions.json')
    check(list(results)==protocol['names'],'wrong history')
    grades = {}
    for i,(name,pair) in enumerate(results.items()):
        meta,(rgb,z),prior = image(name)
        check(list(pair)==protocol['methods'][::1 if i%2==0 else -1] and
              (prior is None or pair['fixed']['row']['action']==prior),'changed reference comparison')
        item = grades[name] = dict(intact=prior is not None or name.endswith('/0'))
        for mode,raw in pair.items():
            color = (response.mapped if mode=='fixed' else response.integrate)(rgb)
            row = raw['row']
            check(raw['digest']==host.optics.fingerprint((color,z)) and raw['raw']==host.optics.fingerprint((rgb,z))
                  and row['reference'] is True and row['tag']=='review_ref' and row['state']=='READ'
                  and row['R']==meta['cam_R'] and row['t']==meta['cam_t'] and host.fsm.first_shot(row)
                  and 0<=row['wall_ms']<=row['ready_to_reply_ms']<=raw['elapsed_ms'],'changed input')
            item[mode] = dict(action=row['action'],reason=row.get('reason'),ms=raw['elapsed_ms'])
    stats = summary(grades)
    check(sha(OUT/'lock.json')==pin and plan()==protocol,'changed scoring inputs')
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--score')
    args = parser.parse_args()
    if args.score:
        score(plan(),args.score)
    else:
        predict(plan())
