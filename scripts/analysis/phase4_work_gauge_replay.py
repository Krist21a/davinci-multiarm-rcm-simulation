"""Measure a progress-only WORK discrepancy veto on the eight known off-axis sequences."""
import argparse
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','learn','vision')]
import phase4_work_sequence_replay as original
from phase4_work_sequence_replay import ROOT,sha,read,write,require,archive,legacy,HOME,SLOTS,HISTORY
import phase4_work_gauge as gauge

OLD = '57a184161f7e136df4f223647142a36845005aca538221fa2d7d362c06b18ff0'
BIAS = HOME.parent/'phase4_wide_attribution_v1/summary.json'
BIND = '291cfbdb867f7821d8d08bee9a824ec0f6539257e08bb9be6cf3a00be54d6604'
FRAMES = [k for k in original.ORDER if k.endswith('work')]


def register(views):
    require(sha(HOME/'summary.json') == OLD and sha(BIAS) == BIND,'unknown comparison')
    prior = read(HOME/'summary.json')
    start = read(HOME/'start.json')
    require(prior['passed'] and sha(HOME/'scores.json') == prior['scores']
            and prior['lock'] == sha(HOME/'lock.json') and read(HOME/'lock.json')['start'] == sha(HOME/'start.json')
            and start == original.setup(views) and start['archive']['frames'] == FRAMES,'changed original')
    files = [Path(__file__),Path(gauge.__file__),Path(gauge.work.__file__),Path(gauge.window.__file__),
             Path(gauge.sensor.__file__),Path(gauge.sensor.first.__file__),Path(original.__file__),
             Path(archive.damage.__file__),Path(legacy.__file__),Path(archive.__file__),HISTORY,
             HOME/'summary.json',HOME/'start.json',HOME/'lock.json',HOME/'scores.json',BIAS,
             archive.PROOF/'summary.json']
    return dict(inputs=OLD,challenge=BIND,slots=SLOTS,frames=FRAMES,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                protocol='Eight known preparations in their original order. Use all 17 WORK photographs '
                'per sequence, with an independent isolated reader for each resolution. Measure actual '
                'visible far edge to exposed wall in camera metres using the pre-existing optical tip model. '
                'Use 13 times one minus the current Euclidean span divided by the first span, no fitting, '
                'rounding or clamping. First observation anchors the scale but cannot confirm UNCUT. '
                'No pose commands, depth truth, WORK prefix, REVIEW input, score or frame identifier in inference. '
                'Independent structure and jaw scoring only after lock. Require identical full and cropped '
                'measurements, 104/104 closed within 0.80 mm of structural prefix, zero scalar on 32 open '
                'and every loaded measurement within 200 ms including the input digest. Require 16 terminal '
                'observations to veto both old 7.415 and 7.600 mm values injected verbatim from another history '
                'and accept an exact numerical match. These are negative controls, never synchronous pairs. '
                'No bound on simulation rendering established, no classification of a residual connection, '
                'no control or qualification authority.')


def predict(folder,refs,reader,compact):
    reader.reset()
    meter = gauge.Gauge()
    records = []
    log = read(folder/'run.json')
    for key in FRAMES:
        pin = refs[key]['sha256']
        path = folder/(key+'.npz')
        require(sha(path) == pin,'wrong exposure')
        stamp = (log['aux'] if key.startswith('aux/') else log)['captures'][path.stem]['stamp']
        raw = legacy.sensor(path)
        data = gauge.window.crop(raw) if compact else tuple(np.ascontiguousarray(a) for a in raw)
        start = perf_counter_ns()
        digest = gauge.work.bridge.optics.fingerprint(data)
        call = reader.read(data)
        result,issue = None,None
        try:
            result = meter.observe(stamp,digest,call)
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError) as e:
            issue = type(e).__name__
        elapsed = (perf_counter_ns()-start)*1.e-6
        records.append(dict(key=key,stamp=stamp,source=pin,call=call,issue=issue,elapsed_ms=elapsed,
                            mm=None if result is None else result.mm))
    return records


def acquire(views,out):
    start = register(views)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    refs = read(HISTORY)
    files = {}
    for key,small in [('full',False),('compact',True)]:
        with gauge.channel(*archive.constants(),small) as reader:
            for name in SLOTS:
                path = out/(key+'_'+name+'.json')
                write(path,predict(views/name,refs[name],reader,small))
                files[path.name] = sha(path)
                print('sealed',key,name,flush=True)
    require(start == register(views),'source drift')
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


def verify(views,out,pin):
    lock = read(out/'lock.json')
    require(sha(out/'lock.json') == pin and lock['start'] == sha(out/'start.json')
            and read(out/'start.json') == register(views)
            and list(lock['files']) == [m+'_'+s+'.json' for m in ('full','compact') for s in SLOTS]
            and all(sha(out/k) == v for k,v in lock['files'].items()),'changed gauge evidence')


def summarize(records):
    require(list(records)==SLOTS and all([r['key'] for r in v]==FRAMES for v in records.values()),
            'wrong gauge schedule')
    rows = [r for seq in records.values() for r in seq]
    closed = [r for r in rows if r['jaw']=='closed']
    opened = [r for r in rows if r['jaw']=='open']
    ends = [r for r in closed if r['prefix']==9]
    errors = [abs(r['mm']-r['prefix']) for r in closed if r['mm'] is not None]
    accurate = sum(v<=.80 for v in errors)
    withheld = sum(r['mm'] is None for r in opened)
    matched = sum(r['equal'] and r['bound'] for r in rows)
    vetoes = sum(r['vetoes'] for r in ends)
    times = {k:max(r[k] for r in rows) for k in ('full_ms','compact_ms')}
    passed = (len(closed)==accurate==104 and len(opened)==withheld==32 and matched==136
              and len(ends)==16 and vetoes==32 and max(times.values())<=200.)
    return dict(n=len(rows),closed=len(closed),read=len(errors),accurate=accurate,no_open_scalar=withheld,
                matched=matched,terminal=len(ends),vetoes=vetoes,max_ms=times,passed=passed,
                max_error_mm=max(errors,default=None),new_families=0,qualification=False,motion_authority=False)


def score(views,out,pin):
    verify(views,out,pin)
    pair = read(BIAS)['millimetres']['probe_1_0']
    challenges = [pair[k][-1]['measured'] for k in ('mixed','independent')]
    slots = read(archive.PROOF/'summary.json')['slots']
    previous = read(HOME/'scores.json')
    data = {}
    for name,slot in zip(SLOTS,slots,strict=True):
        folder = views/name
        require(slot['name']==name and sha(folder/'run.json')==slot['run_sha256'],'changed role or sequence')
        log = read(folder/'run.json')
        controls = [v for v in previous[name] if v['role']=='work']
        series = [read(out/(kind+'_'+name+'.json')) for kind in ('full','compact')]
        meters = (gauge.Gauge(),gauge.Gauge())
        rows = data[name] = []
        for i,(key,ref,a,b) in enumerate(zip(FRAMES,controls,*series,strict=True)):
            require(a['key']==b['key']==key==ref['key'] and a['source']==b['source']
                    and a['stamp']==b['stamp'],'crossed work pair')
            jaw,_,_,side = legacy.labels(folder,log,key,a['source'])
            if i == 0:
                baseline = archive.damage.DamageBaseline(side['edges'])
            label = baseline.score(side['edges'])
            prefix = label['prefix_rows']
            require(archive.damage.exact_endpoint(label,prefix) and ref['prefix']==prefix,'changed endpoint')
            raw = legacy.sensor(folder/(key+'.npz'))
            stamp = (log['aux'] if key.startswith('aux/') else log)['captures'][Path(key).name]['stamp']
            proofs,valid,counts = [],[],[]
            for meter,item,inputs in zip(meters,(a,b),(raw,gauge.window.crop(raw)),strict=True):
                digest = gauge.work.bridge.optics.fingerprint(tuple(np.ascontiguousarray(x) for x in inputs))
                payload = item['call']['result'].copy()
                require(digest==payload.pop('digest') and item['stamp']==stamp
                        and 0. <= item['call']['ms'] <= item['elapsed_ms'],'wrong frame binding')
                proofs.append(payload)
                try:
                    value = meter.observe(stamp,digest,item['call'])
                except (ValueError,TypeError,KeyError,IndexError,ArithmeticError) as e:
                    require(type(e).__name__==item['issue'],'different refusal')
                    valid.append(False)
                    counts.append(0)
                    continue
                require(item['issue'] is None and item['mm']==(None if value is None else value.mm),
                        'different optical result')
                consistent = meter.conflict(stamp,digest,float(prefix)) == (jaw=='open')
                valid.append(payload['jaw']==jaw and consistent and (value is None)==(jaw=='open'))
                counts.append(sum(meter.conflict(stamp,digest,v) for v in challenges) if value else 0)
            rows.append(dict(key=key,jaw=jaw,prefix=prefix,mm=a['mm'],full_ms=a['elapsed_ms'],
                             compact_ms=b['elapsed_ms'],equal=proofs[0]==proofs[1] and a['mm']==b['mm'],
                             bound=all(valid),vetoes=min(counts) if all(valid) and prefix==9 else 0))
    result = summarize(data)
    verify(views,out,pin)
    write(out/'scores.json',data)
    write(out/'summary.json',dict(result,lock=pin,scores=sha(out/'scores.json')))
    print(sha(out/'summary.json'),result,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--views',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--lock')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    if args.check:
        print(register(args.views)['inputs'])
    elif args.lock:
        score(args.views,args.out,args.lock)
    else:
        acquire(args.views,args.out)
