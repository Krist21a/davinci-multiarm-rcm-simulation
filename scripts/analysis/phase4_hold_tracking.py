"""Post-lock diagnosis of native reference-to-near flow on the same P1 approach images."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import phase4_hold_chords as chord
from phase4_hold_chords import live,ROOT,audit,read,sha,check,emit
from phase4_hold_approach_audit import color,channel,host,visibility

ID = 'phase4_hold_tracking_v1'
OUT = live.DATA/ID
HOME = live.HOME/live.ID/'hold'
WORKER = ROOT/'scripts/learn/phase4_hold_flow.py'
PIN = 'bd99944270df48468ca92c1927149b29b7f47325d8915924ecb8bee17ad0d2c7'
TAGS = live.ROLES[1:]
STEPS = ('reference','current','cycle','agreement','depth')


def registration():
    source = read(HOME/'summary.json')
    material = live.HOME/chord.ID
    check(sha(HOME/'summary.json')==PIN==sha(live.OUT/'hold/summary.json')
          and sha(HOME/'scores.json')==source['scores'] and sha(HOME/'lock.json')==source['lock']
          and sha(material/'summary.json')=='3d888b15f0dfcbedf5722139ef660e8c45c4ec92e705971a049542c835cd9bd9'
          and sha(material/'scores.json')==read(material/'summary.json')['scores']
          and source['isolated']==8 and not source['passed'],'wrong controls')
    base = chord.registration(source['lock'])
    paths = [Path(__file__),Path(chord.__file__),WORKER,HOME/'summary.json',HOME/'scores.json',
             material/'summary.json',material/'scores.json']
    batch = read(live.OUT/'registration.json')
    sources = dict(batch['acquisition_sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(id=ID,sources=sources,slots=live.SLOTS,settings=color.SETTINGS,roles=list(TAGS),parent=PIN,
                optical=base['observer'],motion=base['motion'],
                method='After observing the 16 missing near results, retain the exact native frozen '
                       'HOLD reader, range and noise. Use the same twelve fixed global color responses '
                       'as before. Cache the first arrival tensor once per setting and trajectory. '
                       'Match the original reference bytes throughout. No replacements or commits. '
                       'Diagnostic rows following refusal stay isolated. Count columns remaining after '
                       'reference visibility, current visibility, <=1.5 px cycle, <=4 px position '
                       'agreement and depth. Compare to the measured control at all 28 pauses.',
                gates='Require exactly matching native actions, errors, MAD, usable rows and lifted '
                      'column counts where tracked. For one response require in_band 4/4 reference, '
                      '24/24 subsequent, all 28 <=200 ms including transformation, packet and inference, '
                      '8/8 READ references under the same setting. No image acquisition clock credit. '
                      'First refusal stops the effective count. Never combine settings across images. '
                      'No online control, new family or qualification.')


def sequence(ask,frames,lens):
    rows = {}
    origin = None
    for tag in TAGS:
        start = perf_counter_ns()
        pixels,meta = visibility.packet(frames[tag],lens,False)
        if origin is None:
            origin = pixels
        item = ask(host.K[2],[origin,pixels])
        rows[tag] = dict(item,meta=meta,ms=(perf_counter_ns()-start)*1.e-6)
    return rows


def acquire():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    files = {}
    batch = read(live.OUT/'registration.json')
    with channel(color.base.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in live.SLOTS:
            frames = audit.images(live,name,batch)
            data = [sequence(ask,frames,color.Response(v,.30)) for v in color.SETTINGS]
            path = OUT/(name+'.json')
            emit(path,data)
            files[path.name] = sha(path)
    check(plan==registration(),'changed inputs')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(rows):
    check(list(rows)==list(TAGS) and len({r['meta']['digest'] for r in rows.values()})==7,
          'short or repeated sequence')
    passed = True
    result = {}
    for tag,r in rows.items():
        flow,m = r['flow'],r['measurement']
        check((flow is None)==(tag=='arrival') and r['ms']>=0.,'wrong observation')
        if flow is not None:
            check(list(flow['surviving'])==list(STEPS),'wrong sequence of checks')
            prev = [4]*4
            for key,levels in flow['surviving'].items():
                check(len(levels)==4 and all(0<=q<=v for q,v in zip(levels,prev)),'invalid visibility')
                if key=='current':
                    check(all(q<=v<=4 for q,v in zip(levels,flow['raw_visible'],strict=True)),'invalid counts')
                prev = levels
        if m['action']=='in_band':
            check(len(m['rows'])>=3 and abs(m['e_out_mm'])<=.12 and 0.<=m['MAD_out_mm']<=.15,
                  'invalid measurement')
        passed = passed and m['action']=='in_band' and r['ms']<=200.
        result[tag] = dict(action=m['action'],error=m['e_out_mm'],mad=m['MAD_out_mm'],rows=m['rows'],
                           ms=r['ms'],continuing=passed,flow=flow)
    return result


def summarize(data):
    check(list(data)==live.SLOTS and all(len(d)==len(color.SETTINGS) for d in data.values()),'missing series')
    wide = read(color.ROOT/'validation/task'/color.ID/'scores.json')['0.3']
    settings = []
    for i,(setting,reference) in enumerate(zip(color.SETTINGS,wide,strict=True)):
        check(reference['setting']==setting,'wrong READ setting')
        runs = [d[i] for d in data.values()]
        check(all(list(run)==list(TAGS) for run in runs),'wrong stops')
        counts = [sum(r[t]['action']=='in_band' for r in runs) for t in TAGS]
        continuing = [sum(r[t]['continuing'] for r in runs) for t in TAGS]
        check(all(a>=b for a,b in zip(continuing,continuing[1:])),'restarted sequence')
        near = [r[t]['flow']['surviving'] for r in runs for t in TAGS[2:6]]
        columns = {k:[sum(f[k][j] for f in near) for j in range(4)] for k in STEPS}
        times = [v['ms'] for r in runs for v in r.values()]
        settings.append(dict(setting=setting,counts=counts,continuing=continuing,read=reference['refs'],
                             columns=columns,worst_ms=max(times),late=sum(t>200. for t in times),
                             passed=continuing==[4]*7 and max(times)<=200. and reference['refs']==8))
    return dict(settings=settings,passed=any(d['passed'] for d in settings),
                authority=False,qualification=False,new_families=0,online=False)


def score(pin):
    lock = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
          and registration()==read(OUT/'start.json') and list(lock['files'])==[n+'.json' for n in live.SLOTS]
          and all(sha(OUT/k)==v for k,v in lock['files'].items()),'wrong optical archive')
    batch = read(live.OUT/'registration.json')
    control = read(HOME/'scores.json')
    data = {}
    for name in live.SLOTS:
        frames = audit.images(live,name,batch)
        group = data[name] = []
        for setting,rows in zip(color.SETTINGS,read(OUT/(name+'.json')),strict=True):
            lens = color.Response(setting,.30)
            for tag,event in rows.items():
                check(visibility.packet(frames[tag],lens,False)[1]==event['meta'],'different exposure')
            group.append(assess(rows))
        for tag,current in group[0].items():
            old = control[name]['rows'][tag]
            check(all(old[k]==current[k] for k in ('action','error','mad','rows'))
                  and (tag=='arrival' or old['by_column']==current['flow']['surviving']['depth']),
                  'native flow did not reproduce')
    result = summarize(data)
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    for i,s in enumerate(result['settings']):
        print(i,s['counts'],s['continuing'],s['read'],[v[2] for v in s['columns'].values()],flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
