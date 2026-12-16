"""Compare the independently sealed, uncached optical replay with the live auxiliary channel."""
import math
from statistics import median

import phase4_hold_approach_audit as offline
from phase4_hold_approach_audit import predict,read,sha,emit,require


def agrees(live,replay,origins):
    expected = [dict(i,source=m['digest']) for i,m in zip(replay['ids'],origins,strict=True)]
    return dict(replay,ids=expected,ms=0)==dict(live,ms=0)


def one(exp,name,details):
    frames = read(exp.OUT/name/'run.json')[exp.AUX]
    replay = read(exp.OUT/'hold'/(name+'.json'))['rows']
    require(list(frames)==list(replay)==list(details['rows'])==list(exp.ROLES[:len(frames)]),'wrong stops')
    rows = {}
    ok = True
    stop = None
    for index,(tag,meta) in enumerate(frames.items(),1):
        exp.validate(meta['shutter'],meta['sensor'],meta['stamp'],index,exp.old.control.ORDER.index(tag))
        live = meta['live']
        acquisition,elapsed = meta['acquisition_ms'],meta['elapsed_ms']
        require(0.<=live['ms'] and acquisition+live['ms']<=elapsed+1.e-6 and math.isfinite(elapsed),
                'incoherent acquisition clock')
        item = offline.inspect(live['current'] or live)
        matched = agrees(live,replay[tag],offline.pair(frames,tag))
        timely = elapsed<=200.
        if tag!='reference':
            ok = ok and matched and timely and item['good'] and details['rows'][tag]['counted']
            if not ok and stop is None:
                stop = tag
        rows[tag] = dict(ms=elapsed,acquisition_ms=acquisition,reader_ms=live['ms'],matched=matched,
                         timely=timely,action=item['action'],counted=tag!='reference' and ok,
                         lens_ms={k:1000*v for k,v in meta['shutter']['seconds'].items()})
    return dict(rows=rows,complete=ok and len(frames)==len(exp.ROLES),first_break=stop)


def summarize(exp,records,previous):
    require(list(records)==exp.SLOTS and len(records)==4,'missing case')
    items = [s for d in records.values() for s in d['rows'].values()]
    require(len(items)==previous['shots'] and items,'wrong exposure count')
    matched = sum(s['matched'] for s in items)
    timely = sum(s['timely'] for s in items)
    complete = sum(v['complete'] for v in records.values())
    profile = {key:dict(median=median(s[key] for s in items),maximum=max(s[key] for s in items))
               for key in ('ms','acquisition_ms','reader_ms')}
    by_stop = {}
    for tag in exp.ROLES:
        rows = [d['rows'][tag] for d in records.values() if tag in d['rows']]
        by_stop[tag] = dict(shots=len(rows),matched=sum(r['matched'] for r in rows),
                            timely=sum(r['timely'] for r in rows),in_band=sum(r['action']=='in_band' for r in rows),
                            continuing=sum(r['counted'] for r in rows))
    passed = previous['passed'] and matched==timely==len(items)==32 and complete==4
    return dict(passed=passed,motion=previous['motion'],shots=len(items),matched=matched,timely=timely,
                complete=complete,by_stop=by_stop,clocks=profile,live_auxiliary=True,
                qualification=False,authority=False,new_families=0)


def score(exp,pin):
    offline.score(exp,pin)
    folder = exp.OUT/'hold'
    prior = read(folder/'summary.json')
    grades = read(folder/'scores.json')
    require(sha(folder/'scores.json')==prior['scores'] and prior['lock']==pin
            and list(grades)==exp.SLOTS,'changed independent review')
    records = {n:one(exp,n,grades[n]) for n in exp.SLOTS}
    report = summarize(exp,records,prior)
    offline.control.verify(exp,read(folder/'start.json')['lock'])
    out = exp.OUT/'transport'
    out.mkdir(exist_ok=False)
    emit(out/'scores.json',records)
    emit(out/'summary.json',dict(report,scores=sha(out/'scores.json'),replay=sha(folder/'summary.json')))
    print(report,flush=True)
