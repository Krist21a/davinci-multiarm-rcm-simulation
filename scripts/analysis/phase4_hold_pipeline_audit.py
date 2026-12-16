"""Audit the overlap from monotonic timestamps without subtracting any time from the deadline."""
from statistics import median

from phase4_hold_transport_audit import (agrees,offline,predict,read,sha,emit,require,summarize as previous)


def clocks(meta):
    t = meta['ns']
    require(set(t)=={'guarded','captured','scheduled','checked','joined','final','entered','ready','end'}
            and all(type(v) is int and v>0 for v in t.values())
            and t['guarded']<t['captured']<t['scheduled']<t['checked']<=t['joined']<t['final']
            and t['captured']<t['entered']<t['ready']<t['end']<=t['joined']
            and t['final']*1.e-6==meta['elapsed_ms']
            and max(t['ready'],t['checked'])*1.e-6==meta['acquisition_ms']
            and (t['end']-t['ready'])*1.e-6==meta['live']['ms'],'invalid overlap timing')
    overlap = max(0,min(t['end'],t['checked'])-max(t['entered'],t['scheduled']))
    ns = dict(before=t['guarded'],shutter=t['captured']-t['guarded'],
              postcheck=t['checked']-t['scheduled'],convert=t['ready']-t['entered'],
              reader=t['end']-t['ready'],overlap=overlap,final=t['final']-t['joined'])
    ns['handoff'] = t['final']-sum(ns.values())+2*overlap
    require(ns['handoff']>=0,'negative uncovered time')
    return {k:v*1.e-6 for k,v in ns.items()}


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
        profile = clocks(meta)
        item = offline.inspect(live['current'] or live)
        matched = agrees(live,replay[tag],offline.pair(frames,tag))
        timely = elapsed<=200.
        if tag!='reference':
            ok = ok and matched and timely and item['good'] and details['rows'][tag]['counted']
            if not ok and stop is None:
                stop = tag
        rows[tag] = dict(profile=profile,ms=elapsed,acquisition_ms=acquisition,reader_ms=live['ms'],matched=matched,
                         timely=timely,action=item['action'],counted=tag!='reference' and ok,
                         lens_ms={k:1000*v for k,v in meta['shutter']['seconds'].items()})
    return dict(rows=rows,complete=ok and len(frames)==len(exp.ROLES),first_break=stop)


def summarize(exp,records,prior,motion):
    report = previous(exp,records,prior)
    rows = [s for v in records.values() for s in v['rows'].values()]
    keys = next(iter(rows))['profile']
    for row in rows:
        p = row['profile']
        require(abs(sum(p.values())-2*p['overlap']-row['ms'])<1.e-6
                and p['reader']==row['reader_ms'] and p['overlap']<=min(
                    p['postcheck'],p['convert']+p['reader'])+1.e-6,'unaccounted host time')
    baseline = read(exp.PREVIOUS/'summary.json')['clocks']['ms']['median']
    timing = (report['matched']==report['timely']==report['shots']==32 and motion['passed']
              and motion['static_passed']==8 and motion['shots']==motion['timely']==36
              and report['clocks']['ms']['median']<baseline)
    return dict(report,passed=report['passed'] and timing,timing_passed=timing,
                prior_median_ms=baseline,median_ms={k:median(s['profile'][k] for s in rows) for k in keys})


def score(exp,pin):
    offline.score(exp,pin)
    folder = exp.OUT/'hold'
    prior = read(folder/'summary.json')
    grades = read(folder/'scores.json')
    require(sha(folder/'scores.json')==prior['scores'] and prior['lock']==pin
            and list(grades)==exp.SLOTS,'changed independent review')
    records = {n:one(exp,n,grades[n]) for n in exp.SLOTS}
    report = summarize(exp,records,prior,read(exp.OUT/'audit/summary.json'))
    offline.control.verify(exp,read(folder/'start.json')['lock'])
    out = exp.OUT/'transport'
    out.mkdir(exist_ok=False)
    emit(out/'scores.json',records)
    emit(out/'summary.json',dict(report,scores=sha(out/'scores.json'),replay=sha(folder/'summary.json')))
    print({k:v for k,v in report.items() if k!='by_stop'},flush=True)
