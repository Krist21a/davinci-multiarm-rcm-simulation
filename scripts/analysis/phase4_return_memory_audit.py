"""Lock causal image-only history estimates before inspecting any new mechanical score."""
import argparse
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_return_views_review as review
from phase4_return_views_review import run,live
import phase4_shaft_transfer_audit as shaft
import phase4_stationary_support_audit as support
import phase4_dual_confirmation_audit as dual
import phase4_return_memory as eye
from phase4_shaft_transfer_audit import ROOT,HOME,DATA,read,check,sha,emit,lock,SLOTS

ID = 'phase4_return_memory_v1'
OUT = DATA/ID
LARGE = 'phase4_dual_confirmation_v2'
PAIRED = run.IDS
HISTORY = (*shaft.GROUPS,LARGE)
PINS = {
    shaft.ID:'3ca3b54e8a988176fcbaabc85f82c5d3eb9a138df9dea7b40942fc1644318f40',
    support.ID:'b083c4afe1aa42d55333e814ceec4d7391567a245a9a8221c71ee62af3e9a7ff',
    LARGE+'/dual':'357e1338d826863040348bcccd77053101137b2809fc20b1a63ddb77ea09a479',
    LARGE+'/recovery':'d2222fb6865e0a858f151c46c54bd05a917730a11a9ffbbc635cab5d2fa5565b',
    shaft.BALANCE.name:'f8bfc58c594b865934efaede57aa0537f2f320b56d1a11a6971a661c5ebdba48',
    shaft.past.ID:'93a608f3177c5b1103b85d6373dd95c678ab0e90b2fb2c5bb47bd1a2246fdcb6'}
LENS = ROOT/'config/task'/(LARGE+'.json')


def plan():
    cfg = read(LENS)
    parents = {}
    for k,pin in PINS.items():
        group = HOME/k
        check(sha(group/'summary.json')==pin,'unknown baseline')
        parents[k] = read(group/'summary.json')
    p = parents[support.ID]
    for group,pin in ((shaft.OUT,parents[shaft.ID]['history_lock']),(support.OUT,p['lock']),
                      (support.OUT/'paired',p['fresh']),(DATA/LARGE/'dual',parents[LARGE+'/dual']['lock'])):
        check(sha(group/'lock.json')==pin and read(group/'lock.json')==lock(group),'different visual record')
    check(sha(LENS)=='ab610a5240f5bdc2a43ca7b9c2af2fb9a4c9045604ad0141753d62127c9b871f'
          and parents[LARGE+'/recovery']['physical']==sha(DATA/LARGE/'lock.json')
          and sha(run.SPEC)==run.PIN and read(shaft.OUT/'start.json')==shaft.plan()
          and shaft.FIT[-1]==run.parent.ID,'changed study inputs')
    paths = [Path(__file__),LENS,run.SPEC,*(Path(m.__file__) for m in
             (run,review,run.audit,shaft,shaft.eye,dual,dual.session,dual.session.reader,shaft.past,
              shaft.past.eye,eye,live.base,live.eye,support,support.reader,support.eye,support.eye.uncertainty))]
    return dict(id=ID,prior=PINS,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        paired=list(PAIRED),historical=list(HISTORY),methods=list(eye.METHODS),tests=list(eye.TESTS),
        radii=cfg['radii'],design='Development. Old series have been seen. Seal the complete historical '
        'evaluation before reading either paired series. All consecutive synchronized views only. '
        'Compare HD-left/wide-right frozen interval and calibrated monotone outline sum, with '
        'outward-only and bidirectional optical return abstentions. Compare local evidence, local '
        'plus calibrated tools and width, their history vetoes and intersections. No signal grants '
        'motion. Never fill missing sides. Compare apparent right lip versus right tool separately '
        'from the full and local material chords. For both new series fit on the two original command '
        'banks excluding the entire stress series and all matching wide pairs. Measure path recognition '
        'and width independently. Check 382 against both physical tool positions within 0.01 mm. '
        'Report all endpoints, complete paths and duplicate histories including prior stress replay. '
        'No threshold fitting, no observer tuning and no retuning of the parent controls.')


def evaluate(rows):
    prefix = []
    outputs = []
    seen = set()
    first = None
    for row in rows:
        ids = row['images']
        check(len(ids)==len(set(ids))==5 and not seen.intersection(ids[3:]) and
              (not first or first==ids[:3]) and (not outputs or row['tick']>outputs[-1]['tick']),
              'duplicate, staggered or stale exposure')
        seen.update(ids[3:])
        first = ids[:3]
        sides = row['sides']
        prefix.append(sides)
        local,frozen = row['local'],row['frozen']
        answer = eye.observe(prefix,local,frozen)
        for j in (0,1):
            missing = list(sides)
            missing[j] = None
            v = eye.observe([*prefix[:-1],missing],local,frozen)
            check(not any(value for k,value in v['tests'].items() if k!='local'),'missing tool admitted')
        for k in eye.LOCAL:
            absent = dict(local)
            absent[k] = dict(action='missing',rows=[],mm=None,mad=None)
            check(not any(eye.observe(prefix,absent,frozen)['tests'].values()),'missing support admitted')
        outputs.append(dict(row,**{k:v for k,v in answer.items() if k!='sides'},negatives=4))
    return outputs


def seen(raw):
    motion = read(shaft.OUT/'predictions.json')
    local = read(support.OUT/'predictions.json')
    output = {}
    for g in shaft.GROUPS:
        tables = output[g] = {}
        for n,points in motion[g]['answers'].items():
            seq = []
            for a,b,c in zip(points,local[g][n],raw[g][n],strict=True):
                check(a['tick']==b['tick']==c['tick'] and a['ids']==c['ids'] and b['images']==c['hd']
                      and not a['authority'] and not b['authority'],'changed history')
                ids = [b['images'][0],c['parked_hd'],a['ids'][0],b['images'][1],a['ids'][1]]
                seq.append(dict(images=ids,tick=a['tick'],sides=a['methods']['monotone']['mm']['wide_outline'],
                                local=b['local'],frozen=c['frozen']))
            tables[n] = evaluate(seq)
    return output


def archived(radii):
    q = {}
    for suffix in ('','third'):
        q.update(read(shaft.past.OUT/suffix/'predictions.json'))
    data = shaft.histories()
    for g,table in data.items():
        for n,rows in table.items():
            d = q[g][n]
            for i,(r,x) in enumerate(zip(rows,d['observations'],strict=True)):
                m = x['results']
                check(r['ids']==[d['images'][2],d['images'][4+i*2]],'wrong wide pair')
                frozen = support.eye.uncertainty.screen({k:m[k]['mm'] for k in support.eye.uncertainty.SOURCES},
                                                       radii)['labels']['combined']
                r.update(parked_hd=d['images'][1],frozen=frozen,hd=[d['images'][0],d['images'][3+i*2]])
    return data


def extract(group,name,files,radii,views=None,local=None):
    root = DATA/group/name
    d = read(dual.evidence(root,files,'run.json'))
    entry = d['observations']['arrival']
    info = entry['call']['result']
    check(info['observed'] and info['bound'] and info['digest']==entry['digest'] and entry['steps']==144
          and d['second_park']['steps']==353,'invalid anchor')
    def pixels(k):
        return dual.image(root,files,k,entry['digest'] if k=='arrival' else d[k]['digest'])
    large = group==LARGE
    schedule = ([(hd,w) for hd,w,_ in dual.schedule(d)] if large else
                [(hd,w) for hd,w in zip(live.HD_KEYS[:4],live.KEYS[1:],strict=True) if w in d and hd in d])
    origin = dual.session.key(0) if large else live.KEYS[0]
    anchor,park,wide = (pixels(k) for k in ('arrival','second_park',origin))
    samples = []
    check(not large or len(schedule)==len(views)==len(local),'lost confirmation')
    for i,(tag,w) in enumerate(schedule):
        b = d[w].get('instant',d[w])
        tick = d[tag]['steps']
        check(tick==b.get('tick',b.get('steps')) and d[tag]['stamp']==b['stamp'],'asynchronous view')
        hd = pixels(tag)
        if large:
            v = views[tag]['view']
            m = local[i]
            check(m['tick']==tick and m['tag']==tag and m['images']==[info['digest'],d[tag]['digest']]
                  and views[tag]['wide']==w and not m['authority'],'unbound local support')
            visual = m['local']
            bank = live.base.bank((anchor,park,hd),info,d['hold']['second_park']['reply'])
        else:
            v = dual.session.read_pair(info,d['hold']['arrival']['reply'],[anchor,park,wide,hd,pixels(w)],radii)
            visual = support.local_pair(root,files,d,tag)
            bank = d[tag]['bank']
        (measured,) = bank['steps']
        ids = [entry['digest'],d['second_park']['digest'],d[origin]['digest'],d[tag]['digest'],d[w]['digest']]
        check(v['images']==ids and bank['images']==[ids[0],ids[1],ids[3]] and not v['authority']
              and v['missing']==4 and measured['negatives']==2,'unverified motion or bank')
        x = v['measurements']
        frozen = support.eye.uncertainty.screen({k:x[k]['mm'] for k in support.eye.uncertainty.SOURCES},radii)
        check(frozen==v['uncertainty'],'changed veto')
        samples.append(dict(images=ids,tag=tag,tick=tick,values=shaft.inputs(x),local=visual,
            change=measured['change'],frozen=frozen['labels']['combined'],read_ms=v['ms']))
    return samples


def calibrate(batch,drop_stress):
    # Never send a trajectory ID, command history, time or label to the optical decision.
    data = shaft.histories()
    key = run.parent.ID if drop_stress else LARGE
    exclude = [dict(ids=[r['images'][2],r['images'][4]]) for group in batch.values()
               for samples in group.values() for r in samples]
    data[key] = {'omit':exclude}
    fit = shaft.calibrate(data,key)
    check(not drop_stress or fit['train']==list(shaft.FIT[:-1]),'training leakage')
    output = {}
    for g,group in batch.items():
        result = output[g] = {}
        for name,seq in group.items():
            samples = []
            for r in seq:
                q = shaft.eye.estimate(r['values'],fit['models'])
                sides = q['methods']['monotone']['mm']['wide_outline']
                samples.append(dict(r,sides=sides,edge=eye.edge(r['change'],sides)))
            result[name] = evaluate(samples)
    return dict(fit=fit,series=output)


def start():
    spec = plan()
    check(all(not (DATA/k/'field/scores.json').exists() for k in PAIRED),'existing grade')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    past = seen(archived(spec['radii']))
    views = read(DATA/LARGE/'dual/predictions.json')
    local = read(support.OUT/'paired/predictions.json')
    files = read(DATA/LARGE/'lock.json')
    data = {k:extract(LARGE,k,files,spec['radii'],views[k],local[k]) for k in SLOTS}
    result = calibrate({LARGE:data},False)
    result['series'] = dict(past,**result['series'])
    check(spec==plan() and sum(map(len,data.values()))==23
          and sum(len(x) for a in past.values() for x in a.values())==104,'different population')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def fresh(pins):
    spec = read(OUT/'start.json')
    check(plan()==spec and read(OUT/'lock.json')==lock(OUT) and sha(OUT/'lock.json')==pins[0],
          'unlocked historical evaluation')
    sources = {}
    for g,pin in zip(PAIRED,pins[1:],strict=True):
        p = DATA/g
        dest = p/'field'
        check(sha(dest/'lock.json')==pin and read(dest/'lock.json')==lock(dest)
              and read(dest/'start.json')['physical']==sha(p/'lock.json')
              and read(dest/'start.json')['adapter']==sha(Path(review.__file__))
              and read(dest/'start.json')['orders']==[list(v) for v in run.orders(g)],
              'unmatched field evidence')
        sources[g] = dict(images=pin,physical=sha(p/'lock.json'))
    return dict(historical=pins[0],sources=sources,radii=spec['radii'])


def predict(pins):
    spec = fresh(pins)
    check(all(not (DATA/k/'field/scores.json').exists() for k in PAIRED),'existing paired score')
    out = OUT/'paired'
    out.mkdir(exist_ok=False)
    emit(out/'start.json',spec)
    data = {}
    for g in PAIRED:
        files = read(DATA/g/'lock.json')
        data[g] = {k:extract(g,k,files,spec['radii']) for k in SLOTS}
        print('observed',g,flush=True)
    result = calibrate(data,True)
    check(fresh(pins)==spec,'different evidence')
    emit(out/'predictions.json',result)
    emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict',nargs=3)
    args = p.parse_args()
    if args.start:
        start()
    else:
        predict(args.predict)
