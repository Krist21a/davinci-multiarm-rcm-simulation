"""Compare fresh direction-aware recovery with V3 and the symmetric control after optical sealing."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_signed_reserve as transfer
import phase4_right_reserve_audit as previous
from phase4_right_reserve_audit import dual,base,sync,sha,read,ROOT,check,evidence,SLOTS


def plan(exp,pin):
    value = previous.plan(exp,pin)
    for mod in (previous,transfer,transfer.vision):
        path = Path(mod.__file__)
        value['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    return value


@contextmanager
def replay(d):
    """Rebuild sequential votes on the incoming views. A previous run cannot supply a vote."""
    history,receipts = [],{}
    keys = d['recovery']['observed']
    def vote(event,view):
        k = keys[len(history)]
        check(event==d[k].get('decision') and view['images'][-2:]==[
              d[k]['digest'],d[d['dual_evidence'][k]['wide']]['digest']],'changed paired decision')
        r = receipts[k] = transfer.decide(history,event,view)
        history.append((event,view))
        return r['accepted']
    with patch.object(dual.session,'match',vote):
        yield receipts
    check(list(receipts)==keys and receipts==d['return_checks'],'unreproduced signed estimates')


def observe(folder,files,axes,radii):
    d = read(evidence(folder,files,'run.json'))
    with replay(d) as checks:
        rows = base.observe(folder,files,axes,radii)
    for k,r in checks.items():
        rows[k]['direction'] = r
    return rows


def local(d):
    """Check every clock but compare only its functional decision."""
    seq = []
    timely = True
    for k in d['recovery']['observed']:
        shot,view = d[k],d['dual_evidence'][k]
        dec = shot.get('decision')
        if dec:
            timer = dec['clock']
            check(timer==previous.clocks.clock.assess(True,shot['event']['timing']['ms']),
                  'unverified local timing')
            timely &= timer['timely_200_ms']
            check(dec['all_timely_200_ms'] is timely,'wrong elapsed flag')
            dec = {k:v for k,v in dec.items() if k not in ('clock','all_timely_200_ms')}
        seq.append((shot['consumed'],dec,dual.content(view['view'])))
    return seq


def prefix(exp,name,d):
    """Two distinct comparisons. Do not shorten the V3 window to the symmetric one."""
    result = previous.prefix(exp,name,d)
    old = exp.prior
    with patch.object(dual.baseline,'exp',old):
        prior = sync.PREFIX(exp,name,d)
    n = prior['steps']
    source = read(old.OUT/'lock.json')
    a = read(evidence(old.OUT/name,source,'run.json'))
    before = read(evidence(old.OUT/name,source,'result.json'))
    after = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    prev = local(a)
    frozen = a['recovery']['observed']
    stop = frozen[-1]
    check(n==a[stop]['steps'] and not a['dual_evidence'][stop]['accepted']
          and not a['recovery']['complete'],'expected V3 refusal')
    flags = prior['flags']
    flags.update(contact=before['monitor']==after['monitor'][:n],tracking=before['tracking']==after['tracking'][:n],
                 bilateral=a['recovery']['events']==d['recovery']['events'],
                 evidence=prev==local(d)[:len(prev)],
                 baseline=all(a['dual_evidence'][k]['accepted']==d['return_checks'][k]['baseline'] for k in frozen))
    prior.update(matched=all(flags.values()),source=old.ID,
                 local_refusal=not a[stop]['consumed'],stop=stop,
                 retained=n==len(after['monitor']) and before['error']==after['error'])
    result['reserve'] = prior
    return result


def grade(exp,name,pred,b):
    d = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'run.json'))
    with replay(d) as checks:
        result = previous.grade(exp,name,pred,b)
    transfer.reconstruct(d)
    for row in result['rows']:
        k = row['tag']
        if k not in checks:
            continue
        r = checks[k]
        check(pred[k]['direction']==r and row['accepted']==r['accepted'] and
              (not r['pending'] or d[k]['arms']==d[d['recovery']['observed'][-2]]['arms']),
              'incorrect stationary decision')
        row['direction'] = r
    return result


def project(row):
    """Keep raw scores untouched. Derive a second table of the effective optical decisions."""
    if 'accepted' not in row:
        return row
    r = row['direction']
    initial,again = r['initial'],r['repeat']
    optical = r['reading']
    check(optical['images']==row['images'] and optical['fresh']['original']==row['label']
          and row['accepted']==r['accepted']==(again if r['pending'] else r['baseline'] or initial)
          and (not initial or row['transition']=='CONFIRM_SECOND_READ' and optical['fresh']['added'])
          and (not again or row['transition']=='COMPLETE' and optical['stationary']
               and r['pending'] and optical['repeat']['label']=='quiet'),'changed vote')
    if not (initial or again):
        return row
    check(row['label'] in ('quiet','unresolved') and optical['label']=='quiet'
          and row['local']=='in_band' and not row['events'] and not row['requested_mm'],
          'invalid use on pull or alarm')
    return dict(row,label='quiet',correct=row['relative']['full']['action']=='in_band',
                intervals=dict(labels=dict(combined='quiet'),method='stationary_return'))


def summarize(rows):
    scored = {}
    extra = repeated = matched = retained = refused = false = unresolved = steps = images = 0
    origins = set()
    for name,x in rows.items():
        p = x['prefix']['reserve']
        check(p['matched']==all(p['flags'].values()) and p['steps']+p['additional_steps']==x['steps']
              and p['flags']['pixels']==(not p['mismatched']),'invalid reserve comparison')
        matched += p['matched']
        refused += p['local_refusal']
        retained += p['local_refusal'] and p['retained']
        steps += p['steps']
        images += p['images']
        origins.add(x['rows'][0]['geometry'])
        derived = []
        for raw in x['rows']:
            effective = project(raw)
            derived.append(effective)
            if 'accepted' not in raw:
                continue
            r = raw['direction']
            unresolved += raw['label']=='unresolved'
            if r['initial']:
                check(raw['tick']==p['steps'] and raw['tag']==p['stop'],'wrong first confirmation')
                extra += 1
            if r['pending']:
                check(len(derived)>1 and derived[-2]['direction']['initial']
                      and raw['tick']==derived[-2]['tick']+1,'missing stationary pair')
                repeated += r['repeat']
            false += int(r['accepted'] and not r['baseline'] and not effective['correct'])
        scored[name] = dict(x,rows=derived)
    report = previous.summarize(scored)
    ok = (report['matched']==matched==4 and refused==retained==2 and not false and
          repeated==report['restarted']==report['paired_confirmations']>0 and
          report['exact_third']>0 and not report['off_axis'])
    return dict(report,reserve_matched=matched,reserve_steps=steps,reserve_images=images,
                reserve_local_stops=refused,reserve_retained=retained,origins=len(origins),
                raw_unresolved=unresolved,first_signed=extra,second_signed=repeated,false_added=false,
                transfer_passed=ok)


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
