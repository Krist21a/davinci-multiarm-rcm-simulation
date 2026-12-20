"""Audit full paired histories and bind both terminal views to the predeclared rim transfer."""
from pathlib import Path
from unittest.mock import patch

import phase4_passive_resume_audit as prior
from phase4_passive_resume_audit import (parent,dual,base,sync,previous,ROOT,check,read,evidence,sha,
                                        schedule,shutter,observe)
import run_phase4_passive_resume_v1 as origin
import phase4_rim_return as optical

HOME = origin.HOME
SCREEN = HOME/'phase4_rim_transfer_v1'
BASE = HOME/origin.ID/'dual'
EARLY = ('pair','second','third','fourth')


def plan(exp,pin):
    spec = prior.plan(exp,pin)
    for p in (Path(__file__),Path(prior.__file__),Path(origin.__file__),Path(optical.__file__),
              Path(optical.transfer.__file__),optical.WORKER,SCREEN/'scores.json',BASE/'scores.json'):
        spec['inputs'][p.relative_to(ROOT).as_posix()] = sha(p)
    return spec


def matches(a,b,terminal=False):
    """Compare the raw pair, prior stationary WORK, and all non-timing readings except the new endpoint."""
    def core(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms')}
    return (all(a[k]==b[k] for k in ('token','work','wide_digest','wide_hash','narrow_hash'))
            and a['narrow']['result']==b['narrow']['result'] and
            (terminal or (a['accepted']==b['accepted'] and core(a['wide'])==core(b['wide']))))


def prefix(exp,name,d):
    result = prior.prefix(exp,name,d)
    with patch.object(dual.baseline,'exp',origin):
        p = sync.PREFIX(exp,name,d)
    files = read(origin.OUT/'lock.json')
    old = read(evidence(origin.OUT/name,files,'run.json'))
    a = read(evidence(origin.OUT/name,files,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,692),'unexpected control')
    keys = [k for k in EARLY if k in old]
    check(keys==list(EARLY[:4 if n==692 else 3]),'different baseline visits')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=old['recovery']['events']==d['recovery']['events'],
                 signed=old['return_checks']==d['return_checks'],
                 strokes=a['tissue']['cut_events']==b['tissue']['cut_events'],
                 earlier=all(k in d and matches(old[k],d[k]) for k in keys))
    if n==692:
        fifth = old['fifth']
        check(not fifth['accepted'] and fifth['wide']['distal']['reason']=='flush_or_foreground_veto'
              and not old['released'] and 'withdrawal' not in old,'different endpoint control')
        flags.update(terminal='fifth' in d and matches(fifth,d['fifth'],True),
                     witnesses=base.content(old['terminal_evidence'])==base.content(d.get('terminal_evidence')))
    p.update(matched=all(flags.values()),source=origin.ID,visits=len(keys),
             retained=n==len(b['monitor']) and a['error']==b.get('error'))
    result['endpoint'] = p
    return result


def projection(receipt,screen):
    proof = receipt['distal']
    row = screen['rows'][1]
    check(proof['setting']==list(optical.transfer.FIELD),'unregistered field')
    if not receipt['accepted']:
        return False
    check(optical.inside(proof) and receipt['wide']=='TARGET_CERT' and receipt['narrow']=='TARGET_CANDIDATE'
          and receipt['interval']==proof['revised']['interval'] and receipt['measurements'][2]==proof['revised']['mm']
          and receipt['matched'] and receipt['covers'],'unverified endpoint')
    lo,hi = receipt['interval']
    a,b = receipt['narrow_interval']
    check(max(lo,a)<=min(hi,b),'disjoint terminal views')
    return (proof['front']==screen['front'] and proof['network_mm']==row['mm']
            and all(proof[k]==v for k,v in row['rim'].items()) and screen['candidate']
            and screen['narrow']==[a,b] and screen['work']==[receipt['measurements'][j] for j in (1,0,3)])


def grade(exp,name,pred,b):
    result = prior.grade(exp,name,pred,b)
    if result['reviewed']:
        d = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'run.json'))
        shot = result['review']['receipt']
        fresh = read(exp.OUT/'chain/predictions.json')[name]['pairs']['fifth']
        check(shot['distal']==d['fifth']['wide']['distal']==fresh['wide']['distal']
              and d['fifth']['narrow']['result']==fresh['narrow']['result'],'unreproduced fifth visit')
        if result['released']:
            check(result['withdrawn'] and d['withdrawal']['steps']==result['steps']==707
                  and d['state']=='WITHDRAWN_AND_RELEASED' and len(b['hold'])==34
                  and all(x['verified'] for x in b['hold'].values()),'incomplete release')
    return result


def summarize(rows):
    report = prior.summarize(rows)
    old = read(BASE/'scores.json')
    reference = read(SCREEN/'scores.json')
    retained = paired = screens = visits = steps = images = successes = closures = 0
    timing = []
    for name,r in rows.items():
        p = r['prefix']['endpoint']
        n = p['steps']
        control = old[name]
        flags = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                 'contacts','tracking','commands','signed','strokes','earlier'}
        if n==692:
            flags.update(('terminal','witnesses'))
        check(set(p['flags'])==flags and p['source']==origin.ID and n==control['steps']
              and p['old_error']==control['error'] and p['matched']==all(p['flags'].values())
              and p['flags']['pixels']==(not p['mismatched']) and p['visits']==(4 if n==692 else 3)
              and p['additional_steps']==r['steps']-n and p['additional_steps']>=0
              and p['retained']==(r['steps']==n and r['error']==control['error']),'invalid comparison')
        paired += p['matched']
        visits += p['visits']
        steps += n
        images += p['images']
        closures += r['closures'] if r['exact'] else 0
        if n<692:
            check(not r['reviewed'] and not r['released'] and not r['withdrawn'],'progress after early stop')
            retained += int(p['retained'] and r['closures']==2 and r['lost']==10)
            continue
        if not r['reviewed']:
            continue
        shot = r['review']['receipt']
        same = projection(shot,reference[origin.ID+'/'+name+'/fifth'])
        screens += int(same)
        timing.append(shot['elapsed_ms'])
        successes += int(same and r['verified'] and r['released'] and r['withdrawn'] and
                         r['steps']==707 and r['closures']==4 and r['lost']==18 and r['exact'])
    return dict(report,endpoint_matched=paired,endpoint_retained=retained,endpoint_steps=steps,
                endpoint_images=images,earlier_pairs=visits,endpoint_reproduced=screens,
                endpoint_ms=timing,endpoint_within_200_ms=sum(t<=200. for t in timing),
                endpoint_verified=successes,exact_closures=closures,
                endpoint_progress=bool(report['passive_progress'] and paired==4 and closures==12
                    and retained==screens==successes==report['verified']==2 and not report['off_axis']
                    and not report['recovery']['false_motion'] and not report['recovery']['false_quiet']))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,shutter=shutter,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
