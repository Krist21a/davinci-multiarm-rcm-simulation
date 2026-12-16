"""Reconcile the complete safety queries against each sealed same-step WORK reference."""
from statistics import median
import math
import re

from phase4_role_stream import SLOTS,ROLES,read,sha,emit,check,roles


def queries(packed):
    return (['phase4Snapshot'] if packed else [])+[
        'getRCMStats','tissueStats','tissueNodes','tissueConstraints','tissueConstraints']


def validate(row,packed,stamp):
    check(set(row)=={'stamp','calls','digest','ns'} and type(row['stamp']) in (int,float)
          and math.isfinite(stamp) and row['stamp']==stamp and stamp>=0
          and type(row['ns']) is int and row['ns']>0 and re.fullmatch('[0-9a-f]{64}',row['digest'])
          and [k for k,_ in row['calls']]==queries(packed)
          and all(type(n) is int and n>0 for _,n in row['calls'])
          and sum(n for _,n in row['calls'])<=row['ns'],'invalid mechanical readback')


def compare(event,obs,stop,tag):
    stamp = obs['stamp']
    count = (6 if tag=='arrival' else 4) if tag in ROLES else 0
    check(set(event)=={'visits','work','ordinary'} and len(event['work'])==1
          and len(event['visits'])==count and bool(stop)==bool(count),'missing guard')
    visits = event['visits']
    for v in visits:
        validate(v,True,stamp)
    if visits:
        check(stop['stamp']==stamp and sum(v['ns'] for v in visits)*1.e-6<=stop['elapsed_ms'],
              'incomplete visit clock')
    baseline,actual = event['ordinary'],event['work'][0]
    validate(baseline,False,stamp)
    validate(actual,True,stamp)
    check(baseline['digest']==actual['digest'],'different monitor inputs')
    parts = obs.get('parts_ns')
    elapsed = obs.get('ms',obs.get('elapsed_ms'))
    check(type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=actual['ns']*1.e-6,
          'missing guard time')
    if parts is not None:
        check(len(parts)==6 and all(type(n) is int and n>0 for n in parts)
              and actual['ns']<=parts[0] and sum(parts)*1.e-6==elapsed,'partial WORK clock')
    else:
        check(not obs['consumed'] and obs.get('refusal'),'missing decision clock')
    return dict(stamp=stamp,digest=actual['digest'],ordinary=baseline['ns'],packed=actual['ns'],
                calls={k:[v for _,v in sample['calls']] for k,sample in
                       [('ordinary',baseline),('packed',actual)]},parts=parts,elapsed_ms=elapsed,
                with_reference_ms=elapsed+baseline['ns']*1.e-6,visits=count)


def one(log,result,controllers,sequence):
    events,observations = log['guard_records'],log['observations']
    check(result['physics_sha256']==result['controller_sha256']==controllers['monitored']
          and observations and list(events)==list(observations)==list(sequence[:len(events)])
          and list(log['stops'])==[k for k in events if k in ROLES],'unverified guard coverage')
    rows = {k:compare(e,observations[k],log['stops'].get(k),k) for k,e in events.items()}
    check(result['truth']['contact_monitor']['snapshot']==sum(1+v['visits'] for v in rows.values()),
          'snapshot count mismatch')
    return rows


def summarize(data):
    check(list(data)==SLOTS and all(data.values()),'incomplete histories')
    rows = [v for d in data.values() for v in d.values()]
    def stats(values):
        seq = list(values)
        return dict(count=len(seq),median_ms=median(seq)*1.e-6,maximum_ms=max(seq)*1.e-6)
    def calls(name):
        return [stats(r['calls'][name][i] for r in rows) for i in range(len(queries(name=='packed')))]
    gain = [r['ordinary']-r['packed'] for r in rows]
    return dict(pairs=len(rows),visit_checks=sum(v['visits'] for v in rows),
                ordinary=stats(r['ordinary'] for r in rows),packed=stats(r['packed'] for r in rows),
                ordinary_calls=calls('ordinary'),packed_calls=calls('packed'),
                paired_saving_ms=median(gain)*1.e-6,faster=sum(v>0 for v in gain),
                under_200_with_control=sum(r['with_reference_ms']<=200. for r in rows),
                comparison_complete=all(len(d)==9 for d in data.values()) and median(gain)>0)


def score(exp,pin):
    report = exp.REPORT
    summary = read(report/'summary.json')
    motion = read(exp.OUT/'audit/summary.json')
    lock = read(exp.OUT/'lock.json')
    batch = read(exp.OUT/'registration.json')
    check(summary['lock']==pin==sha(report/'lock.json')
          and summary['motion']==sha(exp.OUT/'audit/summary.json')
          and summary['scores']==sha(report/'scores.json') and motion['lock']==sha(exp.OUT/'lock.json'),
          'different camera assessment')
    inputs = {}
    for name in SLOTS:
        folder = exp.OUT/name
        check(all(sha(folder/f)==lock[name+'/'+f] for f in ('run.json','result.json')),'unsealed log')
        inputs[name] = one(read(folder/'run.json'),read(folder/'result.json'),batch['controllers'],
                           exp.old.control.ORDER)
    grade = summarize(inputs)
    check(grade['pairs']==motion['shots'] and roles.verify_outputs(exp,pin)['lock']==motion['lock'],
          'changed observations')
    emit(report/'guards.json',inputs)
    emit(report/'guard_summary.json',dict(grade,guards=sha(report/'guards.json'),
         observation=sha(report/'summary.json'),passed=grade['comparison_complete'] and summary['passed'],
         authority=False,qualification=False))
    print('paired',grade['pairs'],grade['faster'],grade['paired_saving_ms'],flush=True)
