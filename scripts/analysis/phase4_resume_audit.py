"""Compare independently sealed optical feedback with the original physical cutting checks."""
from pathlib import Path
from unittest.mock import patch

import phase4_joint_restage as local
import phase4_chain_restage_audit as parent
import phase4_chain_consensus_audit as consensus
import phase4_chain_direction_audit as direction
from phase4_chain_distal_audit import (read,sha,check,emit,SLOTS,live,chain,current,previous,
                                       continuation,damage,terminal_support)
import phase4_resume_replay as replay
import phase4_resume_evidence as evidence
import phase4_resume_timing_audit as timing
from phase4_resume_timing_audit import clock,paused
from phase4_resume_replay import predict


def summarize(rows,batch):
    with patch.object(previous,'verified',timing.verified):
        report = parent.summarize(rows)
    scenarios = evidence.action.conditions(batch)
    for name,row in rows.items():
        rec = row['recovery']
        check(rec['scenario']==scenarios[name] and rec['confirmed']==evidence.confirm(rec)
              and (not row['verified'] or row['damage']['lost']==18 and not row['damage']['off_centre']
                   and row['withdrawn'] and row['released']),'unconfirmed optical continuation')
    active = [r['recovery'] for r in rows.values() if r['recovery']['scenario']=='view_bias']
    all_rec = [r['recovery'] for r in rows.values()]
    fields = [s for rec in all_rec for s in rec['shots']]
    work = [s for rec in all_rec for s in rec['work']]
    samples = [v for r in rows.values() for v in r['visits'].values()]
    for v in samples:
        metrics = v['performance']
        wall,observer,ready,ms,total = metrics['times']
        check(metrics==paused.clocks(dict(action=v['wide'],wall_ms=wall,observer_wall_ms=observer,
                                         ready_to_reply_ms=ready),
                                    dict(ms=ms,late=ms>200.,ready_ms=total,result=dict(decision=v['narrow'])))
              and abs(ready+total-v['clocks']['processing']['ms'])<1.e-6
              and v['clocks']['processing']==paused.paired.clock.assess(True,v['clocks']['processing']['ms']),'invalid timing evidence')
    return dict(report,paired_visits=len(samples),
        individual_200_ms=sum(v['performance']['individual_200_ms'] for v in samples),
        processing_200_ms=sum(v['clocks']['processing']['timely_200_ms'] for v in samples),
        roundtrip_200_ms=sum(paused.paired.clock.assess(True,v['elapsed_ms'])['timely_200_ms'] for v in samples),
        accepted_over_200_ms=sum(v['accepted'] and not v['performance']['individual_200_ms'] for v in samples),
        wide_shots=len(fields),wide_verified=sum(rec['wide_verified'] for rec in all_rec),
        wide_200_ms=sum(s['clock']['timely_200_ms'] for s in fields),
        optical_moves=sum(m['kind']=='optical' and m['accepted'] for rec in all_rec for m in rec['moves']),
        centered_bias=sum(rec['wide_verified'] for rec in active),
        work_reacquired=len(work),restart_200_ms=sum(s['clock']['timely_200_ms'] for s in work),
        resumed=sum(rec['confirmed'] for rec in all_rec),complete_cuts=report['verified'],
        active_recovery=sum(r['verified'] and r['recovery']['scenario']=='view_bias' for r in rows.values()))


def score(exp,pin):
    batch,first,second,extra,repeat = replay.verify(exp,pin)
    files = read(exp.OUT/'lock.json')
    check(all(sha(exp.ROOT/p)==h for p,h in batch['acquisition_sources'].items()),'changed trial sources')
    model = exp.first.reach.constants()[0]
    old = previous.old
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (previous.entry.development(),current.development(),local.development(),
          paused.development(),clock.development(),patch.object(consensus,'core',timing.continuation),
          patch.object(direction,'AT',timing.AT),
          patch.object(exp.gate,'valid',live.functional),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),
          patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for name in SLOTS:
            folder = exp.OUT/name
            d,r = read(folder/'run.json'),read(folder/'result.json')
            stats,nodes,tcp,axes = timing.support(exp,folder,d,r,batch)
            with patch.object(old.stage,'receipts',timing.entry_receipts):
                history = previous.initial(exp,folder,batch,d,r,first[name],runtime,nodes,axes)
            held,path = continuation(exp,batch,d,r,second[name],extra[name].get('cycles',{}),nodes)
            terminal_support(d,extra[name].get('cycles',{}),nodes,held)
            visits = timing.paired_decisions(exp,batch,d,second[name],extra[name])
            for index,(key,item) in enumerate(visits.items()):
                wide = d[key]['wide']
                item['calibrated'] = index in (2,3) and local.use(d[key]['work'])
                if index==4:
                    item['distal'] = wide.get('distal')
                    item['narrow_interval'] = d[key]['narrow']['result'].get('bounds_mm')
                else:
                    check('distal' not in wide,'distal evidence on early view')
                if item['calibrated']:
                    item['frontier'] = wide.get('frontier',{})
                else:
                    check('frontier' not in wide,'unregistered bank read')
            frames = list(d['observations'].values())+[d[k] for k in held if k not in d['observations']]
            clocks = [f.get('ms',f.get('elapsed_ms',f.get('clock',{}).get('ms'))) for f in frames]
            item = rows[name] = dict(outcome=r['outcome'],error=r.get('error'),support=stats,closures=d['closures'],
                    damage=damage(exp,folder,d,r,nodes,axes),entry=history,hold=held,visits=visits,
                    withdrawn=bool('withdrawal' in d and d['ready']),released=timing.terminal(d,r,len(nodes)),
                    clocks=[t for t in clocks if t is not None])
            item['directions'] = {}
            for key,record in d['cycles'].items():
                label = chain.VISITS[int(key)]
                for source,stage in (('near','near'),('proof','stage')):
                    if source in record:
                        item['directions'][label+'_'+stage] = record[source]['direction']
            if 'near' in d['cycles'].get('3',{}):
                verdict = d['fourth']['verdict']
                online = dict(d,fourth=dict(d['fourth'],verdict=dict(verdict,token=tuple(verdict['token']))))
                model,limits,protocol = exp.first.reach.constants()
                check(local.near(online,3,batch['station'],model,limits,protocol,batch['binding']['settings'])
                      ==d['cycles']['3']['near'],'unverified live terminal approach')
                plan = d['cycles']['3']['near']
                item['final_plan'] = dict(budget=plan['budget'],clearance_mm=plan['min_clearance_mm'],
                    travel_mm=plan['candidates'][-1]['travel_mm'])
            rec = item['recovery'] = evidence.evaluate(d,r,repeat[name],files,folder,batch,model,tcp)
            if rec['work']:
                lenses = d['resume']['lenses']
                check(len(lenses)==len(rec['work']),'missing lens record')
                for lens,shot in zip(lenses,rec['work'],strict=True):
                    exp.live.validate(lens,r['monitor'][shot['tick']-1]['time_s'])
                    shot['lens'] = lens
            item['verified'] = timing.verified(item)
    report = summarize(rows,batch)
    replay.verify(exp,pin)
    out = exp.OUT/'resume'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(parent.__file__)),
                                evidence=sha(Path(evidence.__file__)),timing=sha(Path(timing.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
