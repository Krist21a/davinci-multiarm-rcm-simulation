"""Verify passive support and the two independent terminal views against the physical result."""
import numpy as np
from pathlib import Path
from unittest.mock import patch

import phase4_terminal_hold as local
import phase4_chain_distal_replay as replay
from phase4_chain_distal_replay import predict,series
import phase4_chain_bank_audit as bank
from phase4_chain_bank_audit import read,sha,check,emit,SLOTS,live,chain,current,previous,continuation,damage


def summarize(rows):
    report = bank.summarize(rows)
    seen,accepted,agreements,passive,matched = 0,0,0,0,0
    for row in rows.values():
        visit = row['visits'].get('fifth')
        if visit:
            seen += 1
            if visit['accepted']:
                evidence = visit.get('distal',{})
                a,b = visit['interval']
                c,d = visit['narrow_interval']
                check(evidence.get('setting')==series.SETTING and evidence['network_mm'] is not None
                      and evidence['reason'] is None and 'fixed_face' in evidence['front']['rays']
                      and visit['wide']=='TARGET_CERT' and visit['narrow']=='TARGET_CANDIDATE'
                      and visit['prefix']==9 and visit['matched'] and 8.5<a<=b<10.5 and b-a<=.5
                      and max(a,c)<=min(b,d),'uncorroborated terminal claim')
                accepted += 1
        for j,key in enumerate(local.TAGS):
            hold = row['hold'].get(key)
            if not hold:
                check(not visit,'missing closed support')
                continue
            receipt = hold['passive']
            physical = hold['physical']
            check(receipt['tick']==35+j and receipt['requested_m']==0. and receipt['action']==hold['action']
                  and receipt['accepted']==hold['functional'] and (not visit or hold['functional']),
                  'changed passive receipt')
            if hold['verified']:
                check(receipt['accepted'] and physical and local.no_pull(physical['action'],
                      physical['width_deficit_mm'],physical['mad_mm']) and hold['outer']['stable'],
                      'unsupported passive observation')
                passive += 1
            agreements += int(bool(physical and physical['agrees']))
            matched += 1
    return dict(report,terminal_views=seen,terminal_accepted=accepted,passive_verified=passive,
                passive_observed=matched,original_action_agreement=agreements)


def terminal_support(d,extended,nodes,held):
    cycle = d['cycles'].get('3',{})
    if local.TAGS[0] not in cycle.get('hold',{}):
        return
    local.stationary(d)
    for j,tag in enumerate(local.TAGS):
        if tag not in held:
            break
        record = held[tag]
        event = cycle['hold'][tag]
        fresh = extended['3']['hold'][tag]
        raw = event['active_test']
        receipt = event['passive']
        check(receipt==fresh['passive']==local.permission(dict(event,timing=raw),35+j,False)
              and raw==live.clock.assess(fresh['active_test']['functional'],event['timing']['ms'])
              and event['timing']==live.clock.assess(receipt['accepted'],raw['ms'])
              and d[tag]['jaws']==[0.,0.],'changed passive analysis')
        def width(at):
            return 1000.*np.linalg.norm(nodes[at,4:8,1]-nodes[at,4:8,22],axis=1)
        delta = width(143)-width(d[tag]['steps']-1)
        value = float(np.median(delta))
        mad = float(np.median(np.abs(delta-value)))
        outer = dict(deficit_mm=value,mad_mm=mad,stable=abs(value)<=.12 and mad<=.15)
        physical = record['physical']
        good = (receipt['accepted'] and physical and local.no_pull(physical['action'],
                physical['width_deficit_mm'],physical['mad_mm']) and outer['stable']
                and ('extra' not in record or record['extra']['verified']))
        record.update(passive=receipt,active_test=raw,original_verified=record['verified'],
                      outer=outer,verified=bool(good))
    if 'fifth' in d or 'withdrawal' in d:
        local.confirmed(d)


def entry_receipts(log):
    # The former standalone task ended on exposure nine at park. In the chain the lens
    # stays at WORK for all eight entry images. Open, advanced and park have their own
    # receipts, and "returned" belongs to the final withdrawal at step 576.
    stage = previous.old.stage
    obs = log['observations']
    order = previous.entry.PREFIX
    check(log['restored'] is True and obs and list(obs)==list(order[:len(obs)])
          and (not log['returned'] or len(obs)==len(order) and log['ready'] and log['released']
               and log['withdrawal']['steps']==576),'incomplete chained camera session')
    for i,row in enumerate(obs.values(),1):
        stage.lens.validate_session(row['lens'],i)
        shot = row['shutter']
        check(shot['serial']==i and all(stage.shutter.matches(shot[k],stage.lens.WORK)
              for k in ('before','during','after')),'changed entry WORK lens')


def score(exp,pin):
    batch,first,second,extra = replay.verify(exp,pin)
    old = previous.old
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (previous.entry.development(),current.development(),local.development(),
          patch.object(exp.gate,'valid',live.functional),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),
          patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for name in SLOTS:
            folder = exp.OUT/name
            d,r = read(folder/'run.json'),read(folder/'result.json')
            stats,nodes,axes = previous.support(exp,folder,d,r,batch)
            with patch.object(old.stage,'receipts',entry_receipts):
                history = previous.initial(exp,folder,batch,d,r,first[name],runtime,nodes,axes)
            held,path = continuation(exp,batch,d,r,second[name],extra[name].get('cycles',{}),nodes)
            terminal_support(d,extra[name].get('cycles',{}),nodes,held)
            visits = previous.paired_decisions(exp,batch,d,second[name],extra[name])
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
                    withdrawn=bool('withdrawal' in d and d['ready']),released=previous.terminal(d,r,len(nodes)),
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
            item['verified'] = previous.verified(item)
    report = summarize(rows)
    replay.verify(exp,pin)
    out = exp.OUT/'chain'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(bank.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
