"""Independent two-stroke scoring with every supplementary optical comparison verified."""
from pathlib import Path
from unittest.mock import patch

import phase4_second_bite_tracking_replay as replay
from phase4_second_bite_tracking_replay import predict,tracking
import phase4_second_bite_audit as original
from phase4_second_bite_audit import read,sha,check,emit,old,SLOTS,clocks,live

BRIDGE = tracking.bridge


def recoveries(log,repeat,held):
    decisions = {}
    for key,event in log['hold'].items():
        other = repeat['hold'][key]
        check(('adjacent' in event)==('adjacent' in other),'changed branch')
        if 'adjacent' not in event:
            continue
        prev = BRIDGE.REFERENCES[key]
        item = event['adjacent']
        primary = event['initial_reply']
        observation = item['reply']['current']
        current = event['reply']['current']
        check(primary==other['initial_reply'] and item==other['adjacent']
              and not event['original']['functional']
              and primary['current']['measurement']['action']=='missing'
              and item['ids']==[log['hold'][prev]['ids'][1],event['ids'][1]]
              and log['hold'][prev]['timing']['functional']
              and current==dict(observation,measurement=BRIDGE.span(primary,observation))
              and current==item['anchored'] and item['accepted']==event['timing']['functional']
              and item['accepted']==bool(live.source.sensor.visibility.inspect(observation)['good']
                  and live.source.sensor.visibility.inspect(current)['good'])
              and event['original']==live.clock.assess(False,event['original']['ms'])
              and 0.<event['original']['ms']<event['timing']['ms'],'invalid support recovery')
        decisions[key] = dict(prior=prev,accepted=item['accepted'],ms=event['timing']['ms'],
                              original_ms=event['original']['ms'],verified=held[key]['verified'],
                              width=current['measurement'],local=observation['measurement'])
    return decisions


def summarize(rows):
    result = original.summarize(rows)
    records = []
    for v in rows.values():
        for name,event in v['additional'].items():
            check(BRIDGE.REFERENCES[name]==event['prior'] and event['verified']==v['hold'][name]['verified']
                  and event['accepted']==v['hold'][name]['functional']
                  and event['ms']==v['hold'][name]['ms'] and 0.<event['original_ms']<event['ms']
                  and event['accepted']==all(event[k]['action']=='in_band' and len(event[k]['rows'])>=3
                                            for k in ('width','local')),'wrong recovery claim')
            records.append(event)
    return dict(result,additional=clocks(v['ms'] for v in records),
                recovered=sum(v['verified'] for v in records),
                unsupported=sum(v['accepted'] and not v['verified'] for v in records))


def score(exp,pin):
    batch,first,second = replay.verify(exp,pin)
    root = exp.OUT/'continuation'
    models,selection = old.bind.host.parameters()
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with patch.dict(old.shutter.VIEWS,work=old.window.VIEW),patch.dict(old.host.packet.VIEWS,work=old.window.VIEW):
        for n in SLOTS:
            item = rows[n] = original.grade_slot(exp,n,batch,first[n],second[n],models,selection,runtime)
            item['additional'] = recoveries(read(exp.OUT/n/'run.json'),second[n],item['hold'])
    report = summarize(rows)
    replay.verify(exp,pin)
    emit(root/'scores.json',rows)
    emit(root/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(root/'scores.json'),
                                  scorer=sha(Path(__file__)),base_scorer=sha(Path(original.__file__))))
    print(report,flush=True)
    print('seal',sha(root/'summary.json'),flush=True)
