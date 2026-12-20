"""Retrospective native pairwise comparison. No simulator connection."""
from pathlib import Path
import sys

import phase4_entrance_balance_audit as exp
from phase4_entrance_balance_audit import (entrance,OUT,HOME,read,sha,emit,lock,check,trial,
                                           source,cut,native,SLOTS,KEYS,METHODS)
from phase4_reacquire_cut import lab,ref,DELAY,EXPECTED


def origin(cfg):
    p = HOME/cut.ID
    check(native.plan(native.PIN)==read(HOME/native.ID/'start.json') and
          read(p/'start.json')['cases']==cfg['cases'],'different crossed trial')
    return read(p/'scores.json')


def replay(cfg,poses,old):
    runtime = lab.LuaRuntime()
    model = source.run.first.reach.constants()[0]
    rows = {}
    for n,g in cfg['cases'].items():
        baseline = old[n]
        w = lab.Replay(trial.ID+'/'+n,runtime)
        control = lab.Replay(g+'/'+n,runtime)
        initial = ref.initial(control,n)
        check(baseline['verified'] and initial==baseline['origin'],'mismatched material')
        paths = cut.paths(w,control)
        row = rows[n] = dict(origin=initial,input=poses[n],profiles={})
        cache = {}
        for key in KEYS:
            condition = entrance.condition(key)
            path = paths[condition]
            ref_case = key=='control'
            record = control if ref_case else w
            delay = 0 if ref_case else DELAY
            profiles = row['profiles'][key] = {}
            ref_pose = baseline['input'][condition]['poses']['absolute']
            base = poses[n][key]['plans'].get('absolute')
            if key!='late':
                check((base and base['end_q'])==ref_pose,'different base pose')
            for m in METHODS:
                plan = poses[n][key]['plans'].get(m)
                if plan is None:
                    profiles[m] = None
                    continue
                code = cut.blade(plan['end_q'],model,delay)
                index = (condition,code)
                if index not in cache:
                    cache[index] = cut.simulate(record,condition,path,code,'absolute')
                v = cache[index]
                if key!='late' and m=='absolute':
                    check(v==baseline['profiles'][condition]['absolute']['raw'],'unmatched control')
                profiles[m] = dict(raw=v,grade=cut.criterion(condition,'absolute',v))
                print(n,key,m,v['direct'],profiles[m]['grade']['joint'],flush=True)
    return rows


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases'])==list(SLOTS) and cfg['methods']==list(METHODS) and
          cfg['pairs']=={k:entrance.TICKS[k] for k in KEYS} and cfg['radius_mm']==.30 and
          not cfg['authority'] and not cfg['qualification'],'wrong comparison')
    stats = {}
    errors = []
    for key in KEYS:
        outcomes = stats[key] = {}
        for m in METHODS:
            v = outcomes[m] = dict(cases=len(rows),tested=0,exact=0,extra=0,missing=0,alarms=0,
                                    joint=0,local=0,joint_local=0,changed=0,won=0,lost=0)
            for r in rows.values():
                plan = r['input'][key]
                chosen = plan['plans'].get(m)
                result = r['profiles'][key][m]
                check(len(set(plan['ids']))==2 and not plan['authority'] and
                      set(plan['plans']).isdisjoint(plan['denied']) and
                      set(plan['plans'])|set(plan['denied'])==set(METHODS) and
                      (chosen is None)==(result is None),'unrecorded disposition')
                original = r['profiles'][key]['absolute']
                if result is None:
                    v['lost'] += int(bool(original and original['grade']['joint']))
                    continue
                raw,status = result['raw'],result['grade']
                check(original is not None and status==cut.criterion(entrance.condition(key),'absolute',raw)
                      and not chosen['authority'] and .20<=chosen['travel_mm']<=2.
                      and chosen['closed_mm']<=.40 and chosen['clearance_mm']>=.40
                      and chosen['max_end_mm']<=.40 and abs(chosen['shift_mm'])<=.40
                      and (m=='absolute' and chosen['shift_mm']==0. or
                           m!='absolute' and min(chosen['gaps_mm'])>=(plan['pixel_mm'] if m=='minimum' else 0.)),
                      'invalid optical or physical evidence')
                errors.append(raw['error_mm'])
                local = plan['normal'] and (key!='late' or r['input']['early']['normal'])
                v['tested'] += 1
                v['exact'] += int(status['exact'])
                v['extra'] += int(any(e not in EXPECTED for e in raw['dead']))
                v['missing'] += int(any(e not in raw['dead'] for e in EXPECTED))
                v['alarms'] += int(bool(raw['alarms']))
                v['joint'] += int(status['joint'])
                v['local'] += int(local)
                v['joint_local'] += int(local and status['joint'])
                v['changed'] += int(chosen['shift_mm']!=0.)
                v['won'] += int(status['joint'] and not original['grade']['joint'])
                v['lost'] += int(not status['joint'] and original['grade']['joint'])
    return dict(cases=len(rows),origins=len({r['origin'] for r in rows.values()}),profiles=len(errors),
                max_error_mm=max(errors),results=stats,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg,poses = read(OUT/'start.json'),read(OUT/'predictions.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==exp.plan(cfg['optical'])
              and poses==exp.proposals(),'wrong seal or changed proposals')
        return origin(cfg)
    baseline = verify()
    rows = replay(cfg,poses,baseline)
    summary = summarize(rows,cfg)
    check(verify()==baseline,'changed cross-check')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,scorer=sha(Path(__file__)),lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--score','supply predictions')
    score(sys.argv[2])
