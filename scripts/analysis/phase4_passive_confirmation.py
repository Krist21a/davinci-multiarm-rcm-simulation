"""Compare two confirmation rules on the same sealed optical histories, including missing histories."""
from pathlib import Path

import phase4_preload_reference as base
from phase4_preload_reference import HOME,ROOT,DATA,SLOTS,sha,read,check,emit
import phase4_recovery_hold as old
import phase4_recovery_confirmation as new

ID = 'phase4_passive_confirmation_v1'
OUT = DATA/ID
PINS = {
    'phase4_relax_probe_v1':'a28ffbcbfe7ef8fdf97218f865c791463e0e45aed770a97382540d2807890134',
    'phase4_relax_probe_v2':'ec9fade10d534e9b48b40b565349ff5413ba413d0f87d716867d48e5729f49e5',
    'phase4_relax_probe_v4':'b059f652d1b75e6561bda412c6df64c89ebbc2a7fb977c0a1a305386dfc87fb1',
    'phase4_relax_probe_v5':'ed7d2a5c4ded3294c2ba688ec5c99f009d3746279b0531005b458d7a11f780ef',
    'phase4_relax_probe_v6':'f4ff37db2abce07a2e4b5a8bb48eb4298d2f4ff0c4e029308ba30eb65ed11767',
}


def plan():
    files = [Path(__file__),Path(new.__file__),Path(old.__file__),Path(base.__file__),
             ROOT/'scripts/learn/s2b_m6a_policy.py',ROOT/'scripts/task/phase4_stationary_clock.py']
    for name,pin in PINS.items():
        p = HOME/name/'recovery'
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==s['scores']
              and sha(p.parent/'lock.json')==s['physical'] and sha(p/'lock.json')==s['lock'],
              'changed original report')
        files.extend([p/'summary.json',p/'scores.json',p/'lock.json',p.parent/'lock.json'])
    return dict(id=ID,parents=PINS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective development audit of every retained post-return optical sequence in '
               'five scored rehearsals. Keep all 20 slots and never infer missing photographs. Verify '
               'baseline transitions and the independent observations. Compare completion to two '
               'consecutive in-band reads, using identical events and zero movement. Report decisions '
               'before consulting the independent physical classification. No images beyond end of log, '
               'recovery claim, controller change or qualification.')


def replay(name):
    p = DATA/name/'recovery'
    check(sha(p/'lock.json')==sha(HOME/name/'recovery/lock.json') and read(p/'lock.json')==
          {n:sha(p/(n+'.json')) for n in ('start','predictions')},'modified optical replay')
    fresh = read(p/'predictions.json')
    check(list(fresh)==list(SLOTS),'missing slots')
    rows = {}
    for slot,observations in fresh.items():
        _,_,d = base.history(name+'/'+slot)
        rec = d.get('recovery',{})
        check(list(observations)==rec.get('observed',[]),'omitted support observation')
        if not observations:
            rows[slot] = []
            continue
        state = old.Instant(**rec['initial_view'])
        anchor = d['hold']['arrival']['ids'][0]
        a,b = old.Recovery(anchor,state),new.Recovery(anchor,state)
        seq = rows[slot] = []
        for tag,v in observations.items():
            frame = d[tag]
            event = frame['event']
            check(event['reply']==v['reply'] and event['ids']==v['ids'] and frame['consumed'],
                  'modified observation')
            before,after = old.Instant(**frame['before']),old.Instant(**frame['after'])
            x,y = [policy.consume(event,before,after) for policy in (a,b)]
            check(x==frame['decision'] and not x['micro_m'] and dict(y,transition=x['transition'])==x,
                  'changed commands or original history')
            seq.append(dict(action=x['action'],e_mm=x['e_out_mm'],digest=x['digest'],
                            old=x['transition'],current=y['transition']))
        check(a.done==rec['complete'],'different baseline termination')
    return rows


def summarize(rows):
    check(list(rows)==list(PINS),'missing cohort')
    n = agreed = old_count = new_count = counted = 0
    for name,slots in rows.items():
        reference = read(HOME/name/'recovery/scores.json')
        check(list(slots)==list(SLOTS),'changed slots')
        for slot,sequence in slots.items():
            rec = reference[slot]['recovery']
            check(len(sequence)==len(rec['shots']),'different exposure count')
            if not sequence:
                continue
            n += 1
            for i,(step,shot) in enumerate(zip(sequence,rec['shots'],strict=True)):
                m = shot['measured']
                check(step['digest']==shot['decision']['digest'] and step['action']==m['action']
                      and step['e_mm']==m['e_out_mm'] and step['old']==shot['decision']['transition']
                      and (step['current']=='COMPLETE')==(i>0 and step['action']=='in_band'
                          and sequence[i-1]['action']=='in_band'),'unbound support verdict')
            old_count += int(sequence[-1]['old']=='COMPLETE')
            now = sequence[-1]['current']=='COMPLETE'
            new_count += int(now)
            counted += int(rec['confirmed'])
            agreed += int(now==rec['confirmed'])
    return dict(slots=len(PINS)*len(SLOTS),available=n,baseline_complete=old_count,
                two_in_band_complete=new_count,physically_confirmed=counted,agreement=agreed,
                authority=False,qualification=False,new_trajectories=0)


if __name__=='__main__':
    start = plan()
    rows = {name:replay(name) for name in PINS}
    s = summarize(rows)
    check(start==plan(),'changed manifest')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(s,'seal',sha(OUT/'summary.json'),flush=True)
