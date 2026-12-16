"""Serial optical replay and measured, non-overlapping ECM wall-clock accounting."""
from statistics import median
from unittest.mock import patch

import phase4_first_review_surface as surface
from phase4_first_review_surface import check,read,predict

ROLES = (('pair','binding'),('second','second'))


def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))


def timing(entry,role):
    times = entry['pipeline_ns']
    start,end,opening,ready,done,joined = (times[key] for key in
        ('wide_start','wide_end','narrow_start','narrow_ready','narrow_end','joined'))
    events = entry['visit_ns']
    wall = entry['elapsed_ms']
    check(all(type(t) is int for t in times.values()) and 0<=start<end<=joined
          and 0<opening<ready<done<=joined and joined*1.e-6<=wall,'invalid overlap timeline')
    check(ready-opening>=sum(entry['frames']['narrow']['parts_ns']),'unaccounted narrow acquisition')
    for name,charge,length in (('wide',entry['wide']['ready_to_reply_ms'],end),
                               ('narrow',entry['narrow']['ready_ms'],done-ready)):
        converted = sum(entry['frames'][name]['parts_ns'][2:])
        check(abs(charge-(length+converted)*1.e-6)<1.e-6,'shortened reader clock')
    cmd = 'command' if role=='pair' else 'camera_only'
    labels = [key for key,_,_ in events]
    groups = {}
    for name,left,right in events:
        check(type(left) is int and type(right) is int and 0<=left<right,'invalid visit segment')
        groups.setdefault(name,[]).append(right-left)
    count = 5+int(entry['accepted'])
    sequence = [key for key in labels if key in ('sample',cmd,'expose')]
    expected = ['sample',cmd,'sample','expose','sample','expose','sample']
    if entry['accepted']:
        expected.append('sample')
    check(sequence==expected+[cmd,'sample'] and len(entry['guards'])==count
          and all(len(groups[k])==count for k in ('arms','audit_plain','camera'))
          and all(a[2]<=b[1] for a,b in zip(events,events[1:]))
          and (events[-1][2]-events[0][1])*1.e-6<=wall,'unbound physical checks')
    check(all(a>=g['sample']['ns'] for a,g in zip(groups['sample'],entry['guards'],strict=True))
          and all(a>=sum(entry['frames'][k]['parts_ns']) for a,k in zip(groups['expose'],('wide','narrow'))),
          'missing sample or optical time')
    # One guard and one exposure run on the simulator thread during wide inference.
    # Use the actual worker start rather than crediting time spent queued.
    window = overlap(start,end,0,opening)
    capture = overlap(start,end,opening,ready)
    narrow = overlap(start,end,ready,done)
    hidden = window+capture+narrow
    check(hidden<=end-start and hidden<=done,'overlap counted twice')
    # Non-overlapping components on the simulator thread. Include queueing and
    # post-join housekeeping in the residual. Acquisition contains conversion.
    totals = {k:sum(values)*1.e-6 for k,values in groups.items() if k!=cmd}
    totals.update(outbound=groups[cmd][0]*1.e-6,returning=groups[cmd][1]*1.e-6,
                  detail_read=(done-ready)*1.e-6,wait=(joined-done)*1.e-6)
    residual = wall-sum(totals.values())
    check(residual>=0.,'overcounted physical timeline')
    return dict(wall=wall,main_ms=dict(totals,residual=residual),wide_ms=(end-start)*1.e-6,
                overlap_ms=dict(guard_window=window*1.e-6,detail_capture=capture*1.e-6,
                                detail_read=narrow*1.e-6,total=hidden*1.e-6))


def describe(values):
    return dict(min=min(values),median=median(values),max=max(values)) if values else None


def statistics(scores,baseline):
    rows = [grade[key] for grade in scores.values() for _,key in ROLES if grade[key]]
    measured = [row['timing'] for row in rows]
    complete = len(rows)==8 and all(row['matched'] for row in rows)
    actual = describe([r['wall'] for r in measured])
    serial = baseline['ms']['wall']['median']
    main = sorted({k for row in measured for k in row['main_ms']})
    return dict(visits=len(rows),matched=sum(row['matched'] for row in rows),wall=actual,
                timely=sum(r['wall']<=200. for r in measured),
                positive_overlap=sum(r['overlap_ms']['detail_capture']>0. for r in measured),
                reference_median_ms=serial,median_change_ms=actual['median']-serial if complete else None,
                main_ms={k:describe([r['main_ms'].get(k,0.) for r in measured]) for k in main},
                wide_ms=describe([r['wide_ms'] for r in measured]),
                overlap_ms={k:describe([r['overlap_ms'][k] for r in measured])
                            for k in ('guard_window','detail_capture','detail_read','total')})


def score(exp,pin):
    audit = surface.audit
    original,summary = audit.grade_slot,audit.summarize
    baseline = read(exp.CLOCKS/'summary.json')

    def graded(module,name,*args):
        result = original(module,name,*args)
        log = read(module.OUT/name/'run.json')
        for role,key in ROLES:
            if result[key]:
                result[key]['timing'] = timing(log[role],role)
        return result

    def describe_batch(scores):
        result = summary(scores)
        stats = statistics(scores,baseline)
        check(stats['timely']==result['excursion_timely']+result['second_excursion_timely']
              and stats['matched']==result['matched']+result['second_matched'],'changed visit count')
        return dict(result,pipeline=stats)

    with patch.multiple(audit,grade_slot=graded,summarize=describe_batch):
        surface.score(exp,pin)
