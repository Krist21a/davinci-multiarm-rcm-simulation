"""Independently reconstruct each matched support choice and every physical movement."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_return_feedback_audit as prior
from phase4_return_feedback_audit import (base,read,check,task,sha,ROOT,HOME,SLOTS,START,END,MIDPOINT,
    registration as registered,independent as original_check,grade as original_grade)
import phase4_return_reader_v2 as reader


def registration(exp,pin):
    spec = registered(exp,pin)
    for m in (reader,reader.support,prior):
        path = Path(m.__file__)
        spec['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    spec['inputs'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    spec.update(paired=sha(exp.paired.OUT/'lock.json'),methods=['original','dense','corroborated'])
    return spec


def independent(view):
    original_check(view['original'])
    plain = view['original']
    check(plain['screen']==view['screen'] and plain['images']==view['images'] and
          all(b['sections'][::2]==a['sections'] and len(b['sections'])==7
              for a,b in zip(plain['views'],view['views'],strict=True)),'changed shared rays or shaft')
    # In the seven-level contrast a majority must be common to each reference.
    enough = min(len(view[k]['levels']) for k in ('increment','change'))>=4
    dense = dict(view,choice=view['without_lip'])
    if not enough:
        check(view['increment']['opening_mm'] is None and not view['choice']['wider']
              and not any(view['choice']['return_sides']),'unconfirmed sparse action')
        return False
    original_check(dense)
    old = view['without_lip']
    sides = list(old['sides'])
    q = view['increment']
    available = None not in (*view['widths'],q['opening_mm'],view['change']['opening_mm'])
    if q['opening_mm'] is None or q['scatter_mm'] is None:
        sides = ['unknown','unknown']
    else:
        for j,k in enumerate(('left','right')):
            probe = view['screen']['sides'][k]
            if sides[j]!='unknown' or not probe['observed']:
                continue
            parts = [probe['channels'][c] for c in ('outline','texture')]
            if (all(p['peak']<.5 for p in parts)
                and any(p['span_px'][0]<=0.<=p['span_px'][1] for p in parts)
                and abs(q[k+'_mm'])<=q['scatter_mm'][j]):
                sides[j] = 'still'
    command = [old['wider'] and 'unknown' not in sides and x=='out' for x in sides]
    check(view['choice']==dict(old,sides=sides,return_sides=command)
          and all(s!='out' or old['sides'][j]=='out' for j,s in enumerate(sides)),
          'unverified outward side')
    return available and 'unknown' not in sides


def grade(exp,name,order,pred):
    with patch.object(prior,'independent',independent):
        row = original_grade(exp,name,order,pred)
    if not row['complete']:
        return row
    d,r,a,images = base.read_case(exp.OUT,name)
    x,b,z,other = base.read_case(exp.paired.OUT,name)
    t = MIDPOINT
    keys = task.keys(task.MID,task.FIELD)
    before = pred['middle']['original']
    flags = dict(prefix=images==other and len(images)==44,seed=x['seed']==d['seed'],
        clocks=all(x[k]['stamp']==d[k]['stamp'] and x[k]['steps']==d[k]['steps'] for k in keys),
        shutters=all(x[k]['digest']==d[k]['digest'] for k in keys),
        axes=all(np.array_equal(a[k],z[k]) for k in ('u','v')),
        nodes=np.array_equal(a['nodes'][:t],z['nodes'][:t]),
        tools=np.array_equal(a['tcp'][:t],z['tcp'][:t]),
        history=b['monitor'][:t]==r['monitor'][:t] and b['tracking'][:t]==r['tracking'][:t],
        commands=b['moves']==r['moves'] and x['fixture']['events'][:3]==d['fixture']['events'][:3],
        proposal=x['fixture']['review']['result']==before)
    check(all(flags.values()),'unpaired prefix through decision '+str([k for k,v in flags.items() if not v]))
    check(read(exp.paired.REPORT/'scores.json')[name]['action']==x['fixture']['review']['action'],
          'different control action')
    row.update(exchange=flags,original=before['choice'],original_action=x['fixture']['review']['action'],
               common={k:len(q['increment']['levels']) for k,q in pred.items()})
    return row


def summarize(rows):
    report = prior.summarize(rows)
    old = read(HOME/'phase4_return_feedback_v1/fixture/scores.json')
    paired = improved = lost = repeats = weak = 0
    for n,x in rows.items():
        if not x['complete']:
            continue
        ctrl = old[n]
        check(all(x['exchange'].values()) and ctrl['order']==x['order']
              and ctrl['views']['middle']['choice']==x['original'] and ctrl['action']==x['original_action']
              and ctrl['physical']['windows']['middle']==x['physical']['windows']['middle'],
              'different paired exposure')
        paired += MIDPOINT
        before,after = [all(v['action']=='in_band' for q in y['physical']['windows']['end']
                        for v in q.values()) for y in (ctrl,x)]
        improved += int(after and not before)
        lost += int(before and not after)
        repeats += int(any(x['views']['end']['choice']['return_sides']))
        weak += int(min(x['common'].values())<4)
    return dict(report,paired_ticks=paired,improved=improved,lost=lost,repeat_requests=repeats,
                sparse_windows=weak,restoration_passed=report['restored']==3 and report['hold']==1 and
                report['end_normal']==report['exact']==4 and paired==4*MIDPOINT and lost==0)


def predict(exp,pin):
    with (patch.object(task,'optical',exp.optical),
          patch.multiple(base,registration=registration,observe=prior.observe)):
        base.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(base,registration=registration,grade=grade,summarize=summarize):
        base.score(exp,pin)
