"""Passive-only optical comparison for a repeated one-ray loss at the final closed stop."""
import numpy as np

import phase4_return_wall as single
from phase4_return_wall import CHOICE,source,check,span,terminal,ray


def passive(m):
    return (m['usable'] and m['pair']==[1,14] and len(m['rows'])==3
            and terminal.no_pull(m['action'],m['e_out_mm'],m['MAD_out_mm']))


def local(reply,samples,rows):
    """Use precisely one measured left wall sample for the corresponding exposure."""
    view = reply['current']
    m,facts = view['measurement'],view['facts']
    check(not m['usable'] and m['action']=='missing' and facts['pairs']['1-14']==2
          and facts['by_column'][3]==0 and reply['filter']['agreement'][0]>=3,
          'not an isolated wall loss')
    xyz = np.array(facts['xyz'],float)
    idx = [r-4 for r in rows]
    check(xyz.shape==(4,4,3) and np.isfinite(xyz).all() and (xyz[idx,2,2]>0.).all(),
          'missing opposite depth')
    needs = [i for i in idx if xyz[i,0,2]==0.]
    check(len(needs)==1,'multiple missing rows')
    i = needs[0]
    found = [s for s in samples if s['row']==i+4]
    check(len(found)==1,'missing or repeated wall sample')
    sample = found[0]
    point = sample['xyz']
    check(sample['on_wall'] and point is not None and 0.<sample['centre_m']<.30
          and np.linalg.norm(ray(point)-sample['pixel'])<=1.e-5
          and abs(point[2]-sample['centre_m'])<=.003,'unbound wall ray')
    xyz[i,0] = point
    for col in (0,2):
        check(len({tuple(np.rint(ray(xyz[j,col]))) for j in idx})==3,'duplicate row')
    counts = list(facts['by_column'])
    counts[0] += 1
    revised = dict(facts,xyz=xyz.tolist(),lifted=facts['lifted']+1,by_column=counts,
                   on_sheet=facts['on_sheet']+int(not sample['on_mask']),
                   pairs=dict(facts['pairs'],**{'1-14':3}))
    here = dict(view,facts=revised)
    measured = span(reply,here)
    check(passive(measured) and measured['rows']==rows,'unconfirmed passive span')
    here['measurement'] = measured
    source.sensor.visibility.inspect(here)
    return dict(reply,current=here),sample


def compare(before,after,forward,reverse,first,last,ids):
    """Never borrow a depth from another image. Both directions must support the same three rows."""
    check(len(set(ids))==len(ids)==3 and all(len(i)==64 for i in ids)
          and all(v['alignment']==CHOICE for v in (before,after,forward,reverse))
          and before['facts']==after['facts'] and before['points']==after['points'],
          'unbound stationary frames')
    rows = forward['current']['measurement']['rows']
    check(len(rows)==3 and rows==sorted(set(rows)) and set(rows)<=set(range(4,8)),
          'wrong adjacent rows')
    for direction,current,earlier in ((forward,after,before),(reverse,before,after)):
        now = direction['current']
        vote = now['measurement']
        check(now['points']==current['current']['points'] and direction['points']==earlier['current']['points']
              and source.sensor.visibility.inspect(now)['good'] and passive(vote)
              and vote['rows']==rows and abs(vote['e_out_mm'])<=.12,'unconfirmed local motion')
    previous,a = local(before,first,rows)
    present,b = local(after,last,rows)
    check(a['row']==b['row'] and np.linalg.norm(np.subtract(a['pixel'],b['pixel']))<=1.,
          'different failed correspondence')
    # Reapply the original current-image, ray identity and stationary width interlocks.
    result = single.replace(after,previous,forward,last,ids)
    check(result['current']==present['current'],'inconsistent second wall reconstruction')
    evidence = dict(first=a,second=b,ids=ids,reverse=reverse['current'],before=before['current'])
    return dict(result,paired_wall=evidence)
