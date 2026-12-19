"""Retain the proven correspondence source for one stationary confirmation, never its depth."""
from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_terminal_hold as terminal
from phase4_terminal_hold import chain,check
import phase4_occluded_support as original
from phase4_occluded_support import primary,clock,CHOICE,source
from phase4_return_wall import ray

READ = original.read


def pending(event):
    """Keep every usable observation, conflict and veto including the contour supplement."""
    if not original.missing(event) or 'supplement' not in event:
        return False
    extra = event['supplement']
    return (not extra['accepted'] and all(x['action']=='missing' and not x['usable'] for x in
            [extra['cross'],extra['independent'],*(v['measurement'] for v in extra['spans'].values())]))


def authorized(first,second):
    return (first['timing']['functional'] and 'adjacent' in first and first['adjacent']['accepted']
            and 'supplement' not in first and pending(second))


def proof(first,second,again):
    """Require direct transport, loaded width and inter-exposure stability on the same rows."""
    check(authorized(first,second),'not an unresolved stationary pair')
    old = first['adjacent']
    anchor = first['initial_reply']
    current = second['initial_reply']
    a,b = old['ids']
    c,d = second['ids']
    check(first['ids']==[c,b] and second['adjacent']['ids']==[b,d] and again['ids']==[a,d]
          and len({a,b,c,d})==4 and all(len(k)==64 for k in (a,b,c,d))
          and all(anchor[k]==current[k] and old['reply'][k]==again['reply'][k]
                  for k in ('facts','points','measurement','alignment'))
          and anchor['alignment']==old['reply']['alignment']==CHOICE,'different source or repeated exposure')
    check(original.verify(second,second['supplement']['direct'])==second['supplement'],
          'changed missing measurements')
    seen = []
    for obs,ref,path in ((first,anchor,old),(second,current,again)):
        measured = path['reply']['current']
        fixed = dict(measured,measurement=primary.span(ref,measured))
        check(path['anchored']==fixed and measured['measurement']==primary.span(path['reply'],measured)
              and measured['points']==ref['current']['points'] and obs['ids'][1]==path['ids'][1],
              'wrong contour or width')
        if not path['accepted'] or not all(source.sensor.visibility.inspect(r)['good'] for r in (measured,fixed)):
            return False
        seen.append(fixed)
    check(seen[0]==first['reply']['current'],'different accepted near observation')
    relative = primary.span(*seen)
    metrics = [relative]+[z['measurement'] for item in (old,again)
                          for z in (item['reply']['current'],item['anchored'])]
    rows = relative['rows']
    if (len(rows)<3 or any(m['action']!='in_band' or m['rows']!=rows or m['pair']!=[1,14]
                          or not m['usable'] for m in metrics)
            or abs(metrics[2]['e_out_mm']-metrics[4]['e_out_mm'])>.12):
        return False
    for col in (0,2):
        pixels = [np.asarray([ray(obs['facts']['xyz'][i-4][col]) for i in rows]) for obs in seen]
        if (any(len(set(map(tuple,np.rint(q))))!=len(rows) for q in pixels)
                or np.any(np.linalg.norm(pixels[0]-pixels[1],axis=1)>1.)):
            return False
    return True


def confirm(ask,first,prior,current,event):
    """Single optical read from the earlier known view to the new pixels. No retries."""
    again = primary.bridge(ask,event['initial_reply'],prior,current,event['ids'])
    result = proof(first,event,again)
    # Keep all original decisions for independent reconstruction, without clock jitter.
    rejected = {k:v for k,v in event.items() if k not in ('timing','original','prior_timing')}
    receipt = dict(rejected=rejected,again=again,accepted=result)
    if not result:
        return dict(event,repeat=receipt)
    return dict(ids=event['ids'],initial_reply=event['initial_reply'],adjacent=event['adjacent'],
                reply=dict(event['initial_reply'],current=again['anchored']),repeat=receipt)


class Sequence:
    """One loaded-image identity per trial. Late frames are consumed in the existing shutter order."""
    anchor = None
    first = None

    def __call__(self,ask,reference,previous,arrays,eligible):
        start = perf_counter_ns()
        ref,now,event = READ(ask,reference,previous,arrays,eligible)
        key = event['ids'][0]
        if self.anchor!=key:
            self.anchor,self.index,self.first = key,0,None
        i = self.index
        self.index += 1
        check(eligible and i<16,'unexpected late observation')
        prior,self.first = self.first,None
        if i in (0,8):
            self.first = previous,event
        if i in (1,9):
            check(prior is not None and source.sensor.optics.fingerprint(previous)==prior[1]['ids'][1],
                  'missing or changed near exposure')
            if authorized(prior[1],event):
                report = confirm(ask,prior[1],prior[0],now,event)
                report['timing'] = clock.assess(report['repeat']['accepted'],(perf_counter_ns()-start)*1.e-6)
                event = report
        return ref,now,event


@contextmanager
def development():
    # Terminal replay captures MEASURE by value. Supply the same scoped reader to both call sites.
    check(original.read is terminal.MEASURE is READ,'changed stationary reader')
    reader = Sequence()
    with patch.object(original,'read',reader),patch.object(terminal,'MEASURE',reader):
        yield reader
