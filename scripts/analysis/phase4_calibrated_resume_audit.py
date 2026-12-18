"""Verify primary flow receipts from raw records in addition to exact original optical replay."""
from pathlib import Path
from unittest.mock import patch

import phase4_inner_paired_audit as prior
from phase4_inner_paired_audit import read,check,sha,independent,base,recovery,audit,route
import phase4_calibrated_wall as wall


def receipts(d):
    events = dict(d['hold'])
    for tag in d.get('recovery',{}).get('observed',[]):
        events[tag] = d[tag]['event']
    for cycle in d['cycles'].values():
        for tag,event in cycle['hold'].items():
            check(tag not in events,'duplicate support tag')
            events[tag] = event
    readings = {}
    for tag,event in events.items():
        reply = event.get('initial_reply',event['reply'])
        proof = reply['flow_receipt']
        check(proof['program']==wall.PIN and proof['corrected_pairs']==int(tag!='arrival')
              and (reply['current'] is None)==(tag=='arrival') and 0<=proof['wall_candidates']<=4,
              'missing live correction')
        readings[tag] = proof
    return readings


def evaluate(exp,name,*args):
    r = prior.EVALUATE(exp,name,*args)
    r['flow'] = receipts(read(exp.OUT/name/'run.json'))
    check(set(r['flow'])==set(r['hold'])|{'recovery_'+str(i) for i in range(len(r['recovery']['shots']))},
          'incomplete support history')
    return r


def summarize(rows,batch):
    result = audit.summarize(rows,batch)
    all_reads = []
    for r in rows.values():
        check(set(r['flow'])==set(r['hold'])|{'recovery_'+str(i) for i in range(len(r['recovery']['shots']))}
              and 'arrival' in r['flow'] and all(v['program']==wall.PIN and v['corrected_pairs']==int(tag!='arrival')
              and 0<=v['wall_candidates']<=4 for tag,v in r['flow'].items()),'missing or altered calibration')
        all_reads.extend(r['flow'].values())
    return dict(result,executable=wall.PIN,primary_readings=len(all_reads),
                calibrated_pairs=sum(v['corrected_pairs'] for v in all_reads),
                wall_candidates=sum(v['wall_candidates'] for v in all_reads),
                calibration_audit=sha(Path(__file__)))


def score(module,pin):
    with (patch.multiple(base.review6,missing=audit.missing,initial=audit.initial_entry),
          patch.object(independent.independent,'recovery',recovery),
          patch.multiple(independent,evaluate=evaluate,summarize=summarize)):
        independent.score(module,pin)
