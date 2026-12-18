"""Require matched replay and identify actual two-wall usage independently of full success."""
from pathlib import Path
from unittest.mock import patch

import phase4_adaptive_terminal_audit as baseline
from phase4_adaptive_terminal_audit import original,sha,check,predict
from phase4_paired_wall import terminal,passive

SUPPORT = original.terminal_support
POST,PARK = terminal.TAGS


def support(d,extended,nodes,held):
    SUPPORT(d,extended,nodes,held)
    events = d['cycles'].get('3',{}).get('hold',{})
    for k,event in events.items():
        if 'paired_wall' not in event['reply']:
            continue
        check(k==PARK and POST in held and held[POST]['functional'] and d[POST]['consumed']
              and d[POST]['q']==d[PARK]['q'] and d[POST]['steps']+1==d[PARK]['steps']
              and event['reply']==extended['3']['hold'][PARK]['reply'],'unbound passive pair')
        reply = event['reply']
        data,proof = reply['paired_wall'],reply['wall']
        ids = held[POST]['ids']+[held[PARK]['ids'][1]]
        first = events[POST].get('initial_reply',events[POST]['reply'])
        check(data['ids']==proof['ids']==ids and len(set(ids))==3 and
              data['before']==first['current'] and data['before']['measurement']['action']=='missing'
              and proof['original']['measurement']['action']=='missing' and
              data['second']==proof['sample'] and data['first']['row']==data['second']['row']
              and all(passive(v['measurement']) and v['measurement']['rows']==proof['rows']
                      for v in [proof['previous'],reply['current'],proof['adjacent'],data['reverse']]),
              'changed wall, row or motion evidence')
        held[PARK]['paired_wall'] = dict(ids=ids,row=data['second']['row'],
            before_mm=proof['previous']['measurement']['e_out_mm'],
            after_mm=reply['current']['measurement']['e_out_mm'])


def summarize(rows,batch):
    report = baseline.summarize(rows,batch)
    used = verified = complete = 0
    for row in rows.values():
        events = row['hold']
        for k,item in events.items():
            if 'paired_wall' not in item:
                continue
            p = item['paired_wall']
            check(k==PARK and POST in events and events[POST]['passive']['accepted']
                  and p['ids']==events[POST]['ids']+[item['ids'][1]] and len(set(p['ids']))==3
                  and events[POST]['ids'][0]==item['ids'][0] and p['row'] in item['rows']
                  and max(p['before_mm'],p['after_mm'])<=.12 and abs(p['before_mm']-p['after_mm'])<=.12
                  and item['passive']['accepted'] and item['passive']['requested_m']==0.,
                  'incorrect paired wall claim')
            used += 1
            verified += int(item['verified'] and events[POST]['verified'])
            complete += int(row['verified'])
    return dict(report,paired_wall_used=used,paired_wall_verified=verified,
                paired_wall_completed=complete,paired_wall_reader=sha(Path(__file__)))


def score(exp,pin):
    with patch.multiple(original,terminal_support=support,summarize=summarize):
        original.score(exp,pin)
