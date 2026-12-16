"""Diagnostic accounting only. The registered four-missing assumption failed on the original data."""
from pathlib import Path
from unittest.mock import patch

from phase4_hold_visibility_v2 import ROOT,OUT,first,packet,registration,check,summarize
from phase4_hold_visibility import RAW,HOME,SLOTS,TAGS,images,prior,color,read,require,inspect,emit,sha

LOCK = 'ca3a0f8c744b52e0000013f8e4ccb861ea9a2bfb3227918340b5b1028a15253c'


def baseline(ready,old):
    actual = ready['measurement']
    source = old['chain'][TAGS[0]]
    require(not source['accepted'] and actual['action']==source['action']
            and actual['e_out_mm']==source['error'] and actual['MAD_out_mm']==source['mad']
            and ((actual['action']=='missing' and source['issue']=='support not in band')
                 or (actual['action']=='in_band' and ready['staging'] is None
                     and source['issue']=='incomplete optical staging')),'baseline mismatch')


def audit(name,record):
    body = read(OUT/(name+'.json'))
    frames = images(RAW/name,record)
    frame,support,sides = prior.mechanics(RAW/name)
    old = read(HOME/'scores.json')[name]
    require(support==old['support'],'different support')
    baseline(body['rows'][0]['ready'],old)
    control = body['control']
    check(control,frames[:1],color.Response(color.SETTINGS[0],.30),True)
    require(control['measurement']['action']=='missing' and control['facts']['lifted']==0
            and control['staging'] is None and control['ids']!=body['rows'][0]['ready']['ids'],
            'absent depth accepted')
    rows = []
    for setting,row in zip(color.SETTINGS,body['rows'],strict=True):
        lens = color.Response(setting,.30)
        a,b = row['ready'],row['pair']
        check(a,frames[:1],lens)
        check(b,frames[1:],lens)
        ready,entrance,current = map(inspect,(a,b,b['current']))
        solved = prior.staging(a if ready['good'] else {},sides[TAGS[0]],frame)
        rows.append(dict(ready=ready,entrance=entrance,current=current,staging=solved,
                         ready_ms=a['ms'],pair_ms=b['ms']))
    return dict(control_ms=control['ms'],support=support,rows=rows)


def score():
    start = registration()
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==LOCK and sha(OUT/'start.json')==lock['start']
            and read(OUT/'start.json')==start and list(lock['files'])==[n+'.json' for n in SLOTS]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed optical outputs')
    correction = dict(lock=LOCK,script=Path(__file__).relative_to(ROOT).as_posix(),source=sha(Path(__file__)),
                      claim='Original scoring stopped at the fourth ready baseline. The four-missing '
                            'assumption fails: three missing and one in_band without staging. All four '
                            'were refused. Preserve the failed registration. Check the exact original '
                            'actions, errors and reasons individually. No new predictions or promotion.')
    emit(OUT/'score_start.json',correction)
    with patch.object(first,'packet',packet):
        data = {n:audit(n,start['inputs'][n]) for n in SLOTS}
    result = summarize(data)
    require([data[n]['rows'][0]['ready']['action'] for n in SLOTS]==['missing']*3+['in_band'],
            'original mismatch')
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(result,lock=LOCK,scores=sha(OUT/'scores.json'),
                                 amendment=sha(OUT/'score_start.json'),registered_control_passed=False,
                                 diagnostic_only=True,passed=False))
    print(result['worst_ms'],[(s['ready'],s['entrance'],s['current'],s['accurate'])
                             for s in result['settings']],flush=True)


if __name__=='__main__':
    score()
