"""Preserve the historical arrival refusal even though its instrument was visible."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_open_pool as original
from phase4_open_pool import OUT,read,sha,check,emit,archive,image,reference,error

START = '9577c23a4ef2aa14baa656bf15ef5630841731af33fb14d38efe4769b090037a'
LOCK = 'e7d1c935b7f1590fa26a1345af181eb5e5d77aa418fe0ae1c3a1c2169cc3fd72'
STOP = 'phase4_first_review_v1/probe_1_0/advanced'
grade = original.grade
summarize = original.summary


def retained(key,pin,call,before,saved):
    if key!=STOP:
        return grade(key,pin,call,before,saved)
    current = call['result']
    old = before['advanced']['result']
    base = saved['arrival']
    digest = archive.optics.fingerprint(image(key,pin))
    point = reference(key,pin)
    initial,xyz = error(old,point)
    check(old['digest']==digest and abs(initial-base['tip_mm'])<1.e-8 and base['matched']
          and base['observed'] and old['arrival'] and old['entrance'] is None and old['failed_at']=='wall'
          and not base['accepted'] and not base['passed'] and base['reason']=='missing current surface'
          and not saved['bite'],'changed historical rejection')
    check(call['ms']>0. and call['late']==(call['ms']>200.) and current['digest'] in (None,digest),
          'changed exposure or timing')
    final,delta = error(current,point)
    coarse,_ = error(dict(tip_m=current.get('rough_m')),point)
    same = (current.get('arrival') is True and current.get('failed_at')=='wall'
            and current.get('entrance') is None and current.get('tip_m')==old['tip_m'])
    route = (current.get('observed',False) and current['profiles']['station']['valid']
             and not current['profiles']['original']['valid'] and not original.worker.distant(current))
    return dict(ready=current['bound'] and current['digest']==digest and not call['late'],
                ms=call['ms'],jaw=current.get('jaw'),digest=digest,original_mm=initial,original_xyz_mm=xyz,
                tip_mm=final,xyz_mm=delta,coarse_mm=coarse,same=same,route=route,identical=old==current,
                retained_refusal=same and old==current)


def summary(rows):
    report = summarize(rows)
    stopped = rows[STOP]['retained_refusal']
    check(not any('retained_refusal' in row for k,row in rows.items() if k!=STOP),'extra historical stop')
    return dict(report,retained_refusal=stopped,passed=report['passed'] and stopped,
                scorer=sha(Path(__file__)))


if __name__=='__main__':
    check(sys.argv[1:]==['--score',LOCK] and sha(OUT/'start.json')==START
          and sha(OUT/'lock.json')==LOCK,'different transfer study')
    with patch.multiple(original,grade=retained,summary=summary):
        original.score(LOCK)
