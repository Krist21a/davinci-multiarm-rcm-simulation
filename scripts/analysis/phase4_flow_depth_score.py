"""Use the recorded pre-exposure tick for earlier support rows without the redundant steps field."""
from pathlib import Path
from unittest.mock import patch

import phase4_flow_depth as study
from phase4_flow_depth import check,read,sha,emit,lock,OUT

VISION = 'a81fd21843e070b7e943b174d1fc0b80674fd552a56e50eebe2e5babb5cce4a8'
ORIGINAL = study.events


def timed(d):
    rows = ORIGINAL(d)
    for tag,(section,event,f) in rows.items():
        if section!='pause':
            continue
        before = f['before']
        check(before==f['after'] and f['stamp']==before['stamp'] and before['closed'] and before['parked']
              and before['closures']==2 and f.get('steps',before['tick'])==before['tick'],'invalid support tick')
        rows[tag] = section,event,dict(f,steps=before['tick'])
    return rows


def summarize(rows):
    return dict(study.summarize(rows),scorer=sha(Path(__file__)))


def score():
    check(sha(OUT/'lock.json')==VISION and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==study.plan() and not (OUT/'scores.json').exists()
          and not (OUT/'summary.json').exists(),'unsealed or graded')
    with patch.object(study,'events',timed):
        scores = study.grade(read(OUT/'predictions.json'))
    result = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,scores=sha(OUT/'scores.json'),lock=VISION))
    print(result['sections']['all'],result['eligible'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    score()
