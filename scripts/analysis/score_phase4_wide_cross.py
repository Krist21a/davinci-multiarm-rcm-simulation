"""Correct only the six-control count lookup on the already sealed cross measurements."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_wide_cross as study
from phase4_wide_cross import check,read,emit,sha,OUT,ROOT

PIN = '41443abbe29cfc788cdc183745ceae0b50ef6c21878d2b1d3bb87fe987cdfd38'
FACTORS = study.parent.worker.FACTORS


def summary(rows):
    # The pre-registered score referenced worker.FACTORS instead of worker.optics.FACTORS.
    with patch.object(study.worker,'FACTORS',FACTORS,create=True):
        return study.summary(rows)


def correction():
    check(sha(OUT/'lock.json')==PIN and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and study.registration()==read(OUT/'start.json'),'invalid evidence')
    controls = read(study.BASE/'start.json')['factors']
    check(study.worker.optics is study.parent.worker and not hasattr(study.worker,'FACTORS')
          and controls==[list(s) for s in FACTORS] and len(set(FACTORS))==6,'wrong control set')
    return dict(lock=PIN,controls=controls,source=Path(__file__).relative_to(ROOT).as_posix(),
                sha256=sha(Path(__file__)),reason='Original scoring stopped before publication on '
                'AttributeError: worker.FACTORS. Resolve the same six historical reference controls '
                'from worker.optics.FACTORS in the original score. No changes to the measurements, '
                'grid, acceptance rules, rank, denominators or selected data.')


def score():
    info = correction()
    check(not any((OUT/f).exists() for f in ('scores.json','summary.json')),'score exists')
    marker = OUT/'score-source.json'
    if not marker.exists():
        emit(marker,info)
    check(read(marker)==info,'changed correction')
    with patch.object(study.worker,'FACTORS',FACTORS,create=True):
        study.score(PIN)
    check(info==correction(),'changed evidence')
    for key,value in summary(read(OUT/'scores.json')).items():
        check(read(OUT/'summary.json')[key]==value,'changed score')


if __name__=='__main__':
    check(sys.argv[1:]==['--score',PIN],'only the original sealed predictions')
    score()
