"""Paired foreground arrival and background reveal, with only the RGB channel varied."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_hold_channels as old
from phase4_hold_channels import ROOT,live,read,sha,check,NEAR

ID = 'phase4_hold_foreground_v1'
OUT = live.DATA/ID
PRIOR = old.OUT
HOME = live.HOME/old.ID
PIN = '6197b6a87faa11b3a064a1aaef2ea2199537bd01611be82e0c36fb02a943df4c'
MODES = ('confirm','current','approach_rgb','reveal_rgb','changed_rgb','stable_rgb')
control,prior_probes,prior_summary = old.registration,old.probes,old.summarize
PREVIOUS_MODES = old.MODES


def registration():
    with patch.object(old,'MODES',PREVIOUS_MODES):
        plan = control()
    summary,lock = read(HOME/'summary.json'),read(HOME/'lock.json')
    check(sha(HOME/'summary.json')==PIN==sha(PRIOR/'summary.json')
          and sha(HOME/'scores.json')==summary['scores'] and sha(HOME/'lock.json')==summary['lock']
          and sha(HOME/'start.json')==lock['start'] and plan==read(HOME/'start.json')
          and all(sha(PRIOR/k)==v for k,v in lock['files'].items())
          and summary['channels']['current_rgb']==summary['area']['changed_area']==64,'wrong controls')
    files = [Path(__file__),Path(old.__file__),*(HOME/k for k in
             ('start.json','lock.json','scores.json','summary.json'))]
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,prior=PIN,sources=plan['sources'],slots=live.SLOTS,near=list(NEAR),modes=list(MODES),
                design='Development diagnostics only. Repeat both unchanged physical controls. In each '
                       'synthetic input retain the entire noisy depth and validity of the distant confirm '
                       'frame. Substitute current color only on either the approaching surface, revealed '
                       'surface, their union, or its complement. Split the prior >3 mm change mask at '
                       'decreasing versus increasing axial depth. An invalid-to-valid transition joins '
                       'approach and a valid-to-invalid transition joins reveal. Do not interpret these '
                       'apparent changes as a semantic instrument mask. Never pass a probe to control.',
                gates='All old physical coordinate and measurement checks unchanged. Compare 64 single '
                      'frame positions to the native near predictions. Count closer, ties and missing '
                      'separately for approach vs reveal and union vs complement. Report distances, '
                      'visibility, agreement and >4 pixel discrepancies for all six settings. No estimate '
                      'of physical correctness from synthetic inputs. No authority or new cases.')


def masks(b,y):
    valid,now = b>0.,y>0.
    approaching = now&(~valid|((b-y)>.003))
    revealed = valid&(~now|((y-b)>.003))
    return approaching,revealed


def probes(confirm,now):
    _,area = prior_probes(confirm,now)
    (a,b),(x,y) = confirm,now
    approaching,revealed = masks(b,y)
    changed = approaching|revealed
    check(not (approaching&revealed).any() and changed.sum()==area,'inconsistent depth split')
    variants = tuple((np.where(m[...,None],x,a),b) for m in (approaching,revealed,changed,~changed))
    return (confirm,now,*variants),area


def summarize(scores):
    with patch.object(old,'MODES',MODES):
        result = prior_summary(scores)
    result['direction'] = result.pop('channels')
    result['region'] = result.pop('area')
    return result


def run(pin):
    with patch.multiple(old,OUT=OUT,registration=registration,probes=probes,summarize=summarize):
        if not pin:
            with patch.object(old,'MODES',MODES):
                return old.acquire()
        check(registration()==read(OUT/'start.json'),'changed controls')
        with patch.object(old,'MODES',MODES):
            lock = read(OUT/'lock.json')
            check(sha(OUT/'lock.json')==pin and lock['start']==sha(OUT/'start.json')
                  and list(lock['files'])==[n+'.json' for n in live.SLOTS]
                  and all(sha(OUT/k)==v for k,v in lock['files'].items()),'wrong archive')
            batch = read(live.OUT/'registration.json')
            scores = {n:old.score_one(n,batch) for n in live.SLOTS}
        check(registration()==read(OUT/'start.json'),'wrong protocol')
        stats = summarize(scores)
        old.emit(OUT/'scores.json',scores)
        old.emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
        print(stats['direction'],stats['region'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    run(cli.parse_args().lock)
