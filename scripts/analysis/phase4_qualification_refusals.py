"""Post-lock attribution of the eight refusals, with no re-scoring."""
from pathlib import Path
import argparse
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_narrow_qualification as prior
from phase4_narrow_qualification import read,sha,put,check,HOME,dev,live

PIN = '4f11f4727b64ef307bbb4c7babfc9d2b673c6b91fe3563d05318d12f6da70c86'
chord = prior.blind.optics.chord


def diagnose(root):
    d = root/'analysis'
    summary = read(d/'summary.json')
    check(sha(d/'summary.json')==sha(HOME/'summary.json')==PIN and not summary['qualification']
          and sha(d/'audit/audit.json')==summary['scoring'] and sha(d/'pred/lock.json')==summary['predictions']
          and sha(dev.MODEL)==summary['model'],'changed score')
    lock = read(d/'pred/lock.json')
    rows = []
    for r in summary['cases']:
        if r['head']!='unknown' and (r['actual']!='FULL' or r['candidate']):
            continue
        n,slot = r['key'].split('/')
        p = d/'pred'/(n+'.json')
        check(sha(p)==lock['files'][n],'changed first prediction')
        trials = read(p)[slot]
        frozen = trials['009_review']['optical']
        record = dict(key=r['key'],actual=r['actual'],band=r['band'],prediction=sha(p),wall=frozen['wall'])
        if r['head']=='unknown':
            lengths = []
            for key in ['001_review','009_review']:
                inputs = live.codec.exposure(root/prior.GROUP/n/slot/(key+'.npz'),trials[key]['sha256'])
                check(prior.blind.optics.fingerprint(inputs)==trials[key]['optical']['digest'],'changed image')
                measure = chord.measure(*inputs)
                lengths.append(np.array([b['length_mm'] for b in measure['banks']]))
                if key=='001_review':
                    ref = chord.observe(*inputs)
                else:
                    check(chord.observe(*inputs,ref)==dict(status='UNKNOWN'),'refusal not reproduced')
            progress = 13*(1-lengths[1]/lengths[0])
            gap = float(abs(progress[0]-progress[1]))
            check(gap>.45 and all(abs(x[0]-x[1])<=.45 for x in lengths)
                  and not frozen['bound'] and frozen['wall']=='PARTIAL' and r['actual']=='PARTIAL'
                  and r['history'] and frozen['mm'] is None,'other failure')
            record.update(reason='bank_progress_disagreement',chords_mm=[t.tolist() for t in lengths],
                          progress_mm=progress.tolist(),difference_mm=gap)
        else:
            check(frozen['bound'] and frozen['head']=='clean' and frozen['wall']=='FULL'
                  and frozen['bounds_mm'][1]<9 and r['actual']=='FULL','other full refusal')
            record.update(reason='interval_excludes_nine',bounds_mm=frozen['bounds_mm'])
        rows.append(record)
    check(len(rows)==8,'wrong denominator')
    return dict(source=sha(Path(__file__)),summary=PIN,rows=rows,posthoc=True,qualification=False,online=False)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    put(a.out,diagnose(a.root))
    print(sha(a.out))
