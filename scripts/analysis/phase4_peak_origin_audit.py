"""Retrospective error attribution on sealed scores only. Never imported by the controller."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HOME = Path(__file__).resolve().parents[2]/'validation/task'
PINS = {
    'phase4_bank_challenge_v1':'b4f424e0fb9252e8530c61c2a96fe8000a3258f4b24d081415fbf142ebe63bdf',
    'phase4_split_view_v1':'b77b1acdfc2e33e2e6208b1f00b2b8ff46050c500950ad5f1a60b2a20b86bc6b',
    'phase4_bank_stress_v1':'f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921',
    'phase4_peak_return_v1':'1a589d5f42426a706236a786499f9d3e1e9b36e617708a1a01307246d01a959d',
}
READER = 'chord_jaw_bank'


def read(file,pin):
    data = file.read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError('changed archived report')
    return json.loads(data)


def status(x):
    return 'would_pull' if x>.12 else 'overstretch_veto' if x<-.12 else 'in_band'


def diagnostic(rows):
    counts = Counter()
    detail = []
    for k,row in rows.items():
        bank = row['field']['bank']
        if [b['tick'] for b in bank]!=[354,366,374,382,383][:len(bank)] or not bank:
            raise ValueError('unmatched origin')
        for i,b in enumerate(bank):
            m,ref = b['methods'][READER],b['reference']
            if not all(x['mad']<=.15 and status(x['mm'])==x['action'] for x in (m,ref)):
                raise ValueError('do not substitute for a rejected or missing reading')
            error = m['mm']-ref['mm']
            if not i:
                origin = error
                continue
            # Difference of scalar errors after the row medians. This is not a per-row correction.
            hypothetical = status(m['mm']-origin)
            correct = m['action']==ref['action']
            other = hypothetical==ref['action']
            counts.update(dict(n=1,original=int(correct),ideal_origin=int(other),
                newly_wrong=int(correct and not other),newly_correct=int(other and not correct)))
            detail.append(dict(slot=k,tick=b['tick'],start_error_mm=origin,change_error_mm=error-origin,
                actual=ref['action'],seen=m['action'],hypothetical=hypothetical))
    return dict(counts=dict(counts),detail=detail)


def report():
    results = {}
    for name,pin in PINS.items():
        base = HOME/name/'field'
        summary = read(base/'summary.json',pin)
        rows = read(base/'scores.json',summary['scores'])
        out = diagnostic(rows)
        reference = summary['after']['scores'][READER]
        if reference['n']!=out['counts']['n'] or reference['correct']!=out['counts']['original']:
            raise ValueError('changed observations or original score')
        results[name] = out
    return dict(studies=results,retrospective=True,uses_geometry=True,authority=False)


if __name__=='__main__':
    for name,study in report()['studies'].items():
        print(name,study['counts'])
