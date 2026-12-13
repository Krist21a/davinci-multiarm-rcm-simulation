"""Keep the original bilateral screens, measure full-width grip contact independently."""
from pathlib import Path
import argparse

import verify_phase4_uncut as baseline
from verify_phase4_uncut import base,check
import run_phase4_film_uncut as study


def verify(root,build):
    batch = base.load(root/'registration.json')
    check(batch==study.registration(build),'changed protocol')
    rows = []
    for name in batch['cases']:
        items = []
        for kind in batch['cross_section']['sides']:
            d = root/kind/'stock'/name
            evidence = baseline.inspect(d,batch)
            r = base.load(d/'result.json')
            cols = {a:sorted({p['node']%24 for m in r['monitor'] for p in m['contacts'][a]})
                    for a in ('psm1','psm3')}
            evidence.update(columns=cols,section=kind)
            if evidence['verified']:
                check(max(cols['psm1'])<=5 and min(cols['psm3'])>=18,'grip beyond full thickness')
            items.append(evidence)
        a,b = items
        same = (a['verified'] and b['verified'] and a['controller_sha256']!=b['controller_sha256']
                and all(a[k]==b[k] for k in ('trace_sha256','strain','poses','support','max_slip_mm','columns')))
        for q in items:
            q.pop('poses',None)
        rows.append(dict(name=name,same=same,control=a,film=b))
    return dict(registration_sha256=base.sha256(root/'registration.json'),
                sources=batch['mechanical_sources'],pairs=rows,
                passed=len(rows)==2 and all(r['same'] for r in rows))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    report = verify(a.root,a.build)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    base.write(a.out,report)
    print('Matched stock and film',report['passed'])
