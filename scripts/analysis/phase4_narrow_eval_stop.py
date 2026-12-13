"""Account for a stopped evaluation by indices alone. No images or structure."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_narrow_v3 as v3
from phase4_narrow_v3 import read,put,sha,check,blind


def inspect(root):
    pin = sha(v3.PLAN)
    start = read(root/'evaluation.start.json')
    ids = v3.acquisition.cohort(read(v3.PLAN),'evaluation')
    check(start['families']==ids and ids[16]==51 and start['schedule']==pin
          and start['model']==sha(v3.HOME/'calibration.json')==sha(root/'analysis/calibration.json')
          and start['predecessors']==read(v3.HOME/'calibration.json')['audits'],'unbound evaluation')
    check(not (root/'evaluation.finish.json').exists() and not list((root/'analysis').glob('evaluation*')),
          'evaluation already released')
    group = root/'evaluation'
    expected = [f'family_{i:03d}' for i in ids[:17]]
    check([p.name for p in sorted(group.glob('family_*'))]==expected,'unexpected continuation')
    chain,files = pin,{}
    for j,name in enumerate(expected):
        folder = group/name
        index = folder/'acquired.json'
        rec = read(index)
        check(rec['previous']==chain and rec['schedule']==pin and rec['split']=='evaluation'
              and rec['family']==ids[j] and rec['complete']==(j<16)
              and rec['files']['outcomes.json']==sha(folder/'outcomes.json')
              and rec['files']['registration.json']==sha(folder/'registration.json'),'chain drift')
        states = read(folder/'outcomes.json')
        check(set(states)==set(blind.NAMES),'case drift')
        counts = {}
        for k,slot in enumerate(blind.NAMES):
            failed = j==16 and k>=4
            names = sorted(p.stem for p in (folder/slot).glob('0*.npz'))
            check(states[slot]==('rejected' if failed else 'completed')
                  and names==blind.SHOTS[:6 if failed else 10],'unexpected outcome')
            counts[slot] = len(names)
        chain = sha(index)
        files[name] = dict(acquired=chain,outcomes=states,shutters=counts)
    return dict(schedule=pin,source=sha(Path(__file__)),predecessor=start['model'],
                cohort_start=sha(root/'evaluation.start.json'),files=files,
                scheduled=256,started=136,rejected=4,never_started=120,interrupted=51,
                complete=False,predictions=False,scoring=False,qualified=False,online=False,
                status='INCONCLUSIVE_INCOMPLETE_EVALUATION',
                scope='File names and acquisition indices only. No image, support, sidecar or endpoint access.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    doc = inspect(a.root)
    put(a.out,doc)
    print(doc['status'],sha(a.out))
