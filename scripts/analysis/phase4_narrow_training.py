"""Extract and audit sealed training families while fixed-command acquisition runs."""
import argparse
from pathlib import Path
import time

import phase4_narrow_audit as audit
from phase4_narrow_audit import live,blind,cohorts,PIN,sha,check,read


def stream(raw,pred,out,build,height,wait_seconds):
    reg = live.checked(build,height)
    check(sha(blind.PLAN)==PIN,'wrong schedule')
    out.mkdir(parents=True,exist_ok=True)
    previous = PIN
    for i in cohorts()['train']:
        name = f'family_{i:03d}'
        received = raw/'train'/name/'acquired.json'
        start = time.monotonic()
        while not received.is_file():
            if time.monotonic()-start>=wait_seconds:
                print('no sealed acquisition',i,flush=True)
                return
            time.sleep(10.)
        if not (pred/(name+'.lock.json')).exists():
            blind.advance_training(raw,pred)
        seal = audit.check_training(pred,i)
        if (out/(name+'.json')).exists():
            item = audit.verified_family(out,pred,'train',i,seal)
            check(sha(received)==item['acquired'] and read(received)['previous']==previous,'rebound input')
        else:
            item,clouds = audit.inspect(raw,pred,build,height,'train',i,previous,reg,seal)
            audit.save(out,name,item,clouds)
        previous = item['acquired']
        print('audited training family',i,'loads',item['loads_ok'],
              'matched',sum(x['matched'] for x in item['pairs']),flush=True)
    if not (pred/'lock.json').exists():
        check(blind.advance_training(raw,pred)=='complete','missing seal')
    audit.audit_split(raw,pred,out,build,height,'train',[])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','pred','build','height','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--wait-seconds',type=int,default=600)
    a=p.parse_args()
    stream(a.raw,a.pred,a.out,a.build,a.height,a.wait_seconds)
