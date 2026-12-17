"""Retain every reserved slot when the first camera-step job ended before a batch seal."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_field_step_v1 as exp
from run_phase4_field_step_v1 import OUT,HOME,read,sha,check,SLOTS,emit

INSTALL = 'ba6e8d11f02782178deca13892029e9566d41f11cccc409cf50ad17776820976'


def collect():
    base = OUT.parent/(exp.ID+'_install')
    check(sha(base/'check.json')==INSTALL and read(base/'check.json')['exited']
          and read(base/'check.json')['start']==sha(OUT/'registration.json')
          and not any((OUT/k).exists() for k in ('lock.json','outcomes.json')),'not an interrupted run')
    batch = read(OUT/'registration.json')
    check(batch['binding']['field_protocol']==read(exp.SPEC) and sha(exp.SPEC)==exp.PIN
          and sha(OUT/'combined.lua')==batch['shutter'],'different reservation')
    slots = {}
    for i,n in enumerate(SLOTS):
        p = OUT/n
        check((p/'protocol.json').is_file(),'missing reservation')
        if i<2:
            d,r = read(p/'run.json'),read(p/'result.json')
            a = d['pair']
            near,wide = a['narrow'],a['wide']
            check(d['slot']==n and d['seed']==4241120+i and r['run_sha256']==sha(p/'run.json')
                  and r['batch_sha256']==sha(OUT/'registration.json') and r['dedicated']['exited']
                  and r['dedicated']['ports_free'] and r['outcome']=='rejected' and not r['passed']
                  and not d['closures'] and not a['accepted'] and not a['committed'] and 'field' not in d
                  and near['ms']>200 and near['late'] and not near['result']['bound']
                  and near['result']['decision']=='UNKNOWN','changed rejection')
            slots[n] = dict(status='rejected',reason=a['refusal'],wide_ms=wide['observer_wall_ms'],
                            wide_action=wide['action'],wide_raw=wide['raw_action'],narrow_ms=near['ms'],
                            narrow_decision=near['result']['decision'],processing_ms=a['processing_ms'])
        else:
            check(not any((p/k).exists() for k in ('run.json','result.json','final.json')),'unexpected result')
            if i==2:
                check(all((p/(arm+'_loaded.npz')).exists() for arm in ('psm1','psm3')),'missing preload')
            else:
                check(list(p.iterdir())==[p/'protocol.json'],'unexpected fourth trial')
            slots[n] = dict(status='interrupted_after_preload' if i==2 else 'not_started')
    files = {p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    return dict(id=exp.ID,installation=INSTALL,spec=exp.PIN,archiver=sha(Path(__file__)),files=files,
                slots=slots,verified=0,qualification=False,resume=False)


if __name__=='__main__':
    result = collect()
    out = OUT.parent/(exp.ID+'_interruption')
    out.mkdir(exist_ok=False)
    emit(out/'interruption.json',result)
    print(sha(out/'interruption.json'),len(result['files']))
