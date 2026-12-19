"""Preserve the four V1 attempts without issuing a successful collection lock."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
from run_phase4_dual_confirmation_v1 import ID,OUT,SLOTS,read,sha,emit,check,registration,ROOT


def receipt():
    check(not (OUT/'lock.json').exists() and read(OUT/'registration.json')==registration(),
          'different attempt or already accepted')
    outcomes = read(OUT/'outcomes.json')
    check(list(outcomes)==list(SLOTS) and list(outcomes.values())==['rejected']*2+['infrastructure_error']*2,
          'different failure population')
    rows = {}
    for k in SLOTS:
        p = OUT/k
        r = read(p/'result.json')
        d = read(p/'run.json')
        check(r['outcome']==outcomes[k] and r['dedicated']['exited'] and r['dedicated']['ports_free'] and
              sha(p/'run.json')==r['run_sha256'] and not r['passed'],'missing shutdown or changed attempt')
        if r['outcome']=='infrastructure_error':
            check("self.extra(tag,hd,i+1" in r['traceback'] and "'list' object is not callable"==r['error']
                  and len(d['dual_evidence'])==4 and 'split_wide_5' not in d and
                  d['recovery_4']['decision']['transition']=='COMPLETE','different fault')
        rows[k] = dict(steps=len(r['monitor']),error=r['error'],phase=r['phase'],paired=len(d['dual_evidence']),
                       exited=r['dedicated']['exited'],ports_free=r['dedicated']['ports_free'])
    files = {p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*'))
             if p.is_file() and p!=OUT/'interruption.json'}
    return dict(id=ID,eligible=False,qualification=False,rows=rows,files=files,
                auditor=sha(Path(__file__)),source=Path(__file__).relative_to(ROOT).as_posix())


if __name__=='__main__':
    dest = OUT/'interruption.json'
    proof = receipt()
    if not dest.exists():
        emit(dest,proof)
    check(read(dest)==proof,'interrupted record changed')
    print('seal',sha(dest),flush=True)
