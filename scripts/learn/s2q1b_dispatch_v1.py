"""One-attempt fixed-wave process dispatcher. Decision logic is supplied by the registration."""
from concurrent.futures import ThreadPoolExecutor
import shutil
import subprocess
import sys
import traceback


def run(spec):
    spec.boundary('capture');spec.verified()
    js=spec.jobs();proc=spec.process_check();assert proc['ok'] and not any(spec.STORE.iterdir())
    spec.put(spec.OUT/'scan_started.json',dict(protocol=spec.sha(spec.PROTO),process_check=proc))
    attempts=[];audit={};failure=None
    def launch(i):
        try:return subprocess.run([sys.executable,'-B',str(spec.SELF),'worker',str(i)],check=False).returncode
        except OSError:return -1
    try:
        book=spec.new_book(audit)
        with ThreadPoolExecutor(4) as pool:
            for first in range(0,len(js),4):
                if shutil.disk_usage(spec.STORE).free<20*1024**3:raise RuntimeError('disk headroom')
                codes=list(pool.map(launch,range(first,first+4)))
                for i,code in enumerate(codes,first):
                    p=spec.STORE/f'ep{i:03d}'/'receipt.json'
                    rec=spec.read(p) if p.is_file() else dict(index=i,frames=0,outcome='missing_receipt')
                    attempts.append(dict(rec,returncode=code,receipt_sha=spec.sha(p) if p.is_file() else None))
                if any(r['returncode'] or r['outcome']!='complete' for r in attempts[-4:]):raise RuntimeError('worker hard stop')
                spec.inspect_wave(attempts[-4:],book,audit)
                print('complete',len(attempts),'of',len(js),flush=True)
    except Exception:failure=traceback.format_exc()
    proc=spec.process_check()
    complete=sum(r['outcome']=='complete' and r['returncode']==0 for r in attempts)
    spec.put(spec.OUT/'scan_receipt.json',dict(protocol=spec.sha(spec.PROTO),attempts=attempts,unattempted=len(js)-len(attempts),complete=complete,process_check=proc,failure=failure,audit=audit))
    return not failure and complete==len(js) and proc['ok']
