"""Score first-stage v2 on the original independent motion and geometry gates."""
from pathlib import Path
from unittest.mock import patch

import phase4_first_stage_audit as original
from phase4_first_stage_audit import (read,sha,emit,check,archive,shutter,host,window,SLOTS,
                                      verify,native,summarize)
import phase4_first_reserve as control
import phase4_first_once as eye
import run_phase4_retained_work as lens


def receipts(log):
    check(log['restored'] is True and bool(log['observations']),'unreleased lens')
    for i,(tag,row) in enumerate(log['observations'].items(),1):
        lens.validate_session(row['lens'],i)
        shot = row['shutter']
        check(tag==control.ORDER[i-1] and shot['serial']==i
              and all(shutter.matches(shot[k],lens.WORK) for k in ('before','during','after')),
              'changed WORK lens')
    check(not log['returned'] or len(log['observations'])==lens.SHOTS,'short completed session')


def score(experiment,pin):
    batch = verify(experiment,pin)
    out = experiment.OUT/'audit'
    runtime = native.LuaRuntime()
    grades = {}
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          patch.object(original,'Sequence',control.Sequence),eye.channel(archive.constants()) as camera):
        for k in SLOTS:
            folder = experiment.OUT/k
            receipts(read(folder/'run.json'))
            grades[k] = original.audit(folder,batch,camera,runtime)
    stats = summarize(grades)
    verify(experiment,pin)
    out.mkdir(exist_ok=False)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(stats,scores=sha(out/'scores.json'),lock=pin,
                                 start=sha(experiment.OUT/'registration.json'),audit=sha(Path(__file__)),
                                 restored=len(grades),original_audit=sha(Path(original.__file__))))
    print(stats,flush=True)
