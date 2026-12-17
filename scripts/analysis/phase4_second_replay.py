"""Optical-only remeasurement of every support decision and second approach exposure."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_first_review_audit as old
from phase4_first_review_audit import read,emit,check,sha,SLOTS
import phase4_second_session as live


def setup(exp,pin):
    receipt = exp.REPORT/'lock.json'
    batch = old.audit.verify(exp,sha(receipt))
    check(pin==sha(exp.OUT/'lock.json') and batch['stage']==exp.ID,'wrong physical experiment')
    return dict(id=exp.ID,physical=pin,legacy=sha(receipt),script=sha(Path(__file__)),
                protocol=sha(exp.SPEC),slots=SLOTS)


def lock(out):
    return {key:sha(out/(key+'.json')) for key in ('start','predictions')}


def replay(folder,files,ask,eye):
    log = read(folder/'run.json')
    reference = None
    observed = dict(hold={},landmarks={})
    tags = list(log['hold'])
    check(tags==list(live.ORDER[:len(tags)]) and set(log['landmarks']).issubset(tags),'broken history')
    for tag in tags:
        pin = files[folder.name+'/'+tag+'.npz']
        arrays = old.frame(folder,tag,pin)
        row = log['observations'].get(tag) or log[tag]
        check(old.optics.fingerprint(arrays)==row['digest'] and np.array_equal(arrays[1]>0,arrays[2]),
              'invalid optical payload')
        for arr in arrays:
            arr.flags.writeable = False
        reference,item = live.measurement(ask,reference,arrays)
        observed['hold'][tag] = item
        if tag in ('post','park',*live.EXTENSION) and item['timing']['functional']:
            eye.reset()
            observed['landmarks'][tag] = live.eyes.capture(eye,arrays)
    return observed


def predict(exp,pin):
    out = exp.OUT/'continuation'
    check(not out.exists(),'duplicate prediction')
    with redirect_stdout(StringIO()):
        exp.parent.predict(exp,pin)
    plan = setup(exp,pin)
    out.mkdir(exist_ok=False)
    emit(out/'start.json',plan)
    files = read(exp.OUT/'lock.json')
    with patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),live.instruments() as (ask,eye):
        rows = {n:replay(exp.OUT/n,files,ask,eye) for n in SLOTS}
    check(setup(exp,pin)==plan,'changed inputs')
    emit(out/'predictions.json',rows)
    emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


def verify(exp,pin):
    out = exp.OUT/'continuation'
    check(sha(out/'lock.json')==pin and read(out/'lock.json')==lock(out)
          and read(out/'start.json')==setup(exp,sha(exp.OUT/'lock.json')),'unlocked review')
    first = read(exp.REPORT/'predictions.json')
    second = read(out/'predictions.json')
    check(list(first)==list(second)==SLOTS,'changed slots')
    return read(exp.OUT/'registration.json'),first,second
