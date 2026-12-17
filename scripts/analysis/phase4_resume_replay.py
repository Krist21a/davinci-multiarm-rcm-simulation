"""Reread the five wide images and two auxiliary WORK exposures before opening the physics log."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_resume_view as action
import phase4_view_replay as wide
from phase4_view_replay import camera,old,read,check,emit,sha,SLOTS,lock


def instant(row):
    return camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))


def optical(folder,files,measure):
    check(sha(folder/'run.json')==files[folder.name+'/run.json'],'unbound camera log')
    data = read(folder/'run.json')
    rows = {}
    decision = None
    for i,key in enumerate(action.KEYS):
        if folder.name+'/'+key+'.npz' not in files:
            continue
        check(i==len(rows),'missing wide exposure')
        pixels = wide.load(folder,files,key)
        row = data[key]
        at = instant(row)
        R,t = camera.check_proof(row['before'],at,row['before']['target'])
        now = action.step.read_image(measure,i,pixels)
        item = rows[key] = dict(digest=camera.optics.fingerprint(pixels),measurement=now,reading=None)
        if i==0:
            anchor,reference,origin = pixels,now,at
        else:
            item['reading'] = wide.track(anchor,pixels)
            try:
                decision = item['decision'] = action.decide(reference,now,origin,at,R,t,decision)
            except ValueError as exc:
                item['refusal'] = str(exc)
    return rows


def parked(folder,files,eye):
    images = {}
    for i,key in enumerate(action.clock.PARK):
        name = folder.name+'/'+key+'.npz'
        if name not in files:
            continue
        check(i==len(images),'missing restart exposure')
        arrays = old.frame(folder,key,files[name])
        check(np.array_equal(arrays[1]>0.,arrays[2]),'corrupt depth')
        for a in arrays:
            a.flags.writeable = False
        eye.reset()
        frame = action.s.live.eyes.capture(eye,arrays)
        check(frame['result']['digest']==old.optics.fingerprint(arrays),'unbound restart pixels')
        images[key] = frame
    return images


def setup(exp,pin):
    return dict(wide.setup(exp,pin),replay=sha(Path(__file__)),worker=sha(action.WORKER),
                action=sha(Path(action.__file__)),timeline=sha(Path(action.clock.__file__)))


def predict(exp,pin):
    root = exp.OUT/'resume'
    check(not root.exists() and sha(exp.OUT/'lock.json')==pin,'wrong or repeated input')
    with action.paused.development(),redirect_stdout(StringIO()):
        wide.previous.predict(exp,pin)
    plan = setup(exp,pin)
    root.mkdir(exist_ok=False)
    emit(root/'start.json',plan)
    files = read(exp.OUT/'lock.json')
    with patch.object(action.reader,'WORKER',action.WORKER),action.reader.channel() as measure:
        rows = {n:dict(wide=optical(exp.OUT/n,files,measure)) for n in SLOTS}
    with (patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),
          action.s.live.eyes.channel(*action.s.first.archive.constants()) as eye):
        for n in SLOTS:
            rows[n]['work'] = parked(exp.OUT/n,files,eye)
    check(setup(exp,pin)==plan,'changed evidence')
    emit(root/'predictions.json',rows)
    emit(root/'lock.json',lock(root))
    print('seal',sha(root/'lock.json'),flush=True)


def verify(exp,pin):
    root = exp.OUT/'resume'
    plan = read(root/'start.json')
    check(sha(root/'lock.json')==pin and read(root/'lock.json')==lock(root)
          and plan==setup(exp,sha(exp.OUT/'lock.json')),'unsealed recovery')
    rows = read(root/'predictions.json')
    check(list(rows)==list(SLOTS),'incomplete replay')
    return (*wide.previous.verify(exp,plan['chain']),rows)
