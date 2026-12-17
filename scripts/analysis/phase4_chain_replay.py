"""Independent read of each progress image. Never use a structural label to issue a query."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import phase4_second_bite_tracking_audit as prior
import phase4_chain_session as session
from phase4_chain_session import chain,live,tracked
import numpy as np
import phase4_narrow_overlap as narrow
from phase4_second_replay import old,read,emit,check,sha,SLOTS,lock
from phase4_progress_session import paired,aligned,control


def setup(exp,pin):
    root = exp.OUT
    check(pin==sha(root/'lock.json'),'changed physical receipt')
    return dict(script=sha(Path(__file__)),parent=sha(Path(prior.replay.__file__)),physical=pin,
                optical=sha(root/'continuation/lock.json'),initial=sha(root/'audit/lock.json'),
                protocol=sha(exp.SPEC),slots=SLOTS,id=exp.ID)


def pixels(exp,folder,files,pipe,observer):
    data = read(folder/'run.json')
    paired.bind.reset(pipe,observer)
    views = {}
    for i,key in enumerate(chain.VISITS):
        if key not in data:
            break
        entry = data[key]
        tag,index = ('arrival',1) if not i else ('park',i)
        wide,detail = [exp.sensor.load(folder,tag,index,k,entry['frames'],files) for k in exp.KINDS]
        mapped = aligned.replay_pixels(*wide[:2]) if i else (paired.bind.response.mapped(wide[0]),wide[1])
        R,t = exp.sensor.validate_camera(entry)
        token = (i,5+8*i if i else 4)
        fn = aligned.POST if i else paired.host.wide_read
        row = fn(pipe,mapped,token,not i,dict(R=R,t=t))
        call = observer.read(detail)
        if not i:
            commit = entry['committed']
            check(pipe.request(dict(commit=commit,tick=4,state='READ'))==dict(committed=commit),
                  'different initial commitment')
            check(commit or 'second' not in data,'continued after refused intact reference')
        views[key] = dict(wide=row,wide_hash=paired.host.optics.fingerprint(mapped),
                          narrow=call,narrow_hash=paired.host.optics.fingerprint(detail))
    return views


def subsequent(folder,files,ask,eye):
    log = read(folder/'run.json')
    output = {}
    if not log['cycles']:
        return output
    history = tracked.History()
    reference = None

    def frame(tag):
        arrays = old.frame(folder,tag,files[folder.name+'/'+tag+'.npz'])
        row = log['observations'].get(tag) or log[tag]
        check(old.optics.fingerprint(arrays)==row['digest'] and np.array_equal(arrays[1]>0,arrays[2]),
              'corrupt continuation pixels')
        for arr in arrays:
            arr.flags.writeable = False
        return arrays

    for tag in tracked.ORDER:
        reference,event = history.measure(ask,reference,frame(tag))
        check(event['timing']['functional'] and event['ids']==log['hold'][tag]['ids']
              and event['reply']==log['hold'][tag]['reply'],'different initial support')
    for n in (2,3):
        if str(n) not in log['cycles']:
            break
        item = output[str(n)] = dict(hold={},images={})
        for i,tag in enumerate(chain.tags(n)):
            if tag not in log:
                break
            arrays = frame(tag)
            prev = history.frames[chain.adjacent(n,i)]
            _,current,event = tracked.bridge.read(ask,reference,prev,arrays,True)
            history.frames[tag] = current
            item['hold'][tag] = event
            if not event['timing']['functional']:
                break
            eye.reset()
            item['images'][tag] = live.eyes.capture(eye,arrays)
    return output


def predict(exp,pin):
    root = exp.OUT/'chain'
    check(not root.exists(),'duplicate progress read')
    with redirect_stdout(StringIO()):
        prior.predict(exp,pin)
    plan = setup(exp,pin)
    root.mkdir(exist_ok=False)
    emit(root/'start.json',plan)
    files = read(exp.OUT/'lock.json')
    models,selection = paired.host.parameters()
    with (patch.object(exp.sensor,'OUT',exp.OUT),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS),
          exp.parent.channel()() as pipe,narrow.channel(models,selection) as camera):
        rows = {n:dict(pairs=pixels(exp,exp.OUT/n,files,pipe,camera),gauge=[]) for n in SLOTS}
    with (paired.review.gauge.channel(*old.archive.constants(),True) as reader,
          patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for n,r in rows.items():
            reader.reset()
            folder = exp.OUT/n
            data = read(folder/'run.json')
            for tag in ('arrival','post','park',*control.POST,*chain.tags(2)[6:],*chain.tags(3)[6:]):
                if tag not in data.get('observations',{}) and tag not in data:
                    break
                frame = old.frame(folder,tag,files[n+'/'+tag+'.npz'])
                r['gauge'].append(reader.read(frame))
    if any(read(exp.OUT/n/'run.json')['cycles'] for n in rows):
        with patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),live.instruments() as (ask,eye):
            for n,r in rows.items():
                r['cycles'] = subsequent(exp.OUT/n,files,ask,eye)
    check(plan==setup(exp,pin),'changed optical inputs')
    emit(root/'predictions.json',rows)
    emit(root/'lock.json',lock(root))
    print('seal',sha(root/'lock.json'),flush=True)


def verify(exp,pin):
    root = exp.OUT/'chain'
    info = read(root/'start.json')
    check(sha(root/'lock.json')==pin and read(root/'lock.json')==lock(root)
          and info==setup(exp,sha(exp.OUT/'lock.json')),'unsealed progress')
    batch,initial,second = prior.replay.verify(exp,info['optical'])
    rows = read(root/'predictions.json')
    check(list(rows)==SLOTS,'missing progress stream')
    return batch,initial,second,rows
