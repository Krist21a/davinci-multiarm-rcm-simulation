"""Read only optical inputs until the decisions for every rehearsal are sealed."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_chain_distal_replay as previous
from phase4_chain_replay import old,read,check,emit,sha,SLOTS,live,lock
import phase4_relax_session as session


def setup(exp,pin):
    root = exp.OUT
    check(sha(root/'lock.json')==pin,'different acquisition')
    return dict(id=exp.ID,slots=list(SLOTS),physical=pin,chain=sha(root/'chain/lock.json'),
                reader=sha(Path(__file__)),parent=sha(Path(previous.__file__)),
                support=sha(Path(session.optical.__file__)),spec=sha(exp.SPEC))


def one(folder,files,ask):
    d = read(folder/'run.json')
    keys = d.get('recovery',{}).get('observed',[])
    check(len(keys)<=8 and keys==['recovery_'+str(i) for i in range(len(keys))]
          and set(keys)=={k for k in d if k.startswith('recovery_')},'wrong recovery sequence')
    if not keys:
        return {}
    def frame(key):
        name = folder.name+'/'+key+'.npz'
        pixels = old.frame(folder,key,files[name])
        item = d['observations'][key] if key=='arrival' else d[key]
        check(old.optics.fingerprint(pixels)==item['digest'] and np.array_equal(pixels[1]>0,pixels[2]),
              'changed recovery image')
        for array in pixels:
            array.flags.writeable = False
        return pixels
    reference,ref = live.measurement(ask,None,frame('arrival'))
    check(ref['reply']==d['hold']['arrival']['reply'] and ref['ids']==d['hold']['arrival']['ids'],
          'reference drift')
    return {key:live.measurement(ask,reference,frame(key))[1] for key in keys}


def predict(exp,pin):
    root = exp.OUT/'recovery'
    check(not root.exists(),'repeat recovery observation')
    with redirect_stdout(StringIO()):
        previous.predict(exp,pin)
    plan = setup(exp,pin)
    root.mkdir(exist_ok=False)
    emit(root/'start.json',plan)
    files = read(exp.OUT/'lock.json')
    with patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),live.instruments() as (ask,_):
        rows = {n:one(exp.OUT/n,files,ask) for n in SLOTS}
    check(plan==setup(exp,pin),'changed input')
    emit(root/'predictions.json',rows)
    emit(root/'lock.json',lock(root))
    print('seal',sha(root/'lock.json'),flush=True)


def verify(exp,pin):
    root = exp.OUT/'recovery'
    start = read(root/'start.json')
    check(pin==sha(root/'lock.json') and read(root/'lock.json')==lock(root)
          and start==setup(exp,sha(exp.OUT/'lock.json')),'unsealed inspection')
    rows = read(root/'predictions.json')
    check(list(rows)==list(SLOTS),'changed population')
    return (*previous.verify(exp,start['chain']),rows)
