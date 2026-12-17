"""Read the recorded wide images without consulting the disturbance type, pose or physics."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage,signal

import phase4_chain_distal_replay as previous
from phase4_chain_replay import old,read,check,emit,sha,SLOTS,live,lock
import phase4_view_shutter as camera

KEYS = ('field_reference','field_1','field_2')


def edge(rgb):
    # Average over two-pixel cells. Use edge strength to ignore a uniform brightness change.
    grey = rgb.astype(np.float32).mean(axis=2)
    grey = grey.reshape(480,2,640,2).mean(axis=(1,3))
    return np.hypot(ndimage.sobel(grey,0),ndimage.sobel(grey,1))


def track(reference,current):
    """Image-only displacement of the central field, with an independent foreground mask."""
    ref,z0,v0 = reference
    rgb,z,valid = current
    a = edge(ref)[150:330,200:440]
    b = edge(rgb)[70:410,120:520]
    a -= a.mean()
    length = float(np.linalg.norm(a))
    check(length>0.,'no optical contrast')
    # Normalized correlation over all translations within 160 pixels of the reference.
    def sums(x):
        s = np.pad(x.astype(float).cumsum(0).cumsum(1),((1,0),(1,0)))
        h,w = a.shape
        return s[h:,w:]-s[:-h,w:]-s[h:,:-w]+s[:-h,:-w]
    norm = length*np.sqrt(np.maximum(0.,sums(b*b)-sums(b)**2/a.size))
    match = signal.correlate(b,a,mode='valid',method='fft')/np.maximum(1.e-6,norm)
    y,x = np.unravel_index(np.argmax(match),match.shape)
    offset = [int(2*(u-80)) for u in (x,y)]
    # Depth relative to the observed bank and the same ray of the reference, never a fixture pose.
    mask = valid[300:660,400:880]
    check(mask.sum()>=100,'missing central depth')
    depth = float(np.median(z[300:660,400:880][mask]))
    new = valid&(z<.55*depth)&(~v0|(z<.55*z0))
    labels,_ = ndimage.label(new)
    objects = []
    for i,(yy,xx) in enumerate(ndimage.find_objects(labels),1):
        if (yy.stop-yy.start)*(xx.stop-xx.start)<64:
            continue
        pixels = labels[yy,xx]==i
        if pixels.sum()<64:
            continue
        rows,cols = np.nonzero(pixels)
        center = [float(xx.start+cols.mean()),float(yy.start+rows.mean())]
        objects.append(dict(center=center,count=int(pixels.sum()),depth=float(np.median(z[yy,xx][pixels])),
                            bounds=[xx.start,yy.start,xx.stop-1,yy.stop-1]))
    return dict(delta_px=offset,correlation=float(match[y,x]),depth=depth,
                foreground=sorted(objects,key=lambda o:-o['count']))


def setup(exp,pin):
    check(sha(exp.OUT/'lock.json')==pin,'different acquisition')
    return dict(id=exp.ID,slots=list(SLOTS),physical=pin,chain=sha(exp.OUT/'chain/lock.json'),
                reader=sha(Path(__file__)),parent=sha(Path(previous.__file__)),
                camera=sha(Path(camera.__file__)),spec=sha(exp.SPEC))


def load(folder,files,key):
    pin = files[folder.name+'/'+key+'.npz']
    path = folder/(key+'.npz')
    check(sha(path)==pin,'unbound full-field frame')
    with np.load(path,allow_pickle=False) as raw,patch.dict(camera.packet.VIEWS,wide=(1280,960,70)):
        check(raw.files==['rgb','depth','valid'],'non-optical fields')
        frames = camera.packet.packet('wide',tuple(raw[k] for k in raw.files))
    for a in frames:
        a.flags.writeable = False
    return frames


def one(folder,files):
    present = [k for k in KEYS if folder.name+'/'+k+'.npz' in files]
    check(present==list(KEYS[:len(present)]),'out-of-order field')
    results = {}
    for i,key in enumerate(present):
        pixels = load(folder,files,key)
        if not i:
            anchor = pixels
        results[key] = dict(digest=camera.optics.fingerprint(pixels),reading=track(anchor,pixels) if i else None)
    return results


def predict(exp,pin):
    root = exp.OUT/'field'
    check(not root.exists(),'repeat field observation')
    with redirect_stdout(StringIO()):
        previous.predict(exp,pin)
    plan = setup(exp,pin)
    root.mkdir(exist_ok=False)
    emit(root/'start.json',plan)
    files = read(exp.OUT/'lock.json')
    rows = {n:one(exp.OUT/n,files) for n in SLOTS}
    check(plan==setup(exp,pin),'changed input')
    emit(root/'predictions.json',rows)
    emit(root/'lock.json',lock(root))
    print('seal',sha(root/'lock.json'),flush=True)


def verify(exp,pin):
    root = exp.OUT/'field'
    start = read(root/'start.json')
    check(pin==sha(root/'lock.json') and read(root/'lock.json')==lock(root)
          and start==setup(exp,sha(exp.OUT/'lock.json')),'unsealed inspection')
    rows = read(root/'predictions.json')
    check(list(rows)==list(SLOTS),'changed population')
    return (*previous.verify(exp,start['chain']),rows)
