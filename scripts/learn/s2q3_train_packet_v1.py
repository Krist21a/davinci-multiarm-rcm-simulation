import numpy as np


def packet(folder,rec,index,checked,read,allow):
    path=folder/'sensors.json';allow.add(path)
    fs=read(checked(path,rec['sensors']))
    assert rec['index']==index and rec['outcome']=='complete' and rec['attempt']==1 and rec['frames']==len(fs)==10
    assert [f['role'] for f in fs]==['work_ref','review_ref']+['work','review']*4
    out=[]
    for n in (1,9):
        f=fs[n];assert set(f)=={'serial','role','file','sha256','tick','R','t','K'} and f['serial']==n and f['file']==f'sensor_{n:03d}.npz'
        path=folder/f['file'];allow.add(path)
        with np.load(checked(path,f['sha256']),allow_pickle=False) as z:
            assert set(z.files)=={'rgb','depth','native_depth','K'} and np.array_equal(z['K'],f['K'])
            rgb,depth=z['rgb'],z['depth']
        assert rgb.shape==(960,1280,3) and rgb.dtype==np.uint8 and depth.shape==rgb.shape[:2] and depth.dtype==np.float32 and np.isfinite(depth).all() and (depth>=0).all()
        out.append((f,rgb,depth))
    assert fs[1]['tick']<fs[9]['tick'] and fs[1]['K']==fs[9]['K'] and all(np.allclose(fs[1][k],fs[9][k],atol=1e-7,rtol=0) for k in ('R','t'))
    return out
