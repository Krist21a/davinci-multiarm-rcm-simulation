"""Binding checks and common read-only split boundary for the signed Stage 1 amendment."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import markerless_stage1_data as data
from cache_s1b_v2 import CAD_SHA, write

HERE = Path(__file__).resolve().parent
ROOT = data.ROOT.parent
PARENT = '614bdbe6714a2db45534a63537de74fcb392b68b45ff321f44e2d0509a00e4ad'
SIGNED = '905704ff9a16f8acf9aab08708d83fec8c7c7d31bfeae43cf42be3b374174e4f'


def read(path):
    return json.loads(Path(path).read_bytes())


def bind(split):
    if split not in ('D_train','D_cal'):
        raise ValueError('only D_train or separately authorized D_cal')
    denied = {'h1_holdout','d_val'} | ({'d_cal'} if split=='D_train' else set())
    def guard(event,args):
        if event in ('open','os.listdir','os.scandir') and isinstance(args[0],(str,bytes)):
            p = Path(args[0].decode() if isinstance(args[0],bytes) else args[0])
            if denied.intersection(s.lower() for s in p.parts):
                raise PermissionError('locked dataset split')
    sys.addaudithook(guard)
    data.checked(data.PROTOCOL_PATH,PARENT)
    data.load_registered_protocol()
    a = read(data.checked(data.PROTOCOL_PATH.with_name('markerless_stage1_v1_1.json'),SIGNED))
    if not a['status'].startswith('REGISTERED') or a['parent_protocol']['sha256']!=PARENT:
        raise ValueError('binding registration mismatch')
    d = a['diagnostic_basis']
    for key in ('development_audit','s1_diag_v2_registration','s1_diag_v2_diagnostic'):
        data.checked(data.REPO/d[key+'_path'],d[key+'_sha256'])


def sources(*names):
    return {n:data.sha(HERE/n) for n in names}


def verify_sources(reg):
    if reg['amendment_sha256']!=SIGNED:
        raise ValueError('unregistered model')
    for n,digest in reg['source_sha256'].items():
        data.checked(HERE/n,digest)


def fingerprint(frames):
    return hashlib.sha256(''.join(r['sha256'] for r in frames).encode()).hexdigest()


def cutter(storage):
    with np.load(data.checked(storage/'s1_stage1_cad_v1.npz',CAD_SHA),allow_pickle=False) as a:
        return {k[7:]:a[k] for k in a.files if k.startswith('420179_')}


def decoded(a,row,view):
    rgb,z,k,_ = data.sensor_crop(a,row,view,'stream_rgbd')
    return rgb,z,k
