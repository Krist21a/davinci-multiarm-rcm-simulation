"""Archive only the first-look camera files of the sealed narrow v3 training split.

Packing and verification never remove inputs. Restore writes missing files only.
The three Python sources and two compression references travel with the archive.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import shutil
from zipfile import ZipFile, ZIP_STORED
import zlib

import numpy as np
import phase4_delta as delta
import phase4_camera_archive as camera

RECEIPT = 'a84bd184f5813a261fab46a837c41bf7e78dc5e275a50b21e88390225b59aab4'
CODECS = {
    'phase4_delta.py':'227b629c16530a3839a42d1fefe6c47f5696b6407d14707155bf046d6da746ae',
    'phase4_camera_archive.py':'ea4c50cb06f3e791eda426c5e2b7584b5c4a126c5599b103a47afb6782efc1b2',
}
SLOTS = [f'probe_{b}_{s}' for b in range(4) for s in range(2)]
FORMAT = 'phase4_narrow_v3_train_delta_1'
POLICY = ('All 48 sealed training families, 384 sequences, 3840 camera NPZ files. Require every '
          'capture and prediction hash to match. Reconstruct independently from disk after packing '
          'and require equality of the entire original NPZ byte stream, including container metadata. '
          'No mechanical, scoring, calibration, evaluation, qualification or holdout files are packed. '
          'Existing files are never overwritten or deleted.')


def check(ok,message):
    if not ok:
        raise ValueError(message)


def hashed(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def read(path,pin):
    data = path.read_bytes()
    check(sha256(data).hexdigest()==pin,f'changed file {path}')
    return json.loads(data)


def save(path,doc):
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(doc,f,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    return hashed(path)


def version():
    return dict(python=platform.python_version(),numpy=np.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION,
                byteorder=np.dtype('uint32').str)


def safe(root,relative):
    check(re.fullmatch(r'[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*',relative)
          and not any(i in ('.','..') for i in relative.split('/')),'invalid relative path')
    path = root
    for name in relative.split('/'):
        path = path/name
        check(not path.is_symlink() and not path.is_junction(),f'linked path {path}')
    check(path.resolve()==path and path.is_relative_to(root),'path escape')
    return path


def index(study,receipt):
    """Bind original bytes to the archived acquisition chain and the two locked records."""
    spec = read(receipt,RECEIPT)
    audit = read(study/'analysis/train-audit/audit.json',spec['audits']['train'])
    lock = read(study/'analysis/train-pred/lock.json',spec['predictions'])
    check(spec['split']==audit['split']=='train' and spec['ready'] and lock['complete']
          and audit['lock']==spec['predictions'] and audit['schedule']==spec['schedule']
          and list(audit['files'])==list(lock['files']) and len(lock['files'])==48,'unsealed split')
    rows = {}
    previous = spec['schedule']
    for name,pin in audit['files'].items():
        check(re.fullmatch(r'family_\d{3}',name),'bad family name')
        group = safe(study,'train/'+name)
        grade = read(study/'analysis/train-audit'/(name+'.json'),pin)
        pred = read(study/'analysis/train-pred'/(name+'.json'),lock['files'][name])
        family = read(group/'acquired.json',grade['acquired'])
        check(family['complete'] and family['previous']==previous and family['split']==grade['split']=='train'
              and family['schedule']==grade['schedule']==spec['schedule']
              and name==f"family_{family['family']:03d}" and grade['predictions']==lock['files'][name]
              and list(pred)==SLOTS,'broken training chain')
        previous = grade['acquired']
        reg = read(group/'registration.json',family['files']['registration.json'])
        check(list(reg['probes'])==SLOTS and reg['split']=='train','wrong registration')
        for slot,entry in zip(SLOTS,grade['episodes'],strict=True):
            check(entry['name']==slot and entry['run_sha256']==family['files'][slot+'/run.json'],'wrong run')
            run = read(safe(group,slot+'/run.json'),entry['run_sha256'])
            files = {}
            for shot in delta.SHOTS:
                key = shot[:-4]
                src = safe(group,slot+'/'+shot)
                h = run['captures'][key]['sha256']
                check(pred[slot][key]['sha256']==h and src.is_file(),'missing or divergent exposure')
                files[shot] = dict(original=h,size=src.stat().st_size)
            rows[name+'/'+slot] = dict(seed=reg['probes'][slot]['seed'],files=files)
    check(previous==spec['acquisitions'] and len(rows)==384,'incomplete training chain')
    return rows


def archive_path(archive,key):
    check(re.fullmatch(r'family_\d{3}/probe_[0-3]_[01]',key),'not a training slot')
    return safe(archive,'episodes/'+key.replace('/','-')+'.zip')


def encode(train,archive,bg,key,row):
    path = archive_path(archive,key)
    seq = delta.Sequence(bg,row['seed'])
    files = {}
    with path.open('xb') as stream:
        with ZipFile(stream,'w',compression=ZIP_STORED) as store:
            for name in delta.SHOTS:
                src = safe(train,key+'/'+name)
                item = row['files'][name]
                check(src.stat().st_size==item['size'],'source size changed')
                arrays = camera.exposure(src,item['original'])
                buf = BytesIO()
                seq.encode(buf,name,*arrays)
                data = buf.getvalue()
                store.writestr(name,data)
                files[name] = dict(item,delta=sha256(data).hexdigest())
        stream.flush()
        os.fsync(stream.fileno())
    return dict(seed=row['seed'],files=files,sha256=hashed(path),size=path.stat().st_size)


def original_bytes(seq,data,name,item):
    arrays = seq.decode(data,name,item['delta'])
    buf = BytesIO()
    camera.write(buf,*arrays)
    raw = buf.getvalue()
    check(len(raw)==item['size'] and sha256(raw).hexdigest()==item['original'],'NPZ reproduction failed')
    return raw


def decode(archive,bg,key,row,train=None,dest=None):
    path = archive_path(archive,key)
    check(hashed(path)==row['sha256'] and path.stat().st_size==row['size'],'changed episode')
    seq = delta.Sequence(bg,row['seed'])
    restored = 0
    with ZipFile(path) as store:
        check(store.namelist()==list(row['files'])==delta.SHOTS,'unexpected sequence')
        for name,item in row['files'].items():
            raw = original_bytes(seq,store.read(name),name,item)
            if train is not None:
                check(safe(train,key+'/'+name).read_bytes()==raw,'source bytes changed')
            if dest is not None:
                target = safe(dest,key+'/'+name)
                if not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open('xb') as f:
                        f.write(raw)
                        f.flush()
                        os.fsync(f.fileno())
                    restored += 1
                check(target.read_bytes()==raw,f'destination differs {target}')
    return restored


def process(rows,workers,action):
    check(1<=workers<=8,'invalid worker count')
    result = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {key:pool.submit(action,key,row) for key,row in rows.items()}
        try:
            for i,(key,task) in enumerate(tasks.items(),1):
                result[key] = task.result()
                if i%8==0:
                    print('episodes',i,'of',len(rows),flush=True)
        finally:
            for future in tasks.values():
                future.cancel()
    return result


def sources():
    return {**CODECS,Path(__file__).name:hashed(Path(__file__))}


def pack(args):
    study = args.study.resolve(strict=True)
    archive = args.archive.resolve()
    refs = args.dictionary.resolve(strict=True)
    check(not archive.is_relative_to(study) and not archive.is_relative_to(refs),'overlapping paths')
    receipt = Path(__file__).resolve().parents[2]/'validation/task/phase4_narrow_development_v3/train-receipt.json'
    rows = index(study,receipt)
    total = sum(v['size'] for r in rows.values() for v in r['files'].values())
    check(total==34946110561,'unexpected volume')
    check(shutil.disk_usage(archive.parent).free>=17*2**30,'insufficient reserve')
    archive.mkdir(exist_ok=False)
    (archive/'episodes').mkdir()
    (archive/'dictionary').mkdir()
    for name,pin in sources().items():
        shutil.copyfile(Path(__file__).with_name(name),archive/name)
        check(hashed(archive/name)==pin,'changed decoder')
    for name,pin in delta.DICTIONARY.items():
        shutil.copyfile(refs/name,archive/'dictionary'/name)
        check(hashed(archive/'dictionary'/name)==pin,'wrong dictionary')
    bg = delta.dictionary(archive/'dictionary')
    save(archive/'plan.json',dict(policy=POLICY,receipt=RECEIPT,runtime=version(),sources=sources()))
    def one(key,row):
        check(shutil.disk_usage(archive).free>=13*2**30,'reserve reached')
        return encode(study/'train',archive,bg,key,row)
    episodes = process(rows,args.workers,one)
    doc = dict(format=FORMAT,plan=hashed(archive/'plan.json'),receipt=RECEIPT,
               runtime=version(),sources=sources(),dictionary=delta.DICTIONARY,
               original_bytes=total,packed_bytes=sum(r['size'] for r in episodes.values()),episodes=episodes)
    print('manifest',save(archive/'manifest.json',doc),flush=True)


def unpack(args):
    archive = args.archive.resolve(strict=True)
    doc = read(archive/'manifest.json',args.pin)
    check(doc['format']==FORMAT and doc['receipt']==RECEIPT and doc['runtime']==version()
          and doc['dictionary']==delta.DICTIONARY and doc['sources']==sources()
          and read(archive/'plan.json',doc['plan'])==dict(policy=POLICY,receipt=RECEIPT,runtime=version(),sources=sources())
          and all(hashed(archive/name)==h for name,h in sources().items()),'decoder or version mismatch')
    bg = delta.dictionary(archive/'dictionary')
    rows = doc['episodes']
    check(len(rows)==384 and sum(len(r['files']) for r in rows.values())==3840,'missing episodes')
    train = dest = None
    if args.action=='verify':
        study = args.study.resolve(strict=True)
        receipt = Path(__file__).resolve().parents[2]/'validation/task/phase4_narrow_development_v3/train-receipt.json'
        original = index(study,receipt)
        check(list(rows)==list(original) and all(r['seed']==original[k]['seed'] and
              all(dict(size=t['size'],original=t['original'])==original[k]['files'][f]
                  for f,t in r['files'].items()) for k,r in rows.items()),'changed source manifest')
        train = study/'train'
    else:
        if args.episode:
            rows = {args.episode:rows[args.episode]}
        dest = args.dest.resolve()
        check(not dest.is_relative_to(archive) and not archive.is_relative_to(dest),'overlapping restore')
        dest.mkdir(parents=True,exist_ok=True)
    counts = process(rows,args.workers,lambda k,r:decode(archive,bg,k,r,train,dest))
    if train is not None:
        proof = dict(manifest=args.pin,policy=POLICY,episodes=len(rows),frames=10*len(rows),
                     original_bytes=doc['original_bytes'],packed_bytes=doc['packed_bytes'],
                     exact_npz_bytes=True,receipt=RECEIPT,runtime=version(),sources=sources())
        print('verified',save(archive/'verified.json',proof),flush=True)
    else:
        print('restored',sum(counts.values()),'checked',10*len(rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('pack','verify','restore'):
        p = commands.add_parser(action)
        p.add_argument('--archive',type=Path,required=True)
        p.add_argument('--workers',type=int,default=2)
        if action!='restore':
            p.add_argument('--study',type=Path,required=True)
        if action!='pack':
            p.add_argument('--pin',required=True)
        if action=='pack':
            p.add_argument('--dictionary',type=Path,required=True)
        if action=='restore':
            p.add_argument('--dest',type=Path,required=True,help='Train directory or empty destination')
            p.add_argument('--episode',help='Optional single family_NNN/probe_B_S')
    args = parser.parse_args()
    (pack if args.action=='pack' else unpack)(args)
