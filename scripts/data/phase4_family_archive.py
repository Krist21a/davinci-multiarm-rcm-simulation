"""Write-once, split camera and mechanical evidence for a newly staged family."""
from contextlib import contextmanager
from hashlib import file_digest,sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

from phase4_delta import Sequence,SHOTS,require


def hashfile(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def safe(root,relative):
    parts = relative.split('/')
    require(all(p not in ('','.','..') and set(p)<=set(
        'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.') for p in parts))
    path = root.joinpath(*parts)
    require(path.resolve()==path and path.is_relative_to(root))
    return path


def compress(source,out,camera,images):
    files = {}
    with ZipFile(out,'x',compression=ZIP_STORED if images else ZIP_DEFLATED,
                 compresslevel=None if images else 4) as z:
        for path in sorted(source.rglob('*')):
            require(not path.is_symlink() and not path.is_junction())
            if path.is_dir():
                continue
            name = path.relative_to(source).as_posix()
            if (name in camera)==images:
                require(safe(source,name)==path and path.is_file())
                files[name] = hashfile(path)
                z.write(path,name)
    require(bool(files) and (not images or set(files)==camera))
    with ZipFile(out) as z:
        require(z.namelist()==list(files))
        for key,pin in files.items():
            require(sha256(z.read(key)).hexdigest()==pin and hashfile(source/key)==pin)
    return files


def archive(folder,background,jobs):
    """Only consume this process's new, disposable staging area after verification."""
    folder = folder.resolve(strict=True)
    source = safe(folder,'staging')
    require(source.is_dir() and not source.is_junction())
    camera = {slot+'/'+key for slot in jobs for key in SHOTS}
    frames = compress(source,folder/'camera.zip',camera,True)
    with ZipFile(folder/'camera.zip') as z:
        for slot,job in jobs.items():
            decoder = Sequence(background,job['seed'])
            for key in SHOTS:
                name = slot+'/'+key
                decoder.decode(z.read(name),key,frames[name])
    other = compress(source,folder/'mechanical.zip',camera,False)
    require(not set(frames).intersection(other))
    return dict(frames=frames,other=other,camera=hashfile(folder/'camera.zip'),
                mechanical=hashfile(folder/'mechanical.zip'))


def release_staging(folder,record):
    folder = folder.resolve(strict=True)
    source = safe(folder,'staging')
    require(source.is_dir() and not source.is_junction()
            and hashfile(folder/'camera.zip')==record['camera']
            and hashfile(folder/'mechanical.zip')==record['mechanical'])
    for name,pin in {**record['other'],**record['frames']}.items():
        path = safe(source,name)
        require(not path.is_symlink() and path.is_file() and hashfile(path)==pin)
        path.unlink()
    for d in sorted(source.rglob('*'),reverse=True):
        require(d.is_dir() and not d.is_junction() and not d.is_symlink() and d.resolve()==d)
        d.rmdir()
    source.rmdir()


@contextmanager
def restore(folder,record):
    """Expand just one family on the data volume, after the prediction lock."""
    folder = folder.resolve(strict=True)
    with TemporaryDirectory(prefix='inspect-',dir=folder) as work:
        dest = Path(work)
        for k,field in [('camera','frames'),('mechanical','other')]:
            path = folder/(k+'.zip')
            require(hashfile(path)==record[k])
            with ZipFile(path) as reader:
                require(reader.namelist()==list(record[field]))
                for name,pin in record[field].items():
                    path = safe(dest,name)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open('xb') as stream:
                        stream.write(reader.read(name))
                    require(hashfile(path)==pin)
        yield dest
