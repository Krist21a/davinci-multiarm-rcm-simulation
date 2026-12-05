"""Write-once paths and read capabilities for the offline temporal-reference study."""
import os
from pathlib import Path
import sys


def restrict(root, external, reads, creates, mkdirs):
    assert __debug__ and sys.flags.dont_write_bytecode
    watch=(root/'validation',root/'config',external)
    def canonical(p):
        return Path(os.path.realpath(os.path.abspath(os.fsdecode(p))))
    reads, creates, mkdirs=({canonical(p) for p in paths} for paths in (reads,creates,mkdirs))
    def guard(event,args):
        if event not in ('open','os.mkdir','os.remove','os.rename','os.rmdir','os.truncate','os.link','os.symlink','os.listdir','os.scandir','os.chmod'):return
        for raw in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(raw,(os.PathLike,str,bytes)):continue
            p=canonical(raw)
            if any(x in str(p).lower() for x in ('h1_holdout','holdout_h1','h2_confirm','confirm_h2')):raise PermissionError('locked split')
            if not (p.is_relative_to(root) or p.is_relative_to(external)):continue
            protected=any(p.is_relative_to(d) for d in watch)
            if event in ('os.listdir','os.scandir'):
                if protected:raise PermissionError('dataset enumeration denied')
                continue
            if event=='open':
                flags=args[2]
                if not flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                    if protected and p not in reads:raise PermissionError('unreleased input: '+p.name)
                    continue
                if flags & os.O_EXCL and flags & os.O_CREAT and p in creates:continue
            if event=='os.mkdir' and p in mkdirs:continue
            raise PermissionError('unauthorized mutation: '+p.name)
    sys.addaudithook(guard)
    return reads
