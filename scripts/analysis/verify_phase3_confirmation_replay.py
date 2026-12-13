"""Replay the archived first-confirmation verifier with both of its directory access forms."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import verify_phase3_first_confirmation as audit
from verify_phase3_first_confirmation import base, check, optics


@dataclass(frozen=True)
class BatchRoot:
    path: Path

    def __truediv__(self, name):
        return self.path/name

    def __getitem__(self, arm):
        # The original pair reader indexes the root only for the two return frames.
        if arm not in ('clear', 'tip'):
            raise KeyError(arm)
        return self.path/arm


def registration():
    return dict(id='phase3_confirmation_replay_v1',
                registration_sha256='f8a41036973dd102af87c2d71fc86c9e8c66a1bc085281e8bfa42d109a6cbdc4',
                verifier_sha256='5c2965dd81721f0b6036f00c8d4c25771db7d2c3c55853d4495e8704185435cf',
                source_sha256=base.sha256(Path(__file__)),
                protocol=['The original verification stopped at root[arm] before scoring pairs. Support both '
                          'directory access forms for the same two registered arm paths. Keep the verifier, '
                          'raw files, hashes, receipts, optical decisions, coverage and all other gates unchanged.'])


def verify(path, out, workers):
    root = BatchRoot(path)
    plan = registration()
    optics.verify(root/'registration.json', plan['registration_sha256'])
    optics.verify(Path(audit.__file__), plan['verifier_sha256'])
    check(all(root[arm] == root/arm for arm in ('clear', 'tip')), 'different replay paths')
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', plan)
    doc = audit.verify(root, workers)
    doc['replay'] = plan
    base.write(out/'summary.json', doc)
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    doc = verify(args.root, args.out, args.workers)
    print(audit.totals(doc['cases']))
    raise SystemExit(0 if doc['passed'] else 1)
