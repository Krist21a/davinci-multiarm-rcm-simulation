"""Account for a safety veto at the entrance before a review image exists."""
import argparse
from pathlib import Path
from unittest.mock import patch

import verify_phase3_approach as review
from verify_phase3_approach import base, check, command

normal = review.trajectory


def trajectory(folder, data, work, fk, ref, batch, guards):
    last = list(data['captures'])[-1]
    meta = data['captures'][last]
    if data['state'] == 'FAILED' and last == '013_work' and len(data['moves']) == meta['moves']+2:
        check(not meta['closed'] and data['closed'] and data['closures'] == 3 and not data['ready']
              and data['trace'][-1]['state'] == 'REVIEW' and '014_review' not in data['receipts']
              and meta['moves'] == 11, 'not an interrupted third review')
        moves = data['moves']
        command(moves[11], moves[9]['q'], True)
        command(moves[12], moves[0]['q'], True)
        return normal(folder, dict(data, moves=moves[:11]), work, fk, ref, batch, guards)
    return normal(folder, data, work, fk, ref, batch, guards)


def verify(root, path):
    with patch.object(review, 'trajectory', trajectory):
        result = review.verify(root, path)
    result['halt_verifier_sha256'] = base.sha256(Path(__file__))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root, args.protocol))
