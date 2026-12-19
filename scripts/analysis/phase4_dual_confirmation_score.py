"""Run the locked V2 comparison with a non-recursive reference to the original pairing function."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_dual_confirmation_v2 as exp
import phase4_dual_confirmation_audit as audit
from phase4_dual_confirmation_audit import baseline,check,read,sha,emit,ROOT,SLOTS

PIN = 'dd72edd9641108d6f81ad374f882f03e63c11d3d9e924376abe93b06d0743a73'
ORIGINAL = baseline.prefix
EXTENDED = audit.prefix


def prefix(module,name,d):
    # baseline.score dispatches every row via baseline.prefix. Inside that callback,
    # the extended audit must still call the saved, unmodified historical comparator.
    with patch.object(baseline,'prefix',ORIGINAL):
        return EXTENDED(module,name,d)


def binding():
    p = exp.OUT/'dual'
    check(sha(p/'lock.json')==PIN and sha(Path(audit.__file__))==
          read(p/'start.json')['inputs'][Path(audit.__file__).relative_to(ROOT).as_posix()],
          'different locked dual study')
    return dict(dual=PIN,adapter=sha(Path(__file__)),source=sha(Path(audit.__file__)),
                original=sha(Path(baseline.__file__)),physical=sha(exp.OUT/'lock.json'),
                slots=list(SLOTS),change='Preserve the original callable during the extended prefix check.')


def main(args):
    p = exp.OUT/'dual/scoring.json'
    proof = binding()
    check(bool(args.score)!=bool(args.compare) and not args.predict and not args.observe,
          'this binding is for grading only')
    if args.score:
        check(args.score==PIN and not (exp.OUT/'recovery/scores.json').exists(),'different or graded input')
        if not p.exists():
            emit(p,proof)
    check(read(p)==proof,'different scoring code')
    with patch.object(audit,'prefix',prefix):
        exp.run(args)
    check(proof==binding(),'changed scoring code')


if __name__=='__main__':
    parser = exp.pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--score')
    mode.add_argument('--compare')
    parser.set_defaults(predict=None,observe=None)
    main(parser.parse_args())
