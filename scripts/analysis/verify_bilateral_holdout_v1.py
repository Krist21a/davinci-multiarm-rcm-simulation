"""Supply the original, unscored nominal entry meshes to the frozen motion verifier."""
import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_bilateral_holdout_v1 as run
from run_bilateral_holdout_v1 import audit, base, check

# These two files are identical across motion v1, motion v2 and both demo repetitions.
ENTRY = {
    'psm1_entry.npz': '2f5885f64c2ca5d3938d2cf49b9a7e598d2a5952aeab542d6626c53369e0029e',
    'psm3_entry.npz': 'ce304d864a22ab4883142d6dc896b7f41bf4ea1dc620f66a2876babd24b5db75',
}


def reference(target):
    target.mkdir()
    for name, pin in ENTRY.items():
        src = run.RESULT.parent/'reference'/name
        check(base.sha256(src) == pin, 'wrong entry reference')
        shutil.copyfile(src, target/name)


def verify(root):
    batch = run.manifest()
    # Check the four real slots, registration, source hashes and outcomes before
    # adding the entry calibration to a disposable comparison directory.
    _, pin = audit.v1.initial.sources(root, batch)
    with TemporaryDirectory(prefix='bilateral_audit_') as folder:
        tmp = Path(folder)
        reference(tmp/'nominal')
        rows = []
        for name in batch['cases']:
            src = root/name
            shutil.copytree(src, tmp/name, ignore=shutil.ignore_patterns('*.png', '*.log'))
            check(all(base.sha256(f) == base.sha256(src/f.name) for f in (tmp/name).iterdir()),
                  'different scoring input')
            rows.append(audit.score(tmp/name, batch, pin))
    return dict(id=batch['holdout']['id'], batch_sha256=pin, evidence_verified=True,
                reference_sha256=ENTRY, verifier_sha256=base.sha256(Path(__file__)),
                **run.summarize(rows, batch), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    proof = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, proof)
    print({k: proof[k] for k in ('scheduled', 'qualified', 'by_pair', 'target_met')})
    raise SystemExit(0 if proof['target_met'] else 1)
