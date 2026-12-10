"""Derive the public, NPZ-only marked replay inventory from its sealed parent."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "config/data/raw_data_manifest_v1.json"
PARENT_SHA = "216b20d12339a745b8b7d245fbc197b5c0e92d34a8c1c6580e53610563ba084e"
BUNDLES = ("m7-marked-replay", "marked-m5v4-m6")


def public_manifest():
    content = PARENT.read_bytes()
    if hashlib.sha256(content).hexdigest() != PARENT_SHA:
        raise ValueError("raw manifest identity changed")
    files = {}
    for rel, meta in json.loads(content)["files"].items():
        if meta["bundle"] not in BUNDLES or not rel.endswith(".npz"):
            continue
        files[rel] = {**meta, "bundle": meta["bundle"] + "-public"}
    return dict(schema="zenodo_marked_replay_npz_v1", parent_sha256=PARENT_SHA,
                scope="Marked simulation NPZ files only. Simulator logs excluded.", files=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    text = json.dumps(public_manifest(), sort_keys=True, indent=1) + "\n"
    with args.out.open("x", encoding="ascii", newline="\n") as handle:
        handle.write(text)
