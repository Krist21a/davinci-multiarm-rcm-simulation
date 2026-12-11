"""Read sealed M7 occlusion receipts and archived work exposures. No live runner."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import marked_bench_replay as archive

sys.path.insert(0, str(archive.ROOT / "scripts/vision"))
from m6_hinge_feedback import features


def extract():
    delivery, plan, plan_pin = archive.registration()
    audit_pin = "471bc7a59099b696ac77c482a7acec146892a46a09a1bec3ad861561c2cf8ed5"
    audit = archive.read(archive.OUT / "audit.json", audit_pin)
    archive.require(audit["delivery_sha256"] == archive.DELIVERY_SHA and audit["protocol"] == plan_pin, "audit drift")
    rows, reasons = [], Counter()
    for i, block in enumerate(plan["blocks"]):
        case = block["case"]
        if case not in ("occlusion_persistent", "occlusion_moving"):
            continue
        for arm in archive.ARMS:
            slot = f"b{i:02d}_{arm}"
            root = archive.OUT / slot / case
            rc = archive.receipt(delivery, plan_pin, i, arm)
            score = rc["result"]
            run = archive.read(root / "run.json", score["run_sha256"])
            registration = archive.read(root.parent / "registration.json", run["registration_sha256"])
            station_rows = registration["plan"]["traction"]["station_rows"]
            judge, event = score["controller"], run["event"]
            archive.require(event == score["challenge"] and event["case"] == case and event["factor"] == block["factor"]
                            and event["closed"] and event["closures"] == 2, f"challenge: {slot}")
            archive.require(judge["reason"] == run["reason"] and score["closed"] == run["closed"], "terminal state")
            steps = [dict(tick=a["tick"], mode=a["mode"], accepted=a["accepted"], closed=a["closed"])
                     for a in run["camera"]]
            actions = [a for a in audit["actions"][case][arm] if a["block"] == i]
            observed = dict(block=i, prefix=judge["prefix_mm"], view=len(steps), pull=len(run["traction"]),
                            fresh_target=bool(judge["target"]), success=score["common_success"], reason=run["reason"])
            archive.require(actions == [observed], f"audit disagrees: {slot}")
            frames = []
            # In these archived slots 011_work is the closed ray-setting capture inside inject(),
            # 012_work the first blocked exposure. Later work frames include failed reacquisitions.
            for key, meta in sorted(run["captures"].items()):
                if not key.endswith("_work") or meta["tick"] < 11:
                    continue
                archive.require(meta["closed"] and meta["closures"] == 2 and key == f"{meta['tick']:03d}_work",
                                "unexpected capture sequence")
                path = archive.verified(root / meta["file"], meta["sha256"])
                with np.load(path, allow_pickle=False) as z:
                    frame = SimpleNamespace(rgb=z["rgb"], depth=z["depth"], far=float(z["far"]), focal=float(z["focal"]))
                marker = meta["v3_marker"]
                repro = features(frame, marker, station_rows)
                obs = meta["feedback"]
                for field in ("marker_count", "marker_ok", "bank_bounds", "objects"):
                    actual = json.loads(json.dumps(repro[field], default=lambda x: np.asarray(x).tolist()))
                    archive.require(actual == obs[field], f"optical feature mismatch: {slot}/{key}/{field}")
                frames.append(dict(key=key, sha256=meta["sha256"], valid_marker=marker["valid"],
                                   visible_marker_points=obs["marker_count"], near_components=len(obs["objects"])))
            archive.require([x["key"] for x in frames[:2]] == ["011_work", "012_work"]
                            and frames[0]["valid_marker"] and not frames[1]["valid_marker"], "blocked boundary")
            positions = event["positions"]
            reasons[run["reason"]] += 1
            rows.append(dict(slot=slot, case=case, seed=block["seed"], factor=block["factor"], arm=arm,
                             receipt_sha256=delivery["receipts"][slot], run_sha256=score["run_sha256"],
                             **observed, closed=score["closed"], closures=run["closures"],
                             mechanics=judge["mechanically_safe"], truth_isolation=judge["gates"]["truth_isolation"],
                             false_targets=score["false_targets"], camera=steps, work_frames=frames,
                             logged_positions=len(positions), changed_position=any(p != positions[0] for p in positions)))
    archive.require(len(rows) == 24, "expected six complete four-arm blocks")
    return dict(schema="phase31_marked_occlusion_evidence_v1", new_simulations=0, protocol_sha256=plan_pin,
                delivery_sha256=archive.DELIVERY_SHA, audit_sha256=audit_pin,
                feature_scope="Existing RGB-D and frozen marker fits; reproduced foreground/bank features, not a new "
                              "marker fit or counterfactual view. Repeated image hashes are not independent trials.",
                slot_count=len(rows), paired_blocks=len({s["block"] for s in rows}), terminal_reasons=dict(reasons),
                slots=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = extract()
    with args.out.open("x", encoding="ascii", newline="\n") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
