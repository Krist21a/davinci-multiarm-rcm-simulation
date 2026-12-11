"""One write-once, sequential live engineering batch; never dispatch the historical M7 matrix."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

import m7_marked_hinge_v1 as frozen
from marked_policy_adapter_v1 import PolicyAdapter
from marked_policy_v1 import FixedPolicy


ROOT = frozen.ROOT
NAME = "marked_fixed_identity_v1"
PLAN = ROOT / "config/task" / (NAME + ".json")
OUT = ROOT / "validation/task" / NAME
SOURCES = (Path(__file__), Path(__file__).with_name("marked_policy_v1.py"),
           Path(__file__).with_name("marked_policy_adapter_v1.py"), PLAN)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def load_pinned(path, pin):
    return frozen.load(frozen.m6.verify(path, pin))


def bindings():
    return {path.relative_to(ROOT).as_posix(): frozen.sha(path) for path in SOURCES}


def reference(plan):
    delivery = load_pinned(frozen.OUT / "delivery_manifest.json", plan["parent_delivery_sha256"])
    protocol = load_pinned(frozen.PLAN, plan["parent_protocol_sha256"])
    require(delivery["status"] == "MARKED_PAIRED_COMPARISON_COMPLETE", "unsealed parent")
    require(protocol == frozen.spec(), "parent implementations or simulation binary changed")
    frozen.chain()
    return delivery, protocol["blocks"]


def verify_data(folder, run):
    counts = {}
    for group in ("captures", "scoring_sidecars", "review_sidecars"):
        counts[group] = len(run[group])
        for asset in run[group].values():
            frozen.m6.verify(folder / asset["file"], asset["sha256"])
    for name in ("uncut", "final"):
        frozen.m6.verify(folder / (name + ".json"), run[name + "_sha256"])
    return counts


def trajectory(run):
    data = dict(run)
    del data["run_id"]
    return data


def normalized_receipt(receipt, run_sha):
    data = deepcopy(receipt)
    result = data["result"]
    for obj in (result, result["controller"]):
        require(obj.pop("run_sha256") == run_sha, "receipt references wrong run")
    require(data["cleanup"] == result["simulation_cleanup"], "cleanup records disagree")
    for obj in (data["cleanup"], result["simulation_cleanup"]):
        require(type(obj.pop("pid")) is int, "missing dedicated process identity")
    return data


def compare_slot(slot, created, block, pin, adapter):
    case = block["case"]
    reference_root = frozen.OUT / slot
    old_rc = load_pinned(reference_root / "receipt.json", pin)
    new_rc = frozen.load(created / "receipt.json")
    require(new_rc["error"] is None and new_rc["result"] is not None, "acquisition or scoring fault")
    old_full = old_rc["result"]["run_sha256"]
    new_full = new_rc["result"]["run_sha256"]
    before = load_pinned(reference_root / case / "run.json", old_full)
    after = load_pinned(created / case / "run.json", new_full)
    require(before["run_id"] != after["run_id"], "execution UUID reused")
    frozen.m6.verify(created / "registration.json", before["registration_sha256"])
    counts = verify_data(created / case, after)
    actual = new_rc["result"]
    require(new_rc["cleanup"]["exited"] and new_rc["cleanup"]["ports_free"]
            and after["port_free"] and actual["closed"] and not actual["false_targets"]
            and actual["controller"]["mechanically_safe"] and actual["controller"]["gates"]["truth_isolation"],
            "safety, target or cleanup failure")
    require(adapter.port_bindings == 1, "new policy port was not bound exactly once")
    for reason, cue in (("fixed camera: required parallax", "required_view"),
                        ("fixed traction: optical recovery required", "support_deficit")):
        if before["reason"] == after["reason"] == reason:
            require(adapter.calls[cue] > 0, "refusal occurred without registered policy callback")
    old, new = trajectory(before), trajectory(after)
    diffs = [k for k in sorted(old.keys() | new.keys())
             if k not in old or k not in new or digest(old[k]) != digest(new[k])]
    old_rc_hash = digest(normalized_receipt(old_rc, old_full))
    new_rc_hash = digest(normalized_receipt(new_rc, new_full))
    old_hash, new_hash = digest(old), digest(new)
    return dict(slot=slot, case=case, seed=block["seed"], reference_receipt_sha256=pin,
                fresh_receipt_sha256=frozen.sha(created / "receipt.json"), reference_run_sha256=old_full,
                fresh_run_sha256=new_full, reference_trajectory_sha256=old_hash, fresh_trajectory_sha256=new_hash,
                reference_normalized_receipt_sha256=old_rc_hash, fresh_normalized_receipt_sha256=new_rc_hash,
                identical=not diffs and old_hash == new_hash and old_rc_hash == new_rc_hash
                and not after["camera"] and not after["traction"], differing_run_fields=diffs,
                task_completed=actual["common_success"], reason=after["reason"], prefix_mm=actual["controller"]["prefix_mm"],
                adapter_bindings=adapter.port_bindings, cue_counts=dict(adapter.calls), verified_files=counts)


def execute():
    require(__debug__ and sys.flags.dont_write_bytecode, "use python -B (no -O)")
    plan = frozen.load(PLAN)
    schedule = plan["schedule"]
    require(plan["id"] == NAME and plan["arm"] == "fixed" and plan["versions_in_this_batch"] == 1
            and schedule == list(range(13)) and plan["attempt_cap"] == len(schedule), "unregistered schedule")
    OUT.mkdir(exist_ok=False)  # Exclusive batch reservation: a crash is not permission to rerun.
    source_pins = bindings()
    frozen.write(OUT / "registration.json", dict(protocol=plan, source_sha256=source_pins))
    attempts, results = [], []
    conclusion, error = "INCOMPLETE", None
    try:
        delivery, blocks = reference(plan)
        require(len(blocks) == len(schedule) and shutil.disk_usage(OUT).free > 15 * 1024**3,
                "schedule or disk precondition")
        for i in schedule:
            require(bindings() == source_pins, "registered interface or protocol drift")
            require(shutil.disk_usage(OUT).free > 8 * 1024**3 and not any(map(frozen.lane.listening, frozen.PORTS)),
                    "disk or lane unavailable")
            block = blocks[i]
            slot = f"b{i:02d}_fixed"
            created = OUT / slot
            port = 24780 + block["arms"].index("fixed")
            require(i == len(attempts) < plan["attempt_cap"], "dispatch budget exhausted or out of order")
            debit = dict(block=i, arm="fixed", seed=block["seed"], case=block["case"], port=port,
                         reference_receipt_sha256=delivery["receipts"][slot])
            frozen.write(OUT / (slot + "_debit.json"), debit)
            attempts.append(i)
            adapter = PolicyAdapter(FixedPolicy())
            # slot() still validates the historical registration and uses its independent scorer.
            # Only the destination of the fresh slot and the policy factory are replaced.
            run_slot = frozen.variant(frozen.slot, location=lambda *_: created, policy=adapter.port)
            require(run_slot(i, "fixed", port), "see fresh receipt for acquisition/scorer error: " + slot)
            result = compare_slot(slot, created, block, debit["reference_receipt_sha256"], adapter)
            frozen.write(created / "identity.json", result)
            results.append(result)
            print(slot, "trajectory identity:", result["identical"], flush=True)
            if not result["identical"]:
                conclusion = "DIFFERENT"
                break
        else:
            conclusion = "IDENTICAL"
    except Exception:
        error = traceback.format_exc()
    free = {str(p): not frozen.lane.listening(p) for p in frozen.PORTS}
    if not all(free.values()):
        conclusion = "INCOMPLETE"
    summary = dict(status=conclusion, registration_sha256=frozen.sha(OUT / "registration.json"),
                   scheduled=len(schedule), debited=attempts, unstarted=[i for i in schedule if i not in attempts],
                   matched=sum(r["identical"] for r in results), task_completions=sum(r["task_completed"] for r in results),
                   cue_counts=dict(sum((Counter(r["cue_counts"]) for r in results), Counter())),
                   slots=results, error=error, ports_free=free, signed_acceptance=False)
    frozen.write(OUT / "decision.json", summary)
    print(conclusion, summary["matched"], "/", len(schedule), error or "", flush=True)
    return 0 if conclusion == "IDENTICAL" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-registered-batch", required=True, action="store_true")
    parser.parse_args()
    raise SystemExit(execute())
