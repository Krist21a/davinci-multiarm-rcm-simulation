"""Read-only reporting and optical/structural rescoring of the sealed M7 study."""
from contextlib import redirect_stdout
import hashlib
import importlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
STUDY = "m7_marked_hinge_v1"
OUT = ROOT / "validation/task" / STUDY
PLAN = ROOT / "config/task" / (STUDY + ".json")
DELIVERY_SHA = "34d4d606cfc42a528090676ee5da7b28c5d8056414256deb2e8aca123ea78dde"
ARMS = ("fixed", "view", "pull", "both")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, pin):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == pin, f"SHA-256 mismatch: {path}")
    return path


def read(path, pin):
    return json.loads(verified(path, pin).read_bytes())


def registration():
    delivery = read(OUT / "delivery_manifest.json", DELIVERY_SHA)
    plan_sha = delivery["files"][PLAN.relative_to(ROOT).as_posix()]
    return delivery, read(PLAN, plan_sha), plan_sha


def list_blocks():
    _, plan, _ = registration()
    return [dict(block=i, **b) for i, b in enumerate(plan["blocks"])]


def receipt(delivery, plan_sha, i, arm):
    slot = f"b{i:02d}_{arm}"
    rc = read(OUT / slot / "receipt.json", delivery["receipts"][slot])
    require((rc["protocol"], rc["block"], rc["arm"], rc["error"]) == (plan_sha, i, arm, None),
            f"misbound or incomplete receipt: {slot}")
    return rc


def report():
    delivery, plan, plan_sha = registration()
    decision = OUT / "decision.json"
    archived = read(decision, delivery["files"][decision.relative_to(ROOT).as_posix()])
    table = {}
    contrast = dict(win=0, tie=0, loss=0)
    slots = set()
    for i, block in enumerate(plan["blocks"]):
        case = block["case"]
        row = table.setdefault(case, {arm: dict(verified_done=0, scored=0) for arm in ARMS})
        outcomes = {}
        for arm in block["arms"]:
            rc = receipt(delivery, plan_sha, i, arm)
            ok = rc["result"]["common_success"]
            require(type(ok) is bool, "non-binary completion")
            row[arm]["verified_done"] += int(ok)
            row[arm]["scored"] += 1
            outcomes[arm] = ok
            slots.add(f"b{i:02d}_{arm}")
        if case != "nominal":
            delta = int(outcomes["both"]) - int(outcomes["fixed"])
            contrast[{-1: "loss", 0: "tie", 1: "win"}[delta]] += 1
    require(slots == set(delivery["receipts"]), "incomplete or unexpected slots")
    for case, arms in table.items():
        for arm, counts in arms.items():
            expected = archived["by_case"][case][arm]
            require(all(expected[k] == v for k, v in counts.items()), f"table mismatch: {case}/{arm}")
    for key, count in contrast.items():
        expected = sum(row["both_vs_fixed"][key] for case, row in archived["contrasts"].items()
                       if case != "nominal")
        require(expected == count, f"paired contrast mismatch: {key}")
    return dict(study=STUDY, mode="archived_receipts_only", protocol_sha256=plan_sha,
                delivery_sha256=DELIVERY_SHA, scored_slots=len(slots), by_case=table,
                disturbed_both_vs_fixed=contrast)


def score_block(i):
    if not __debug__:
        raise ValueError("frozen scorer requires Python without -O")
    delivery, plan, plan_sha = registration()
    require(0 <= i < len(plan["blocks"]), "block outside registered schedule")
    for rel, pin in plan["implementations"].items():
        verified(ROOT / rel, pin)
    # Only the block's M7 arrays are needed, not every predecessor's raw captures.
    parent = read(OUT.parent / "m6_hinge_support_v3/registration.json", plan["parents"]["registration.json"])
    for rel, pin in parent["sources"].items():
        if Path(rel).suffix in (".py", ".json"):
            verified(ROOT / rel, pin)
    sys.path.insert(0, str(ROOT / "scripts/task"))
    try:
        frozen = importlib.import_module("m7_marked_hinge_v1")
    finally:
        sys.path.remove(str(ROOT / "scripts/task"))
    block = plan["blocks"][i]
    receipts, outcomes = [], {}
    for arm in block["arms"]:
        rc = receipt(delivery, plan_sha, i, arm)
        expected = rc["result"]
        folder = OUT / f"b{i:02d}_{arm}" / block["case"]
        run = read(folder / "run.json", expected["run_sha256"])
        for group in ("captures", "scoring_sidecars", "review_sidecars"):
            for asset in run[group].values():
                verified(folder / asset["file"], asset["sha256"])
        # score_slot captures the historical scorer's write in memory. Never call slot() or run().
        with redirect_stdout(sys.stderr):
            result = frozen.score_slot(folder, rc["cleanup"], run, block)
        require(json.loads(json.dumps(result, allow_nan=False)) == expected, f"replay differs: {folder}")
        receipts.append(dict(rc, result=result))
        outcomes[arm] = result["common_success"]
    frozen.postblock(i, block, receipts)
    return dict(study=STUDY, mode="frozen_optical_and_structural_replay", block=i, case=block["case"],
                seed=block["seed"], protocol_sha256=plan_sha, delivery_sha256=DELIVERY_SHA,
                matched_all_four_receipts=True, verified_done=outcomes)
