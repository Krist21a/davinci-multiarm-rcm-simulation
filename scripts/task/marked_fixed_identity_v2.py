"""Final fixed-arm engineering confirmation. Import from the inert launcher only."""
from collections import Counter
from pathlib import Path
import shutil
import sys
import traceback
from types import SimpleNamespace

import marked_fixed_identity_v1 as prior
from marked_policy_v1 import Cue, FixedPolicy
from marked_policy_adapter_v1 import PolicyAdapter


NAME = "marked_fixed_identity_v2"
ROOT = prior.ROOT
PLAN = ROOT / "config/task" / (NAME + ".json")
OUT = ROOT / "validation/task" / NAME
frozen = prior.frozen
SOURCES = (*prior.SOURCES, PLAN, Path(__file__), Path(__file__).with_name("launch_marked_fixed_identity_v2.py"),
           ROOT / "scripts/bench.py")


def bindings():
    return {p.relative_to(ROOT).as_posix(): frozen.sha(p) for p in SOURCES}


def preflight(plan):
    reg = prior.load_pinned(prior.OUT / "registration.json", plan["v1_registration_sha256"])
    dec = prior.load_pinned(prior.OUT / "decision.json", plan["v1_decision_sha256"])
    inherited = prior.load_pinned(prior.PLAN, plan["inherits_sha256"])
    prior.require(reg["protocol"] == inherited and reg["source_sha256"] == prior.bindings()
                  and dec["status"] == "INCOMPLETE" and dec["debited"] == [0], "v1 seal changed")
    prior.require(plan["id"] == NAME and plan["inherits"] == prior.PLAN.relative_to(ROOT).as_posix()
                  and all(plan[k] == inherited[k] for k in ("schedule", "arm", "attempt_cap", "versions_in_this_batch"))
                  and plan["schedule"] == list(range(13)) and plan["attempt_cap"] == 13, "schedule changed")
    return inherited, prior.reference(inherited)


def run_slot(out, slot, i, port, adapter):
    created = out / slot
    debit = out / (slot + "_debit.json")
    prior.require(frozen.load(debit)["block"] == i, "missing slot debit")
    dispatch = frozen.variant(frozen.slot, location=lambda *_: created, policy=adapter.port)
    receipt = created / "receipt.json"
    snapshot = out / (slot + "_counters.json")
    try:
        ok = dispatch(i, "fixed", port)
    finally:
        frozen.write(snapshot, dict(slot=slot, block=i, debit_sha256=frozen.sha(debit),
                                    fresh_receipt_sha256=frozen.sha(receipt) if receipt.is_file() else None,
                                    port_bindings=adapter.port_bindings,
                                    calls={cue.value: adapter.calls[cue.value] for cue in Cue}))
    prior.require(ok, "acquisition or scorer fault: " + slot)
    stored = frozen.load(snapshot)
    prior.require(stored["fresh_receipt_sha256"] == frozen.sha(receipt)
                  and stored["debit_sha256"] == frozen.sha(debit), "counter receipt not bound")
    return SimpleNamespace(port_bindings=stored["port_bindings"], calls=Counter(stored["calls"]))


def execute():
    prior.require(__name__ != "__main__" and __debug__ and sys.flags.dont_write_bytecode, "use the launcher with -B")
    plan = frozen.load(PLAN)
    schedule = plan["schedule"]
    OUT.mkdir(exist_ok=False)
    pins = bindings()
    frozen.write(OUT / "registration.json", dict(protocol=plan, source_sha256=pins))
    debited, results = [], []
    status, error = "INCOMPLETE", None
    try:
        inherited, (delivery, blocks) = preflight(plan)
        prior.require(len(blocks) == len(schedule) and shutil.disk_usage(OUT).free > 15 * 1024**3,
                      "schedule or disk precondition")
        for i in schedule:
            prior.require(bindings() == pins, "registered sources changed")
            prior.require(shutil.disk_usage(OUT).free > 8 * 1024**3 and not any(map(frozen.lane.listening, frozen.PORTS)),
                          "disk or lane unavailable")
            block = blocks[i]
            slot = f"b{i:02d}_fixed"
            port = 24780 + block["arms"].index("fixed")
            ref = delivery["receipts"][slot]
            prior.require(i == len(debited) < inherited["attempt_cap"], "dispatch budget or order")
            frozen.write(OUT / (slot + "_debit.json"), dict(block=i, arm="fixed", seed=block["seed"], case=block["case"],
                                                           port=port, reference_receipt_sha256=ref))
            debited.append(i)
            counters = run_slot(OUT, slot, i, port, PolicyAdapter(FixedPolicy()))
            result = prior.compare_slot(slot, OUT / slot, block, ref, counters)
            result["counter_receipt_sha256"] = frozen.sha(OUT / (slot + "_counters.json"))
            frozen.write(OUT / slot / "identity.json", result)
            results.append(result)
            print(slot, result["identical"], result["reason"], flush=True)
            if not result["identical"]:
                status = "DIFFERENT"
                break
        else:
            status = "IDENTICAL"
    except Exception:
        error = traceback.format_exc()
    free = {str(p): not frozen.lane.listening(p) for p in frozen.PORTS}
    if not all(free.values()):
        status = "INCOMPLETE"
    frozen.write(OUT / "decision.json", dict(status=status, registration_sha256=frozen.sha(OUT / "registration.json"),
                 scheduled=len(schedule), debited=debited, unstarted=[i for i in schedule if i not in debited],
                 matched=sum(r["identical"] for r in results), task_completions=sum(r["task_completed"] for r in results),
                 slots=results, error=error, ports_free=free, signed_acceptance=False))
    print(status, error or "", flush=True)
    return 0 if status == "IDENTICAL" else 1
