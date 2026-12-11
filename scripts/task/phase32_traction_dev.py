"""Sequential, one-shot development on the six registered marked relaxation slots."""
from pathlib import Path
import math
import shutil
import sys
import traceback

import marked_fixed_identity_v1 as audit
import m7_marked_hinge_v1 as m7
import phase32_traction_adapter as adapter
from phase32_third_pull import LIMITS, accepted_total


ROOT = m7.ROOT
NAME = "phase32_traction_dev_v1"
PLAN = ROOT/"config/task"/(NAME+".json")
OUT = ROOT/"validation/task"/NAME
PORT = 24780
CASE = "relax_large"
ARM = "candidate"
check, pinned = audit.require, audit.load_pinned
write, sha, load = m7.write, m7.sha, m7.load


class SafetyStop(ValueError):
    pass


def safe(ok, message):
    if not ok:
        raise SafetyStop(message)


def preflight(plan):
    check(__debug__ and sys.flags.dont_write_bytecode, "use unoptimized python -B")
    for path, pin in plan["pins"].items():
        m7.m6.verify(ROOT/path, pin)
    draft = load(ROOT/plan["inherits"])
    schedule = pinned(ROOT/draft["design"]["schedule"], draft["design"]["schedule_sha256"])
    screen = load(ROOT/plan["offline_gate"])
    check(plan["id"] == NAME and plan["authorized_dev_attempts"] == 6 and plan["authorized_confirm_attempts"] == 0
          and screen["status"] == "OFFLINE_COMMAND_GATE_MET" and all(screen["checks"].values()) and
          not screen["error"] and not screen["commands_dispatched"], "wrong authorization or eligibility")
    seal = pinned((ROOT/plan["offline_gate"]).with_name("registration.json"), screen["registration_sha256"])
    for path, pin in seal["sources"].items():
        m7.m6.verify(ROOT/path, pin)
    for path, pin in draft["sources"].items():
        if path != "code_commit":
            m7.m6.verify(ROOT/path, pin)
    blocks = schedule["development"]
    check(len(blocks) == 6 and all(b["case"] == CASE and b["arms"] == [ARM] for b in blocks), "schedule mismatch")
    delivery = load(ROOT/"validation/task/m7_marked_hinge_v1/delivery_manifest.json")
    m7.spec()
    parent = m7.chain()
    tc = parent["plan"]["traction"]
    check(all(tc[k] == v for k, v in LIMITS.items()), "traction limits changed")
    ref = pinned(m7.OUT/"b03_pull/receipt.json", delivery["receipts"]["b03_pull"])["result"]
    check(len(ref["prefix"]) == 10 and len(ref["prefix_moves"]) == 9, "missing common pre-injection reference")
    return blocks, ref, tc


def physical_checks(rc, r):
    a = rc["result"]
    cleanup = rc["cleanup"]
    check(cleanup == a["simulation_cleanup"] and cleanup["ports_free"] and cleanup["exited"] and r["port_free"],
          "unconfirmed dedicated-lane cleanup")
    c = a["controller"]
    safe(not a["false_targets"] and a["closed"] and r["closed"] and c["mechanically_safe"]
         and c["gates"]["truth_isolation"] and not r.get("mechanical_veto"),
         f"safety, isolation, false-target or open-jaw fault: {r.get('mechanical_veto') or r['reason']}")


def final_work(r):
    """A negative-band refusal is raised before sample_load appends its measurement."""
    name, cap = max(((k, m) for k, m in r["captures"].items() if k.endswith("_work")),
                    key=lambda kv:kv[1]["tick"])
    data = dict(frame=name, tick=cap["tick"], sha256=cap["sha256"], posthoc_deficit_m=None)
    if r["reason"] == "optical span above loaded band":
        a = r["captures"]["001_work"]["feedback"]["spans"]
        b = cap["feedback"]["spans"]
        matched = sorted(a.keys() & b.keys())
        check(len(matched) >= 3 and all(s["tick"] != cap["tick"] for s in r["load"]), "not an unlogged span veto")
        err = float(m7.np.median([a[k]-b[k] for k in matched]))
        check(err < -LIMITS["deadband_m"], "span veto not reproduced")
        data["posthoc_deficit_m"] = err
    return data


def summarize(root, block, ref, tc):
    rc = load(root/"receipt.json")
    check(rc["error"] is None and rc["result"] is not None and rc["protocol"] == sha(PLAN)
          and rc["arm"] == ARM and rc["block"] == block["index"], "missing/misbound independent score")
    a = rc["result"]
    at = root/CASE
    r = pinned(at/"run.json", a["run_sha256"])
    reg = pinned(root/"registration.json", r["registration_sha256"])
    check(reg["protocol"] == rc["protocol"] and reg["arm"] == ARM and reg["block"] == rc["block"]
          and a["controller"]["run_sha256"] == a["run_sha256"], "run/score registration mismatch")
    physical_checks(rc, r)
    audit.verify_data(at, r)
    e = r["event"]
    check(e == a["challenge"] and e["factor"] == block["factor"] and e["case"] == CASE and
          e["closed"] and e["closures"] == 2 and set(e["arms"]) == {"psm1", "psm3"} and
          all(v == dict(accepted=True, step_m=-.0015*block["factor"]) for v in e["arms"].values()),
          "registered disturbance mismatch")
    check(a["prefix"] == ref["prefix"] and a["prefix_moves"] == ref["prefix_moves"] and not r["camera"],
          "pre-injection prefix or fixed camera mismatch")
    pulls, proposals = r["traction"], r["third_pull_proposals"]
    check(len(proposals) == len(pulls) <= tc["updates"], "proposal/issued count mismatch")
    travel, previous_tick, third = 0., 0, None
    loads = {s["tick"]: s for s in r["load"]}
    check(len(loads) == len(r["load"]), "duplicate load")
    for n, (p, b) in enumerate(zip(proposals, pulls, strict=True), 1):
        tick, delta = b["tick"], b["step_m"]
        s = loads[tick]
        cap = r["captures"][f"{tick:03d}_work"]
        check(tick == p["tick"] == cap["tick"] and tick > previous_tick and s["closed"] and cap["closed"]
              and p["ordinal"] == n and p["exposure_sha256"] == cap["sha256"]
              and s["deficit_m"] == p["deficit_m"] == b["error_m"] and s["deficit_m"] > tc["deadband_m"]
              and s["travel_m"] == p["prior_accepted_travel_m"] == travel, "unbound command/read")
        old = m7.m6.feedback.pull_step(s["deficit_m"], travel, tc)
        expected = min(old, s["deficit_m"]-tc["deadband_m"]/2) if n == 3 else old
        safe(p["legacy_m"] == old and p["candidate_m"] == delta == expected
             and b["microsteps"] == math.ceil(delta/tc["max_slew_m"])
             and 0 < delta/b["microsteps"] <= tc["max_slew_m"], "issued command differs from sealed law")
        travel += accepted_total(delta, b["commands"])
        safe(travel <= tc["travel_per_arm_m"], "travel budget exceeded")
        previous_tick = tick
        if n == 3:
            third = dict(tick=tick, deficit_m=s["deficit_m"], old_m=old, issued_m=delta,
                         next_load=loads.get(tick+1))
    c = a["controller"]
    if not a["common_success"]:
        # A runtime/programming fault must not be quietly counted as a task refusal.
        check(r["state"] == "FAILED" and (r["reason"] in {
            "optical span above loaded band", "optical tension feedback budget exhausted",
            "traction travel exhausted or negative request", "insufficient matched optical tension stations",
            "inconsistent optical tension stations", "primary narrow UNKNOWN; no qualified alternate withdrawal permit",
            "missing fresh optical progress"
        } or str(r["reason"]).startswith(("fixed camera: required ", "work tick "))), "unclassified task stop")
    else:
        check(r["state"] == "DONE" and c["target"] and c["gates"]["ready_after_target"], "unbound completion")
    last_review = max(r["receipts"], key=lambda k:r["captures"][k]["tick"])
    return dict(index=block["index"], seed=block["seed"], band=block["band"], factor=block["factor"],
                receipt_sha256=sha(root/"receipt.json"), run_sha256=a["run_sha256"], success=a["common_success"],
                reduced_third=third is not None and third["old_m"]-third["issued_m"] > 1e-12,
                third=third, travel_m_per_arm=travel, updates=len(pulls), closures=r["closures"],
                final_prefix_mm=c["prefix_mm"], last_work=final_work(r), last_primary=r["receipts"][last_review],
                last_primary_frame=last_review, reason=r["reason"], false_targets=a["false_targets"],
                mechanics=c["mechanically_safe"], truth_isolation=c["gates"]["truth_isolation"], cleanup=rc["cleanup"])


def paths_free():
    return {str(p):not m7.lane.listening(p) for p in (PORT, PORT+20)}


def debit(out, slots, i, block, reg_sha):
    check(i == len(slots) < 6 and block["arms"] == [ARM] and block["case"] == CASE, "development budget/order")
    slip = out/f"d{i:02d}_debit.json"
    write(slip, dict(index=i, scheduled=block, registration_sha256=reg_sha, port=PORT))
    slots.append(i)


def run():
    check(__name__ != "__main__", "use the development-only launcher")
    plan = load(PLAN)
    blocks, ref, tc = preflight(plan)
    check(shutil.disk_usage(OUT.parent).free > 15*1024**3 and all(paths_free().values()), "space/lane unavailable")
    OUT.mkdir(exist_ok=False)
    write(OUT/"registration.json", dict(protocol=sha(PLAN), plan=plan, blocks=blocks, scene_sha256=
          m7.sha(ROOT/"scenes/davinci_si_articulated_verified.ttt"), simulator_sha256=m7.sha(m7.SIM)))
    reg_sha = sha(OUT/"registration.json")
    write(OUT/"started.json", dict(registration=reg_sha, authorization="development_only", attempt_cap=6))
    slots, results = [], []
    status, error = "INCOMPLETE", None
    try:
        for i, block in enumerate(blocks):
            check(sha(PLAN) == load(OUT/"registration.json")["protocol"] and sha(OUT/"registration.json") == reg_sha,
                  "registration drift")
            preflight(plan)
            check(shutil.disk_usage(OUT).free > 8*1024**3 and all(paths_free().values()), "space/lane fault")
            root = OUT/f"d{i:02d}_candidate"
            check(not root.exists(), "slot already present")
            debit(OUT, slots, i, block, reg_sha)
            # Reuse acquisition AND the independent M7 scorer, not the legacy block allocator.
            dispatch = m7.variant(m7.slot, PLAN=PLAN, OUT=OUT, spec=lambda:dict(blocks=blocks),
                                  location=lambda *_:root, policy=adapter.port)
            check(dispatch(i, ARM, PORT), "acquisition/scorer fault; see slot receipt")
            result = summarize(root, dict(index=i, **block), ref, tc)
            write(root/"summary.json", result)
            results.append(result)
            print("sealed", i, result["band"], result["success"], result["reason"], flush=True)
        wins = sum(r["success"] for r in results)
        exercised_wins = sum(r["success"] and r["reduced_third"] for r in results)
        status = "DEVELOPMENT_QUALIFIED" if wins >= 2 and exercised_wins >= 1 else "DEVELOPMENT_NOT_QUALIFIED"
    except SafetyStop:
        status, error = "SAFETY_FAILED", traceback.format_exc()
    except Exception:
        error = traceback.format_exc()
    free = paths_free()
    if not all(free.values()) and status != "SAFETY_FAILED":
        status = "INCOMPLETE"
    write(OUT/"decision.json", dict(status=status, registration_sha256=reg_sha, debited=slots,
          unstarted=[i for i in range(len(blocks)) if i not in slots], audited_slots=len(results),
          completions=sum(r["success"] for r in results),
          completions_with_reduced_third=sum(r["success"] and r["reduced_third"] for r in results),
          results=results, error=error, ports_free=free, confirmation_authorized=False))
    print(status, error or "", flush=True)
    return 0 if status in ("DEVELOPMENT_QUALIFIED", "DEVELOPMENT_NOT_QUALIFIED") else 1
