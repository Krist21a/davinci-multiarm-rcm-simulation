"""Once-only archived third-command comparison. No simulator or live dispatcher."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

import marked_bench_replay as m7

ROOT = m7.ROOT
sys.path.insert(0, str(ROOT/"scripts/vision"))
from m6_hinge_feedback import pull_step
from phase32_third_pull import LIMITS, accepted_total, guarded_proposal


SPEC = ROOT/"config/task/phase32_third_pull_screen_v1.json"
DRAFT = ROOT/"config/task/phase32_traction_v1_draft.json"
EVIDENCE = "validation/task/phase32_relax_evidence_v1.json"
TOL = 1e-12
check = m7.require


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_new(p, data):
    with p.open("x", encoding="ascii", newline="\n") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def take_tick(records, tick):
    """Advance an ordered, previously sealed stream only up to this request."""
    for record in records:
        if record["tick"] == tick:
            return record
        if record["tick"] > tick:
            break
    raise ValueError(f"missing ordered optical sample at {tick}")


def prefix(label, at, pin, audited, cfg):
    run = m7.read(at/"run.json", pin)
    check(pin == audited["run_sha256"] and audited["run"] == (at/"run.json").relative_to(ROOT).as_posix(),
          "wrong archived prefix")
    registration = m7.read(at.parent/"registration.json", run["registration_sha256"])
    check(cfg == registration["plan"]["traction"] and all(cfg[k] == v for k, v in LIMITS.items()),
          "frozen control constants changed")
    steps = []
    row = dict(label=label, run_sha256=pin, commands=steps, later_response_used=False)
    travel, previous_tick = 0., 0
    loads, samples = iter(run["load"]), iter(audited["samples"])
    for n in range(3):
        batch = run["traction"][n]
        tick = batch["tick"]
        name = f"{tick:03d}_work"
        capture = run["captures"][name]
        load, sample = take_tick(loads, tick), take_tick(samples, tick)
        d = load["deficit_m"]
        # The earlier audit replayed these same spans from RGB-D; use the unrounded
        # archived SI value only after binding that evidence to the accepted load.
        check((sample["frame"], sample["sha256"]) == (name, capture["sha256"]) and
              sample["in_archived_load_log"] is True and sample["status"] == "recovery_required" and
              d == batch["error_m"] and 1000*d == sample["deficit_mm"] and load["travel_m"] == travel and
              capture["closed"] is True and load["closed"] is True and d > cfg["deadband_m"] and
              len(sample["matched_rows"]) >= cfg["min_pairs"] and sample["mad_mm"]/1000 <= cfg["max_mad_m"],
              "load not admitted on this closed exposure")
        old = pull_step(d, travel, cfg)
        check(old == batch["step_m"] and batch["microsteps"] == math.ceil(old/cfg["max_slew_m"]),
              "original increment/microstep count differs")
        # In the frozen sampler an appended load is only reachable after guard()
        # and deficit() return. Partial earlier batches cannot reach here either:
        # accepted_total validates both arms before advancing travel or count.
        try:
            candidate = guarded_proposal(d, travel, n, tick=load["tick"], expected_tick=capture["tick"],
                                         previous_tick=previous_tick, closed=load["closed"], guard_ok=True,
                                         partial=False)
        except ValueError as exc:
            row.update(prefix_passed=False, stop="candidate_refused_admitted_input", at=tick, reason=str(exc))
            return row
        count = math.ceil(candidate/cfg["max_slew_m"])
        check(count > 0 and candidate/count <= cfg["max_slew_m"], "invalid split of proposed motion")
        steps.append(dict(ordinal=n+1, tick=tick, exposure_sha256=capture["sha256"], deficit_m=d,
                          prior_accepted_travel_m=travel, legacy_m=old, candidate_m=candidate,
                          candidate_microsteps_per_arm=count, reduction_m=old-candidate))
        if old != candidate or n == 2:
            row.update(prefix_passed=(n == 2 and 0 < candidate <= old),
                       stop="first_different_command" if old != candidate else "end_of_registered_prefix")
            return row
        # Count an old batch as history only on the identical branch. Never accept
        # its microstep outcomes as the consequences of a different proposal.
        travel += accepted_total(old, batch["commands"])
        previous_tick = tick
    raise RuntimeError("unreachable prefix boundary")


def inputs(spec, rows):
    draft = m7.read(DRAFT, spec["draft_sha256"])
    evidence = m7.read(ROOT/EVIDENCE, draft["sources"][EVIDENCE])
    delivery, plan, plan_pin = m7.registration()
    check(evidence["delivery_sha256"] == m7.DELIVERY_SHA and evidence["protocol_sha256"] == plan_pin,
          "wrong archived support replay")
    for block in (3, 8, 12):
        label = f"b{block:02d}_pull"
        check(plan["blocks"][block]["case"] == "relax_large", "wrong M7 case")
        rc = m7.receipt(delivery, plan_pin, block, "pull")
        audited, = [s for s in evidence["m7"] if s["block"] == block and s["arm"] == "pull"]
        check(audited["receipt_sha256"] == delivery["receipts"][label], "unbound M7 audit")
        rows.append(prefix(label, m7.OUT/label/"relax_large", rc["result"]["run_sha256"], audited,
                           evidence["traction_config"]))
    m6 = m7.OUT.parent/"m6_hinge_support_v3"
    matrix = m7.read(m6/"matrix.json", plan["parents"]["matrix.json"])
    pin = matrix["cases"]["relax_large"]["decision_sha256"]
    audited = evidence["m6_reference"]
    check(pin == audited["decision_sha256"] and matrix["cases"]["relax_large"]["passed"] is True,
          "M6 control not bound to successful reference")
    decision = m7.read(m6/"relax_large/decision.json", pin)
    rows.append(prefix("m6_v3_relax_large", m6/"relax_large", decision["run_sha256"], audited,
                       evidence["traction_config"]))
    check([r["label"] for r in rows] == spec["inputs"], "wrong input schedule")


def main(out):
    spec = json.loads(SPEC.read_bytes())
    out.mkdir(exist_ok=False)
    reg = out/"registration.json"
    files = [Path(__file__), SPEC, DRAFT, ROOT/"scripts/analysis/marked_bench_replay.py",
             ROOT/"scripts/vision/phase32_third_pull.py", ROOT/"scripts/vision/m6_hinge_feedback.py",
             ROOT/"scripts/tests/test_phase32_third_pull.py"]
    write_new(reg, dict(protocol=spec, sources={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    rows, error, controls, gates = [], None, {}, {}
    try:
        draft = m7.read(DRAFT, spec["draft_sha256"])
        m7.verified(files[-2], draft["sources"]["scripts/vision/m6_hinge_feedback.py"])
        suite = unittest.defaultTestLoader.discover(str(ROOT/"scripts/tests"), pattern="test_phase32_third_pull.py")
        tests = unittest.TextTestRunner(verbosity=1).run(suite)
        controls = dict(run=tests.testsRun, errors=len(tests.errors), failures=len(tests.failures), skipped=len(tests.skipped))
        check(controls["run"] > 0 and not tests.errors and not tests.skipped, "synthetic control infrastructure failure")
        if tests.failures:
            status = "OFFLINE_NOT_QUALIFIED"
        else:
            inputs(spec, rows)
            gates["through_third"] = all(r["prefix_passed"] for r in rows)
            gates["at_least_one_m7_reduced"] = any(len(r["commands"]) == 3 and r["commands"][2]["reduction_m"] > TOL
                                                   for r in rows[:3])
            m6_steps = rows[3]["commands"]
            gates["m6_third_matches"] = len(m6_steps) == 3 and abs(m6_steps[2]["reduction_m"]) <= TOL
            status = "OFFLINE_COMMAND_GATE_MET" if all(gates.values()) else "OFFLINE_NOT_QUALIFIED"
    except Exception as exc:
        status, error = "INCOMPLETE", f"{type(exc).__name__}: {exc}"
    write_new(out/"decision.json", dict(status=status, registration_sha256=sha(reg), controls=controls,
                                        checks=gates, prefixes=rows, error=error, new_trajectories=0,
                                        new_exposures=0, commands_dispatched=0, live_authorized=False))
    print(status, error or "")
    return {"OFFLINE_COMMAND_GATE_MET":0, "OFFLINE_NOT_QUALIFIED":1, "INCOMPLETE":2}[status]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New offline evidence directory only")
    raise SystemExit(main(parser.parse_args().out))
