"""Describe a sealed relaxation receipt without acquiring or rescoring a trajectory."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "validation/task/phase32_traction_dev_v1"
AUDIT_SHA = "7e64be2b29c726c33ec3ebae31c1e86319f0cac59eea682db07727a7c8467fd6"
PRIMARY = ("mechanics", "truth_isolation", "optical_structural_agreement", "ready_after_target",
           "exact_9", "late_margin")
# Same closed-refusal cases as phase32_traction_dev.summarize; unknown stops are not task outcomes.
REFUSALS = {
    "optical span above loaded band", "optical tension feedback budget exhausted",
    "traction travel exhausted or negative request", "insufficient matched optical tension stations",
    "inconsistent optical tension stations", "primary narrow UNKNOWN; no qualified alternate withdrawal permit",
    "missing fresh optical progress",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch: {path.name}")
    return json.loads(data)


def classify(rc, run):
    """Separate clean FSM termination from frozen common_success; never classify a fault as a refusal."""
    try:
        return _classify(rc, run)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"incomplete or malformed scored receipt: {exc}") from exc


def _classify(rc, run):
    a = rc["result"]
    c, clean = a["controller"], rc["cleanup"]
    gates = c["gates"]
    require(set(gates) == set(PRIMARY) | {"feedback_exercised"} and
            all(type(v) is bool for v in gates.values()), "missing, unknown or nonboolean scorer gate")
    require(rc["error"] is None and run["error"] is None and run["case"] == c["case"] == "relax_large"
            and a["run_sha256"] == c["run_sha256"], "fault or wrong scored run")
    require(clean == a["simulation_cleanup"] and clean["exited"] is True and clean["ports_free"] is True
            and run["port_free"] is True, "cleanup not verified")
    require(a["closed"] is True and run["closed"] is True and not run.get("mechanical_veto")
            and gates["mechanics"] and c["mechanically_safe"] is True and gates["truth_isolation"]
            and a["false_targets"] == [], "unsafe, false-target or isolation fault")
    require(run["state"] == c["state"] and run["reason"] == c["reason"] and run["closures"] == c["closures"],
            "controller and run termination disagree")
    failed = [k for k in PRIMARY if not gates[k]]
    require(a["common_success"] is (not failed) and c["passed"] is all(gates.values()),
            "reported success contradicts frozen gates")
    target = c["target"]
    records = run["receipts"]
    require(c["reviews"] == {k:[v["verdict"], v["prefix"]] for k, v in records.items()},
            "primary return and independent review disagree")
    targets = [k for k, rec in records.items() if rec["verdict"] == "TARGET"]
    require(targets == ([] if target is None else [target]), "missing or conflicting target receipt")
    if target is not None:
        require(records[target]["alternate"] is False and c["reviews"][target] == ["TARGET", 9]
                and run["captures"][target]["closed"] is True, "not a primary closed TARGET(9)")
    if gates["ready_after_target"]:
        require(target is not None and run["ready"] is True, "scored withdrawal contradicts ready readback")
    state = c["state"]
    if state == "DONE":
        require(c["reason"] is None and target is not None and run["ready"] is True,
                "DONE without its terminal return")
        category = "DONE_QUALITY_REJECTED" if failed else "VERIFIED_COMPLETION"
    else:
        reason = c["reason"]
        require(state == "FAILED" and failed and target is None and not gates["ready_after_target"] and
                isinstance(reason, str) and (reason in REFUSALS or reason.startswith(("fixed camera: required ",
                                                                                      "work tick "))),
                "unclassified or inconsistent task stop")
        category = "CLOSED_TASK_REFUSAL"
    return dict(classification=category, fsm_state=state, primary_target_9=target is not None, target_frame=target,
                closed_ready_return=gates["ready_after_target"], verified_completion=a["common_success"],
                failed_primary_gates=failed, late_margin_passed=gates["late_margin"],
                legacy_feedback_exercised=gates["feedback_exercised"])


def build(archive=ARCHIVE):
    """Use the hash-pinned receipt and the existing post-stop audit, not NPZs or simulator services."""
    audit = pinned(archive/"poststop_slot_audit.json", AUDIT_SHA)
    dec = pinned(archive/"decision.json", audit["decision_sha256"])
    reg = pinned(archive/"registration.json", dec["registration_sha256"])
    debit = pinned(archive/"d00_debit.json", audit["debit_sha256"])
    root = archive/"d00_candidate"
    rc = pinned(root/"receipt.json", audit["receipt_sha256"])
    run = pinned(root/"relax_large/run.json", audit["run_sha256"])
    slot_reg = pinned(root/"registration.json", run["registration_sha256"])
    require(dec["registration_sha256"] == audit["registration_sha256"] == debit["registration_sha256"]
            and rc["result"]["run_sha256"] == audit["run_sha256"] and
            reg["protocol"] == slot_reg["protocol"] == rc["protocol"] and
            debit["index"] == rc["block"] == slot_reg["block"] == 0 and rc["arm"] == slot_reg["arm"] == "candidate"
            and debit["scheduled"] == reg["blocks"][0] == audit["schedule_entry"], "wrong receipt/slot binding")
    require(dec["status"] == audit["status"] == "INCOMPLETE" and dec["debited"] == [0]
            and dec["unstarted"] == audit["unstarted"] == list(range(1, len(reg["blocks"])))
            and dec["audited_slots"] == audit["official_summary_rows"] == len(dec["results"])
            and audit["launched"] == audit["scored_receipts"] == len(dec["debited"])
            and dec["confirmation_authorized"] is audit["confirmation_authorized"] is False,
            "inconsistent frozen batch accounting")
    slot = classify(rc, run)
    require(slot["verified_completion"] is audit["frozen_common_success"] and slot["fsm_state"] == audit["task_state"]
            and slot["target_frame"] == audit["final_primary"] and slot["closed_ready_return"] is
            audit["withdrawn_closed_ready_unchanged"] and slot["late_margin_passed"] is (not audit["exceeding_frames"]),
            "frozen receipt and post-stop audit disagree")
    slot.update(final_structure_mm=audit["final_structure_mm"], late_margin_limit_mm=audit["original_late_margin_mm"],
                exceeding_frames_mm={f:audit["late_optimism_mm"][f] for f in audit["exceeding_frames"]})
    return dict(kind="Offline receipt summary v2; not a replacement batch decision",
                inputs=dict(poststop_audit_sha256=AUDIT_SHA, decision_sha256=audit["decision_sha256"],
                            slot_receipt_sha256=audit["receipt_sha256"], run_sha256=audit["run_sha256"]),
                batch=dict(status=dec["status"], debited=dec["debited"], unstarted=dec["unstarted"],
                           official_summary_rows=dec["audited_slots"], scored_receipts=audit["scored_receipts"],
                           verified_completions_among_scored=audit["observed_verified_completions"],
                           confirmation_authorized=dec["confirmation_authorized"]),
                slot=slot, new_trajectories=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new JSON file outside the sealed batch")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(ARCHIVE):
        parser.error("refusing to write inside the sealed batch")
    result = build()
    with args.out.open("x", encoding="ascii", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
