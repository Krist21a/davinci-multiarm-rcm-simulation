"""Describe already executed M7 relax_large slots and their separate M6 reference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import marked_bench_replay as m7

sys.path[:0] = [str(m7.ROOT/"scripts"/d) for d in ("task", "vision", "build", "learn")]
from m5_v4_hinge_controller_v1 import receipt as read_primary
from m6_hinge_feedback import deficit, pull_step
from m6_hinge_support import contact_chords
from seam_damage_v2 import DamageBaseline

CASE = "relax_large"
check = m7.require


def frame(root, meta):
    with np.load(m7.verified(root/meta["file"], meta["sha256"]), allow_pickle=False) as z:
        return SimpleNamespace(rgb=z["rgb"], depth=z["depth"], focal=float(z["focal"]), far=float(z["far"]))


def work_spans(root, meta, cfg):
    current = contact_chords(frame(root, meta), cfg["station_rows"])
    check(current == {int(k):v for k, v in meta["feedback"]["spans"].items()}, f"contact chords: {root}/{meta['file']}")
    return current


def describe(root, run_pin, judge, cfg, completed, factor):
    run = m7.read(root/"run.json", run_pin)
    check(judge["run_sha256"] == run_pin and run["case"] == CASE and run["error"] is None, "unbound run")
    check(run["closed"] and judge["mechanically_safe"] and judge["gates"]["truth_isolation"] and
          (run["closures"], run["reason"]) == (judge["closures"], judge["reason"]), "terminal checks")
    event = run["event"]
    check(event["closures"] == 2 and event["closed"] and set(event["arms"]) == {"psm1", "psm3"} and
          all(a["accepted"] and a["step_m"] == -.0015*factor for a in event["arms"].values()), "injection mismatch")
    check(not run["camera"] and not judge["camera_updates"], "unexpected camera action")
    caps = run["captures"]
    first = min(caps, key=lambda k:caps[k]["tick"])
    check(first == "001_work" and caps[first]["closed"], "missing loaded reference")
    reference = work_spans(root, caps[first], cfg)
    loads = {s["tick"]:s for s in run["load"]}
    check(len(loads) == len(run["load"]), "duplicate hold tick")
    work = {m["tick"]:(k, m) for k,m in caps.items() if k.endswith("_work")}
    last_tick = max(work)
    samples = []
    # The frozen sample_load() appends only AFTER deficit() returns. Replay the
    # final failed work exposure too; the preceding logged load can still be in band.
    for tick in sorted({*loads, last_tick}):
        name, meta = work[tick]
        check(meta["closed"], "not a closed work sample")
        current = work_spans(root, meta, cfg)
        matched = sorted(reference.keys() & current.keys())
        errors = [reference[k]-current[k] for k in matched]
        med = float(np.median(errors))
        mad = float(np.median(np.abs(np.asarray(errors)-med)))
        check(len(matched) >= cfg["min_pairs"] and mad <= cfg["max_mad_m"], "different support veto")
        try:
            value = deficit(reference, current, cfg)
        except ValueError as exc:
            check(str(exc) == run["reason"] == "optical span above loaded band" and tick == last_tick and
                  tick not in loads and med < -cfg["deadband_m"], "unexpected veto")
            status = "span_above_band"
        else:
            check(value == med and loads[tick]["deficit_m"] == value and loads[tick]["closed"], "load mismatch")
            status = "recovery_required" if value > cfg["deadband_m"] else "in_band"
        samples.append(dict(tick=tick, frame=name, sha256=meta["sha256"], closures=meta["closures"],
                            matched_rows=matched, deficit_mm=1000*med, mad_mm=1000*mad, status=status,
                            in_archived_load_log=tick in loads))
    pulls, travel = [], 0.
    for batch in run["traction"]:
        tick, delta, n = batch["tick"], batch["step_m"], batch["microsteps"]
        check(loads[tick]["deficit_m"] == batch["error_m"] and loads[tick]["travel_m"] == travel and
              delta == pull_step(batch["error_m"], travel, cfg), "unbound pull")
        check(n > 0 and n == int(np.ceil(delta/cfg["max_slew_m"])) and
              batch["commands"] == [dict(arm=arm, accepted=True) for _ in range(n) for arm in ("psm1", "psm3")],
              "bilateral pull not completed")
        travel += delta
        pulls.append(dict(tick=tick, step_mm_per_arm=1000*delta, microsteps_per_arm=n))
    check(len(pulls) == judge["traction_updates"] <= cfg["updates"] and travel <= cfg["travel_per_arm_m"],
          "pull count or travel mismatch")
    # Optical decisions are reconstructed before opening the independent edge tables.
    reviews, prior = [], None
    for name, rc in sorted(run["receipts"].items(), key=lambda item:caps[item[0]]["tick"]):
        meta = caps[name]
        check(meta["closed"] and not meta["alternate"] and not rc["alternate"] and rc["prior"] == prior,
              "not a bound primary review")
        verdict, prefix = read_primary(frame(root, meta), prior, meta["sigma"])
        check((verdict, prefix) == (rc["verdict"], rc["prefix"]) and judge["reviews"][name] == [verdict, prefix],
              "optical decision mismatch")
        reviews.append(dict(frame=name, sha256=meta["sha256"], tick=meta["tick"], closures=meta["closures"],
                            verdict=verdict, prefix_mm=prefix))
        if prefix is not None:
            prior = prefix
    check(set(run["receipts"]) == set(judge["reviews"]) == set(run["review_sidecars"]), "missing review")
    damage = DamageBaseline(m7.read(root/"uncut.json", run["uncut_sha256"]))
    edges = m7.read(root/"final.json", run["final_sha256"])
    end = damage.score(edges)
    for review in reviews:
        meta = run["review_sidecars"][review["frame"]]
        with np.load(m7.verified(root/meta["file"], meta["sha256"]), allow_pickle=False) as z:
            check(z["frame_sha256"].item() == review["sha256"] and z["closed"].item() and
                  (int(z["tick"]), int(z["closures"])) == (review["tick"], review["closures"]), "review binding")
            check(damage.score(z["edges"])["prefix_rows"] == review["prefix_mm"], "review disagrees with edges")
            if review["verdict"] == "TARGET":
                check(review["frame"] == judge["target"] and np.array_equal(z["edges"], edges),
                      "target/withdrawal disagreement")
        review["scorer_sidecar_sha256"] = meta["sha256"]
    check((end["prefix_rows"], end["farthest_partial_row_end"]) == (judge["prefix_mm"], judge["partial_mm"]),
          "final edges disagree")
    check(completed == (run["state"] == "DONE") == bool(judge["target"]) == judge["gates"]["ready_after_target"],
          "terminal outcome mismatch")
    return dict(run=root.relative_to(m7.ROOT).as_posix()+"/run.json", run_sha256=run_pin,
                reference_sha256=caps[first]["sha256"], final_edges_sha256=run["final_sha256"],
                injection_mm_per_arm=1000*event["arms"]["psm1"]["step_m"], camera_updates=0,
                samples=samples, pulls=pulls, travel_mm_per_arm=1000*travel, reviews=reviews,
                final_prefix_mm=end["prefix_rows"], farthest_complete_mm=end["farthest_row_end"],
                farthest_partial_mm=end["farthest_partial_row_end"], closed=run["closed"], closures=run["closures"],
                target_frame=judge["target"], verified_done=completed, stop_reason=run["reason"])


def evidence():
    delivery, plan, plan_pin = m7.registration()
    m6 = m7.OUT.parent/"m6_hinge_support_v3"
    reg = m7.read(m6/"registration.json", plan["parents"]["registration.json"])
    matrix = m7.read(m6/"matrix.json", plan["parents"]["matrix.json"])
    check(matrix["registration_sha256"] == plan["parents"]["registration.json"], "M6 matrix provenance")
    for rel, pin in reg["sources"].items():
        if rel.endswith(".py"):
            m7.verified(m7.ROOT/rel, pin)
    cfg = reg["plan"]["traction"]
    rows = []
    for block, b in enumerate(plan["blocks"]):
        if b["case"] != CASE:
            continue
        check(set(b["arms"]) == set(m7.ARMS) and len(b["arms"]) == len(m7.ARMS), "incomplete allocation")
        for arm in m7.ARMS:
            slot = f"b{block:02d}_{arm}"
            rc = m7.receipt(delivery, plan_pin, block, arm)["result"]
            root = m7.OUT/slot/CASE
            run = m7.read(root/"run.json", rc["run_sha256"])
            registration = m7.read(root.parent/"registration.json", run["registration_sha256"])
            check(registration["plan"]["traction"] == cfg, "optical bands changed")
            check((registration["protocol"], registration["block"], registration["arm"]) ==
                  (plan_pin, block, arm) and not rc["false_targets"] and run["event"] == rc["challenge"],
                  "slot binding")
            rows.append(dict(block=block, arm=arm, seed=b["seed"], factor=b["factor"],
                             receipt_sha256=delivery["receipts"][slot],
                             **describe(root, rc["run_sha256"], rc["controller"], cfg, rc["common_success"], b["factor"])))
    check([r["block"] for r in rows[::4]] == [3, 8, 12] and len(rows) == 12, "scope changed")
    source = matrix["cases"][CASE]
    judge = m7.read(m6/CASE/"decision.json", source["decision_sha256"])
    check(m7.read(m6/CASE/"run.json", judge["run_sha256"])["registration_sha256"] ==
          plan["parents"]["registration.json"], "wrong M6 registration")
    ref = describe(m6/CASE, judge["run_sha256"], judge, cfg, source["passed"], 1.)
    return dict(scope="Descriptive retrospective replay only. All M7 relax_large slots; M6 v3 relax_large is a "
                      "separate historical reference, not a fourth paired block. No action selection or new samples.",
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                delivery_sha256=m7.DELIVERY_SHA, protocol_sha256=plan_pin, m6_parents=plan["parents"],
                traction_config=cfg, new_trajectories=0, live_authorized=False,
                m7=rows, m6_reference=dict(decision_sha256=source["decision_sha256"], **ref))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file; no archived outputs overwritten")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    result = evidence()
    with args.out.open("x", encoding="ascii", newline="\n") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
