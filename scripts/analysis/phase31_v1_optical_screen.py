"""One read-only V1 screen of sealed exposures. No dispatcher or simulator import."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import marked_bench_replay as archive

ROOT = archive.ROOT
sys.path.insert(0, str(ROOT / "scripts/vision"))
import m6_hinge_parallax_v5_1 as v51
import m6_hinge_parallax_v5_2 as v52
from m6_hinge_feedback import features
from phase31_view_v1 import Refusal, packet, propose

PLAN = ROOT / "config/task/phase31_v1_optical_screen.json"
V52 = ROOT / "validation/task/m6_hinge_parallax_probe_v5_2"
V4 = ROOT / "validation/task/m6_hinge_parallax_probe_v4_r2/occlusion_persistent"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_new(path, data):
    with path.open("x", encoding="ascii", newline="\n") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


def exposure(folder, m):
    with np.load(archive.verified(folder/m["file"], m["sha256"]), allow_pickle=False) as z:
        f = SimpleNamespace(rgb=z["rgb"], depth=z["depth"], R=z["cam_R"], t=z["cam_t"],
                            focal=float(z["focal"]), far=float(z["far"]))
        return f, z["q"]


def evaluate(folder, run_pin, tick, remaining, rig, old_gate=None):
    run = archive.read(folder/"run.json", run_pin)
    reg = archive.read(folder.parent/"registration.json", run["registration_sha256"])
    base = run["captures"]["011_work"]
    now = run["captures"][f"{tick:03d}_work"]
    f0, q0 = exposure(folder, base)
    f, q = exposure(folder, now)
    obs = features(f, now["v3_marker"], reg["plan"]["traction"]["station_rows"])
    for k in ("bank_bounds", "center", "depth"):
        archive.require(np.array_equal(obs[k], now["feedback"][k]), "unbound measured bank")
    controls = [m for m in run["captures"].values() if 11 <= m["tick"] <= tick]
    closed = all(m["closed"] and m["closures"] == 2 and not m["shutter"] and not m["alternate"] for m in controls)
    archive.require(len(controls) == tick-10 and closed, "unbound stationary work sequence")
    for m in controls[1:-1]:
        _, intermediate_q = exposure(folder, m)
        archive.require(np.allclose(intermediate_q, q0, atol=1e-6, rtol=0), "reference epoch changed")
    ecm = np.asarray(now["ecm"])
    try:
        prediction = propose(packet(f0, base["v3_marker"], q0, f, now["v3_marker"], q,
                                    obs, ecm, rig, remaining, closed))
    except Refusal as exc:
        prediction = dict(passed=False, proposal_id=None, refusal=str(exc))
    if old_gate is not None:
        archive.require(now["sha256"] == old_gate["frame_sha256"] and not old_gate["passed"], "wrong last-step input")
        stored = v51.reference(f0, base["v3_marker"], q0)
        delta, extra = v52.last_step(f, now["feedback"], stored, q, ecm, rig, reg["plan"]["camera"])
        archive.require(abs(extra-old_gate["predicted_extra_px"]) <= 1e-6 and extra < 3 and
                        np.allclose(delta, old_gate["delta_deg"], atol=1e-6, rtol=0), "old failed law not reproduced")
        prior = dict(source="v5.2 forecast, not an executed step", delta_deg=delta.tolist(), extra_px=extra)
    else:
        actions = [a for a in run["camera"] if a["tick"] == tick and a["closed"] and a["accepted"]]
        archive.require(len(actions) == 1 and actions[0]["mode"] == "parallax", "wrong historical action")
        prior = dict(source="M7 executed first step", delta_deg=actions[0]["delta_deg"])
    different = (not np.allclose(prior["delta_deg"], prediction["first_delta_deg"], rtol=0, atol=1e-6)
                 if prediction["passed"] else None)
    return dict(input=folder.relative_to(ROOT).as_posix(), run_sha256=run_pin,
                reference_sha256=base["sha256"], exposure_sha256=now["sha256"], tick=tick, remaining=remaining,
                prediction=prediction, old=prior, first_proposal_differs=different)


def screen(rows, spec):
    draft = archive.read(ROOT/"config/task/phase31_marked_view_v1_draft.json", spec["draft_sha256"])
    evidence = "validation/task/phase31_occlusion_evidence_v1.json"
    slots = archive.read(ROOT/evidence, draft["sources"][evidence])["slots"]
    rigpath = ROOT/"config/instruments/rcm_config.json"
    rigs = archive.read(rigpath, "5a3729261e7455ee8276035a5a50e9ceadf7cc0bd5b48fff3accf1c5e1c90ed5")
    rig, = [r for r in rigs if r["arm"] == "ecm" and r["constrain_roll"]]
    selected = [r for r in slots if r["arm"] == "view"]
    archive.require([r["block"] for r in selected] == [2, 4, 6, 7, 9, 10], "wrong selection")
    for r in selected:
        rows.append(evaluate(archive.OUT/r["slot"]/r["case"], r["run_sha256"], 12, 3, rig))
    old = archive.read(V52/"clearance.json", draft["sources"][(V52/"clearance.json").relative_to(ROOT).as_posix()])
    pins = archive.read(V52/"registration.json", old["registration_sha256"])["sources"]
    rows.append(evaluate(V4, pins[(V4/"run.json").relative_to(ROOT).as_posix()], 14, 1, rig, old))


def main(out):
    spec = json.loads(PLAN.read_bytes())
    out.mkdir(exist_ok=False)
    reg = out/"registration.json"
    sources = [PLAN, Path(__file__), *[ROOT/"scripts/vision"/name for name in (
        "phase31_view_v1.py", "phase31_projection_v1.py", "m6_hinge_feedback.py",
        "m6_hinge_parallax_v5_1.py", "m6_hinge_parallax_v5_2.py")]]
    write_new(reg, dict(protocol=spec, source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in sources}))
    rows, error = [], None
    try:
        screen(rows, spec)
        passed = sum(r["prediction"]["passed"] for r in rows)
        status = "V1_OPTICAL_FORECAST_ONLY" if passed == 7 else "V1_NOT_QUALIFIED"
    except Exception as exc:
        status, error = "INCOMPLETE", f"{type(exc).__name__}: {exc}"
    write_new(out/"decision.json", dict(status=status, error=error, registration_sha256=digest(reg),
                                       assessed=len(rows), qualified=sum(r["prediction"]["passed"] for r in rows),
                                       new_trajectories=0, live_authorized=False, rows=rows))
    print(status, len(rows), error or "")
    return 0 if status == "V1_OPTICAL_FORECAST_ONLY" else (2 if error else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory only")
    raise SystemExit(main(parser.parse_args().out))
