"""Score-side only: attribute signed late work error on one archived marked development slot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts/vision"))
from m5_v4_hinge_marker_v3 import read, reader_for
from m5_v4_hinge_work_v3 import margin, observe, primary


PLAN = ROOT/"config/task/phase32_late_error_audit_v1.json"
ARCHIVE = ROOT/"validation/task/phase32_traction_dev_v1"
SLOT = ARCHIVE/"d00_candidate/relax_large"
FORECAST_KEYS = ("total_mm", "bank_mm", "tip_mm", "outer_to_center_mm", "raw_station_mm", "inverse_mm")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, pin):
    need(digest(path) == pin, f"SHA-256 mismatch: {path.name}")
    return path


def load(path):
    return json.loads(path.read_bytes())


def optical(image, m, calibration):
    rgb, z, R, t, q = (image[k] for k in ("rgb", "depth", "cam_R", "cam_t", "q"))
    f, far = float(image["focal"]), float(image["far"])
    n = m["work_prefix"]
    need(n >= 6 and m["sigma"] == 0 and not m["shutter"] and not m["alternate"], "wrong late work domain")
    marker = read(reader_for(calibration, f, far), rgb, z)
    chart, route = observe(rgb, z, f, far, 0., n)
    need(marker["valid"] and marker == m["v3_marker"] and chart is not None and route == m["chart_route"] == "primary",
         "optical replay differs")
    axis = R @ chart.direction
    tip = np.asarray(marker["tip"])
    disp = R @ (chart.limit-tip)
    est = m["work_estimate"]
    need(np.allclose(axis, est["axis"], rtol=0, atol=1e-12) and
         np.allclose(disp, est["displacement"], rtol=0, atol=1e-12), "world estimate mismatch")

    # Recover the actual two optical stations *before* the frozen min selection.
    v11 = primary.v11
    sol, _, recovered = v11._solve_work(rgb, z, focal=f, far=far, sigma=0., prefix_mm=n, goal_mm=9)
    g, row, pair, _ = sol
    need(row == 10 and np.array_equal(g.direction, chart.direction), "wrong optical limit row/axis")
    ink, good, pink = v11.inks(rgb), v11._good(z, far), (rgb == v11.PINK).all(-1)
    corrected = np.stack([primary.inverse(p, z, good & (pink | ((ink >= 0) & (ink//13 == s))), 0., f)
                          for s, p in enumerate(pair)])
    axial = corrected @ chart.direction
    selected = int(np.argmin(axial))
    need(axial[0] != axial[1] and
         np.allclose(g.limit+(axial.min()-(pair @ g.direction).min())*g.direction, chart.limit, rtol=0, atol=1e-14),
         "ambiguous bank or inconsistent correction")
    return dict(R=R, t=t, q=q, axis=axis, disp=disp, limit=R@chart.limit+t, tip=R@tip+t,
                side=selected, raw=R@pair[selected]+t, corrected=R@corrected[selected]+t,
                raw_side=int(np.argmin(pair @ g.direction)), recovered=(selected, row) in recovered,
                marker_rms_mm=1000*marker["fit_rms_m"],
                marker_pixels={k:v["pixels"] for k,v in marker["fits"].items()})


def measure(name, m, sidecar, optics, truth, original, audited):
    need(truth["frame_sha256"].item() == m["sha256"] and int(truth["tick"]) == m["tick"] and
         bool(truth["closed"]) == m["closed"] and np.array_equal(truth["q"], optics["q"]), "unbound score sidecar")
    axis, nodes, tcp = optics["axis"], truth["nodes_world"], truth["tcp_world"]
    need(nodes.shape == (14, 24, 3) and tcp.shape == (3,) and np.isfinite(nodes).all() and np.isfinite(tcp).all(),
         "invalid scorer geometry")
    center = nodes[10, 11:13].mean(0)
    outer = nodes[10, (7, 16)[optics["side"]]]

    def axial(v):
        return float((1000*v) @ axis)

    bank = axial(optics["limit"]-center)
    tip = axial(tcp-optics["tip"])
    total = axial(optics["disp"]-(center-tcp))
    terms = dict(outer_to_center_mm=axial(outer-center), raw_station_mm=axial(optics["raw"]-outer),
                 inverse_mm=axial(optics["corrected"]-optics["raw"]),
                 construction_mm=axial(optics["limit"]-optics["corrected"]))
    need(max(abs(total-bank-tip), abs(bank-sum(terms.values())), abs(total-original), abs(total-audited)) < 1e-9,
         "additive decomposition or archived score disagrees")
    return dict(frame=name, frame_sha256=m["sha256"], sidecar_sha256=sidecar["sha256"],
                tick=m["tick"], prefix_mm=m["work_prefix"], closed=m["closed"], closures=m["closures"],
                raw_outer_column=(7, 16)[optics["raw_side"]], selected_outer_column=(7, 16)[optics["side"]],
                selected_station_used_fallback=optics["recovered"], marker_rms_mm=optics["marker_rms_mm"],
                marker_pixels=optics["marker_pixels"], estimated_remaining_mm=axial(optics["disp"]),
                actual_remaining_mm=axial(center-tcp), bank_mm=bank, tip_mm=tip, total_mm=total, **terms)


def build():
    plan = load(PLAN)
    audit = load(verified(ARCHIVE/"poststop_slot_audit.json", plan["audit_sha256"]))
    rc = load(verified(SLOT.parent/"receipt.json", audit["receipt_sha256"]))
    run = load(verified(SLOT/"run.json", audit["run_sha256"]))
    c = rc["result"]["controller"]
    scores = c["late_optimism_mm"]
    names = plan["frames"]
    need(c["run_sha256"] == rc["result"]["run_sha256"] == audit["run_sha256"] and
         sorted(scores) == sorted(audit["late_optimism_mm"]) == sorted(
             k for k,v in run["captures"].items() if v.get("work_prefix", 0) >= 6 and v["work_estimate"] is not None
         ) == names, "incomplete or misbound late-frame census")
    reg = load(verified(ROOT/"validation/task/m6_hinge_support_v3/registration.json", plan["optics_registration_sha256"]))
    for name, pin in reg["sources"].items():
        if name.startswith("scripts/vision/") and name.endswith(".py"):
            verified(ROOT/name, pin)
    fk = "validation/task/m5_v3_rigid_fk_v2.json"
    cal = SimpleNamespace(**{k:np.asarray(v) for k,v in load(verified(ROOT/fk, reg["sources"][fk]))["calibration"].items()})
    bound = 1000*margin(0.)
    need(bound == audit["original_late_margin_mm"], "wrong frozen margin")
    rows = {}
    for name in names:
        m, s = run["captures"][name], run["scoring_sidecars"][name]
        with np.load(verified(SLOT/m["file"], m["sha256"]), allow_pickle=False) as image:
            optics = optical(image, m, cal)
        with np.load(verified(SLOT/s["file"], s["sha256"]), allow_pickle=False) as truth:
            rows[name] = measure(name, m, s, optics, truth, scores[name], audit["late_optimism_mm"][name])
    focus = plan["focus"]
    need([n for n in names if rows[n]["total_mm"] > bound] == audit["exceeding_frames"] == [focus], "wrong exceedances")
    contrasts = {n:{k:rows[focus][k]-rows[n][k] for k in FORECAST_KEYS} for n in plan["contrasts"]}
    return dict(kind="Retrospective scorer-side attribution, one archived slot, not a policy evaluation",
                plan_sha256=digest(PLAN), script_sha256=digest(Path(__file__)), audit_sha256=plan["audit_sha256"],
                run_sha256=audit["run_sha256"], receipt_sha256=audit["receipt_sha256"],
                late_margin_mm=bound, rows=list(rows.values()), focus_minus_control_mm=contrasts,
                new_trajectories=0, new_exposures=0, confirmation_authorized=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh attribution JSON, outside the sealed run")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(ARCHIVE):
        parser.error("output exists or is inside the sealed archive")
    result = build()
    with args.out.open("x", encoding="ascii", newline="\n") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
