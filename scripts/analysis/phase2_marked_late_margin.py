"""Phase 2 offline scorer-side diagnostic. Never dispatch or modify a controller."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "validation/task"
STUDY = "phase2_marked_late_margin_v1"
PLAN = ROOT / "config/task" / (STUDY + ".json")
PLAN_SHA = "0faa2084a5f0257ffba0f11cdc48754b5674e2dd16830cc8b559e32651286b0a"
M6, M7 = "m6_hinge_support_v3", "m7_marked_hinge_v1"
ARCHIVES = {
    M6: ("marked-m5v4-m6-public-v1.zip", "2fe73923b5f8c281fbeb453db23239bf33dfaaf86989c0ca46ef67946c48ead0"),
    M7: ("m7-marked-replay-public-v1.zip", "b9a5d5e45c2337e8e98accd51ea1c2f3e767f0f7d644be141cfe18f209f16e5e"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def protocol():
    require(sha(PLAN) == PLAN_SHA, "unexpected protocol revision")
    plan = json.loads(PLAN.read_bytes())
    for name, pin in plan["pins"].items():
        require(sha(ROOT / name) == pin, f"unbound input: {name}")
    return plan


def open_archives(directory, stack):
    if directory is None:
        return {}
    archives = {}
    for study, (name, pin) in ARCHIVES.items():
        source = stack.enter_context((directory / name).open("rb"))
        require(hashlib.file_digest(source, "sha256").hexdigest() == pin, f"wrong ZIP: {name}")
        source.seek(0)
        archives[study] = stack.enter_context(zipfile.ZipFile(source))
    return archives


def load_frame(folder, meta, archive):
    path = folder / meta["file"]
    key = path.relative_to(ROOT).as_posix()
    data = path.read_bytes() if archive is None else archive.read(key)
    require(hashlib.sha256(data).hexdigest() == meta["sha256"], f"unbound NPZ: {key}")
    return np.load(io.BytesIO(data), allow_pickle=False)


def classify(row, limit, tolerance):
    bank, tip, total = (row[k + "_mm"] for k in ("bank", "tip", "total"))
    parts = [row[k + "_mm"] for k in ("outer_to_center", "raw_station", "inverse", "construction")]
    require(all(map(math.isfinite, [bank, tip, total, *parts])), "nonfinite signed error")
    require(abs(bank + tip - total) < tolerance and abs(sum(parts) - bank) < tolerance,
            "inconsistent signed decomposition")
    return dict(offset=bank > limit and total <= limit, exceeds=total > limit)


def census(run, judge):
    names = sorted(name for name, m in run["captures"].items()
                   if m.get("work_prefix", 0) >= 6 and m.get("work_estimate") is not None)
    require(names == sorted(judge["late_optimism_mm"]), "late frame census differs")
    require(set(names) <= run["scoring_sidecars"].keys(), "missing paired geometry")
    return names


def counts(rows):
    def identity(r):
        return r["frame_sha256"], r["sidecar_sha256"], r["prefix_mm"]

    return dict(frames=len(rows), distinct_input_pairs=len({identity(r) for r in rows}),
                distinct_offset_pairs=len({identity(r) for r in rows if r["offset"]}),
                contributing_slots=len({r["slot"] for r in rows}),
                offset_frames=sum(r["offset"] for r in rows),
                offset_slots=sorted({r["slot"] for r in rows if r["offset"]}),
                exceeding_frames=sum(r["exceeds"] for r in rows),
                exceeding_slots=sorted({r["slot"] for r in rows if r["exceeds"]}))


def summarize(slots):
    require(len(slots) == len({s["slot"] for s in slots}), "duplicate slot")
    groups, by_prefix = defaultdict(list), defaultdict(list)
    for slot in slots:
        key = (slot["study"], slot["case"])
        groups[key].append(slot)
        for row in slot["rows"]:
            by_prefix[key + (row["prefix_mm"],)].append(row)
    return dict(
        slots=len(slots), no_late_estimate=sum(not s["rows"] for s in slots),
        **counts([r for s in slots for r in s["rows"]]),
        by_case=[dict(study=k[0], case=k[1], slots=len(group),
                      no_late_estimate=sum(not s["rows"] for s in group),
                      **counts([r for s in group for r in s["rows"]]))
                 for k, group in sorted(groups.items())],
        by_prefix=[dict(study=k[0], case=k[1], prefix_mm=k[2], **counts(rows))
                   for k, rows in sorted(by_prefix.items())])


def sources(plan, m7, delivery, schedule, schedule_sha):
    population = plan["population"]
    matrix = m7.read(TASK / M6 / "matrix.json", delivery["parent"]["matrix.json"])
    require(matrix["protocol"] == M6 and matrix["registration_sha256"] == delivery["parent"]["registration.json"]
            and set(matrix["cases"]) == set(population[M6]), "M6 parent or cases differ")
    for case in population[M6]:
        folder = TASK / M6 / case
        pin = matrix["cases"][case]["decision_sha256"]
        # M7 also pins the nominal decision directly. Both cases are bound by the M6 matrix.
        if case == "nominal":
            require(pin == delivery["parent"]["nominal/decision.json"], "M6 decision mismatch")
        judge = m7.read(folder / "decision.json", pin)
        yield M6, case, folder, pin, judge, matrix["registration_sha256"]

    require(len(schedule["blocks"]) == population[M7]["blocks"], "M7 block count differs")
    for i, block in enumerate(schedule["blocks"]):
        require(sorted(block["arms"]) == sorted(population[M7]["arms"]), "M7 arm set differs")
        for arm in block["arms"]:
            key = f"b{i:02d}_{arm}"
            folder = TASK / M7 / key / block["case"]
            result = m7.receipt(delivery, schedule_sha, i, arm)["result"]
            judge = result["controller"]
            require(judge["run_sha256"] == result["run_sha256"], "M7 result run mismatch")
            yield M7, key, folder, delivery["receipts"][key], judge, schedule_sha


def analyze_slot(source, audit, m7, calibration, limit, tolerance, archives):
    study, key, folder, pin, judge, registration = source
    slot = f"{study}/{key}"
    run = m7.read(folder / "run.json", judge["run_sha256"])
    require(run["case"] == judge["case"] == folder.name and run["error"] is None,
            f"unbound case: {slot}")
    if study == M7:
        reg = m7.read(folder.parent / "registration.json", run["registration_sha256"])
        require(key == f"b{reg['block']:02d}_{reg['arm']}" and
                reg["protocol"] == registration, f"wrong M7 registration: {slot}")
    else:
        require(run["registration_sha256"] == registration, "wrong M6 registration")
    rows = []
    for name in census(run, judge):
        meta, side = run["captures"][name], run["scoring_sidecars"][name]
        with load_frame(folder, meta, archives.get(study)) as image:
            optical = audit.optical(image, meta, calibration)
        with load_frame(folder, side, archives.get(study)) as truth:
            recorded = meta["work_estimate"]
            true_distance = truth["nodes_world"][10, 11:13].mean(0) - truth["tcp_world"]
            projection = float(1000 * ((recorded["displacement"] - true_distance) @ recorded["axis"]))
            row = audit.measure(name, meta, side, optical, truth,
                                judge["late_optimism_mm"][name], projection)
        row.update(slot=slot, **classify(row, limit, tolerance))
        rows.append(row)
    require(judge["gates"]["late_margin"] is (bool(rows) and not any(r["exceeds"] for r in rows)),
            f"archived late gate differs: {slot}")
    return dict(study=study, slot=slot, case=folder.name, decision_or_receipt_sha256=pin,
                run_sha256=judge["run_sha256"], rows=rows)


def build(directory=None):
    plan = protocol()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import marked_bench_replay as m7
    delivery, schedule, schedule_sha = m7.registration()
    require(m7.report()["scored_slots"] == 52 and schedule["parents"] == delivery["parent"],
            "M7 parent identity differs")
    reg = m7.read(TASK / M6 / "registration.json", delivery["parent"]["registration.json"])
    for path, pin in reg["sources"].items():
        if path.startswith("scripts/vision/") and path.endswith(".py"):
            m7.verified(ROOT / path, pin)
    import phase32_late_error_audit as audit
    fk = "validation/task/m5_v3_rigid_fk_v2.json"
    cal = m7.read(ROOT / fk, reg["sources"][fk])["calibration"]
    calibration = SimpleNamespace(**{k: np.asarray(v) for k, v in cal.items()})
    limit, tolerance = 1000 * plan["margin_m"], plan["agreement_mm"]
    reference = audit.load(TASK / "phase32_late_error_audit_v1.json")
    require(limit == 1000 * audit.margin(0.) == reference["late_margin_mm"], "limit mismatch")
    reference_rows = [dict(row, slot="phase32/d00_candidate", **classify(row, limit, tolerance))
                      for row in reference["rows"]]
    with ExitStack() as stack:
        archives = open_archives(directory, stack)
        slots = [analyze_slot(source, audit, m7, calibration, limit, tolerance, archives)
                 for source in sources(plan, m7, delivery, schedule, schedule_sha)]
    summary = summarize(slots)
    require(summary["slots"] == 54 and len(reference_rows) == 7, "population incomplete")
    return dict(study=STUDY, protocol_sha256=PLAN_SHA, script_sha256=sha(Path(__file__)),
                limits=plan["limits"], margin_mm=limit, public_summary=summary,
                offset_recurred=bool(summary["offset_frames"]), reference_only=counts(reference_rows),
                slots=slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="read both Zenodo v1 ZIPs directly without extraction")
    parser.add_argument("--out", required=True, type=Path, help="new JSON outside the sealed studies")
    args = parser.parse_args()
    target = args.out.resolve()
    if target.exists() or target.suffix != ".json" or (
            target.is_relative_to((ROOT / "validation").resolve()) and target.parent != TASK.resolve()):
        parser.error("provide a new JSON outside sealed evidence directories")
    try:
        result = build(args.archives)
        data = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with target.open("x", encoding="utf8", newline="\n") as out:
            out.write(data)
        print(json.dumps(result["public_summary"], indent=2))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.error(f"incomplete analysis: {exc}")


if __name__ == "__main__":
    main()
