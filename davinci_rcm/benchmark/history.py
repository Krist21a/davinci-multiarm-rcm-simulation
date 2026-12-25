"""Verify and aggregate the sealed M7 delivery without replaying any run."""

import hashlib
import json
from collections import Counter

from ..paths import Assets

STUDY = "m7_marked_hinge_v1"
DELIVERY_SHA256 = "34d4d606cfc42a528090676ee5da7b28c5d8056414256deb2e8aca123ea78dde"
STRATEGIES = ("fixed", "view", "pull", "both")


def _read(assets, relative, expected):
    area, name = relative.split("/", 1)
    data = assets.path(area, name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {relative}")
    return json.loads(data)


def report(*, root=None) -> str:
    """Derive every count from a bound, hash-checked receipt, then check the decision."""
    assets = Assets(root)
    base = f"validation/task/{STUDY}"
    manifest = _read(assets, f"{base}/delivery_manifest.json", DELIVERY_SHA256)
    protocol = f"config/task/{STUDY}.json"
    digest = manifest["files"][protocol]
    blocks = _read(assets, protocol, digest)["blocks"]
    key = f"{base}/decision.json"
    decision = _read(assets, key, manifest["files"][key])
    remaining = manifest["receipts"].copy()
    totals, wins = Counter(), Counter()
    contrasts = {}
    for i, block in enumerate(blocks):
        case = block["case"]
        if sorted(block["arms"]) != sorted(STRATEGIES):
            raise ValueError("Unexpected M7 strategy assignment")
        totals[case] += 1
        outcomes = {}
        for arm in STRATEGIES:
            slot = f"b{i:02d}_{arm}"
            rc = _read(assets, f"{base}/{slot}/receipt.json", remaining.pop(slot))
            binding = rc["protocol"], rc["block"], rc["arm"], rc["error"]
            ok = rc["result"]["common_success"]
            if binding != (digest, i, arm, None) or type(ok) is not bool:
                raise ValueError(f"Invalid receipt {slot}")
            wins[case, arm] += ok
            outcomes[arm] = ok
        if case != "nominal":
            delta = outcomes["both"] - outcomes["fixed"]
            contrasts.setdefault(case, Counter())[{1: "win", 0: "tie", -1: "loss"}[delta]] += 1
    if remaining or set(totals) != set(decision["by_case"]):
        raise ValueError("Incomplete M7 schedule")
    for case, count in totals.items():
        for arm in STRATEGIES:
            cell = decision["by_case"][case][arm]
            if (cell["scored"], cell["verified_done"]) != (count, wins[case, arm]):
                raise ValueError(f"Inconsistent decision for {case}/{arm}")
    paired = Counter()
    for case, result in contrasts.items():
        if result != Counter(decision["contrasts"][case]["both_vs_fixed"]):
            raise ValueError(f"Inconsistent contrast for {case}")
        paired.update(result)

    def row(name, values):
        return f"{name:<22}" + "".join(f"{v:>9}" for v in values)

    n = sum(totals.values())
    lines = [
        f"M7 {STUDY} | {n * len(STRATEGIES)} sealed receipts | read-only",
        "Verified completions / scored trials (archived common_success)",
        row("case", STRATEGIES),
    ]
    for case, count in totals.items():
        lines.append(row(case, [f"{wins[case, arm]}/{count}" for arm in STRATEGIES]))
    lines.extend((
        row("total", [f"{sum(wins[c, a] for c in totals)}/{n}" for a in STRATEGIES]),
        f"Disturbed pairs only, both vs fixed: {paired['win']} wins / "
        f"{paired['tie']} ties / {paired['loss']} loss",
        "Hashes checked for delivery, protocol, decision and receipts. No raw arrays replayed.",
        "Non-anatomical PBD coupon. Strain is not measured tissue force.",
        "M3 anatomical localization remains blocked. No clinical safety claim.",
    ))
    return "\n".join(lines)
