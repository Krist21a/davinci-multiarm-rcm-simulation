# M6 active coordination on the M5-v4 hinge rail

This is an opt-in development runner for the non-anatomical M5-v4 specimen.
The default task, M5-v4 five-case records, signed gates and scene are unchanged.
The [original protocol](../config/task/m6_hinge_dev_v1.json) and
[constrained-view amendment](../config/task/m6_hinge_dev_v2.json) define success before
the simulator starts. An action request, an accepted actuator command, a
reacquired optical signal and a verified 9 mm endpoint are different outcomes.

**M6a.** The initial loaded work exposure establishes bilateral chord lengths
at printed stations 7--11. At each closed entrance hold the controller compares
only the same identified stations in a new RGB-D exposure (at least three).
The median length deficit drives equal proportional pull on PSM1/PSM3; the
dispersion, deadband, slew and total-travel limits can veto the action. A
subsequent observation, not the commanded distance or stored gripper positions,
decides whether recovery succeeded. Neither the value nor the sign of PBD strain
is a feedback input. The independent M5 model-band interlock still reads model
state to veto unsafe motion, as do the grasp, tear, damage and collision checks.
These optical lengths are not tissue forces.

**M6b.** The working camera tracks the terminal print and three tool markers.
Image-edge error and drift give a desired pixel displacement. A measured near
surface gives a relative displacement using foreground/background parallax.
The RCM projection Jacobian maps either error to a bounded yaw/pitch correction;
there is no list of search poses. Corrections require a closed, stationary cutter
and a new exposure. A work estimate is never an endpoint receipt. The separate
narrow measurement still requires the calibrated M5 primary pose, closed
entrance, agreeing readers and terminal edge-table verification.

The [v1 matrix](../validation/task/m6_hinge_dev_v1/matrix.json) is closed.
Nominal verified 9 mm with zero feedback motions. Under view bias two
corrections reacquired the work image; the final optical chord excess vetoed
review at an independently measured 9 mm. The persistent blocker hid two
markers. Its third correction requested yaw beyond the 6 degree limit, was
refused (zero collision blocks), and stopped the batch at 5 mm. Moving and
large-relax were **not run in v1**. The exact original M6 sources are in
`validation/task/m6_hinge_dev_v1/sealed_sources.zip`; the CLI scoring path
was subsequently corrected without rerunning the original trajectories.

V2 bounds the pixel-error solve by actual remaining ECM headroom before
command dispatch. It considers the marker rays and terminal bank separately,
not the empty space between them. Offsets from the last complete marker image
can direct the camera around an occluder, never localize a cutter for motion.
The Lua collision guard remains authoritative. The traction rule and scoring
thresholds are unchanged.

## Strong disturbances

- [V2 live matrix](../validation/task/m6_hinge_dev_v2/matrix.json):
  **view bias passes**. Two image-directed corrections recovered the biased
  working view; the fresh primary receipt and independent scorer both report
  9 mm with a closed return. Nominal made no corrections (all 19 common
  work/review capture hashes and the cutter moves match M5-v4). After the real
  bilateral 1.5 mm relaxation v2 also finished at 9 mm, **but failed the
  traction exercise gate**: the internal rims changed by only 0.067 mm vs the
  frozen 0.12 mm deadband. Neither persistent nor moving occlusion passed.
  In both cases the first legal parallax correction lost all three tool
  markers; without a directed correction both stopped closed at 5 mm.
- [V3 support screen](../validation/task/m6_hinge_support_screen_v3/decision.json):
  measure pink sheet pixels in depth contact with the visible outboard green
  grasp marker and the opposite printed stations in the **same** work exposure.
  No change to the specimen, controller gain, deadband or travel budget. The
  matched post-disturbance deficit is **1.602 mm**; the maximum absolute nominal
  deviation is 0.035 mm. Blanking the green contact gives no measurement. This
  is a calibration/development screen, not proof of a successful recovery.
- [V3 fresh live matrix](../validation/task/m6_hinge_support_v3/matrix.json):
  both nominal and **relax_large pass**. After both 1.5 mm inward commands,
  three bilateral feedback requests of 0.60, 0.60 and 0.30 mm per arm
  reduced the observed deficit from 1.602 to 1.035 to 0.437 to **-0.006 mm**.
  These were bounded proportional requests: the first two saturated the
  per-update cap and the last used the remaining travel, not a demonstrated
  improvement over an M7 ablation. Four closures, fresh `TARGET(9)`, matching
  9 mm full/partial extent, unchanged withdrawal edges, original closed ready
  joints, no tear/RCM/collision fault. Nominal needed no traction. This new
  support estimator has not passed a five-case integrated matrix.
- [V4 parallax planning screen](../validation/task/m6_hinge_parallax_screen_v4/decision.json):
  transporting optical rays only across unchanged cutter joints recovers the
  foreground search region. The constrained local image model predicts a
  clearance path at both first blocked exposures, but finds none within the
  **remaining two updates** at either recorded all-marker-loss state. This
  fails the preregistered screen, not a proof that every ECM path is infeasible.
  No v4 cutter control or live matrix. Test the *first* predicted escape on
  a separately registered closed, read-only view probe before another cut run.

## Closed parallax probes

The [v4 live probe](../validation/task/m6_hinge_parallax_probe_v4_r2/decision.json)
reproduced the two-bite setup, then held the closed cutter fixed. Both
cases retained the primary work chart and outboard support without edge-table
changes, RCM faults, or collision blocks. The **fixed** occluder recovered
the third marker after two moves but lost its final move to a false local-crop
truncation veto. The **moving** occluder prevented the planner from finding
clearance after the first move with 2.50 degrees of angular travel remaining.
This observation concerns that trajectory and planner, not every possible
two-axis path.

At the fixed failure frame the ROI ends before column 866, but the blocker is
fully visible through column 876 in the 1280-pixel image. The
[first full-component replay](../validation/task/m6_hinge_parallax_probe_v5/preflight.json)
exposed a different false veto: the bounding box of an unrelated component
touching the top sensor edge overstated its proximity to the markers.
[V5.1](../config/task/m6_hinge_parallax_probe_v5_1.json) measures whole foreground
components discovered within the ROI and checks true sensor-edge threats using
visible pixels and the original 10 px clearance. The
[archived-frame preflight](../validation/task/m6_hinge_parallax_probe_v5_1/preflight.json)
reproduces the first two proposals and emits a third of +0.918 degrees yaw and
+0.516 degrees pitch with the original budgets.

The [v5.1 fixed-obstacle live probe](../validation/task/m6_hinge_parallax_probe_v5_1/decision.json)
matched all three v4 prefix frame hashes and executed that third command.
At `[6.000 deg, 1.894 deg, 0.080 m]`, one fresh RGB-D exposure gave a valid
three-marker fit (54 distal pixels), the primary work chart and an outboard
span deficit of 0.073 mm. All motion, stationary-cutter and unchanged-edge
gates passed. **The probe still fails:** the near sphere remains within the
registered marker clearance, so with zero updates left the planner returns
`no view travel remaining`. Post-hoc measurement on `015_work` places the
nearest sphere pixel 8.41 px from the transported distal ray, inside the
10 px band. Reacquisition alone is not a permit to resume cutting. The
predicted shortest separation meets only the model boundary; a new
proposal could maximize clearance inside the last legal step, then check
the actual final RGB-D frame without relaxing the pass criterion.

The [v5.2 final-step forecast](../validation/task/m6_hinge_parallax_probe_v5_2/clearance.json)
tested that change on the same sealed frame. The candidate uses the full
1.25-degree last step and predicts 2.746 px of extra clearance, below the
preregistered 3.0 px model reserve. It did not qualify for a live run; this
does not prove all three-step paths infeasible. The next optical proposal
should reserve clearance from the *first* pose, not merely optimize the
last update at the yaw limit.

For moving occlusion, changing direction on first detection or using ECM
insertion is a separate experiment. A negative-yaw solution requiring
3.77 degrees still exceeds the registered 3.75 degrees of total angular
travel. Any insertion proposal needs a versioned step/slew and joint-coupled
motion budget before a closed read-only probe; staying within the position
limits alone is not a motion-budget qualification.

## Reproduce

Use the repository environment and a free dedicated RPC port 24763. Both the
registration and case directories must be new. One clean simulator instance is
started and stopped per case. An optical refusal is recorded; do not replay a
failed cell or move the goalposts. The runner enforces the nominal and mechanical
batch interlocks. On PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'validation/task/m6_hinge_repeat_01'
$runner = 'scripts/task/run_m6_hinge_dev.py'
$sim = 'C:/Program Files/CoppeliaRobotics/CoppeliaSimEdu/coppeliaSim.exe'
$version = 'v3'  # nominal + large relaxation; use v2 for the five-case camera study
& $py $runner --version $version --out $out
if ($LASTEXITCODE) { throw 'registration failed' }
$order = (Get-Content -Raw "$out/registration.json" | ConvertFrom-Json).plan.order
foreach ($case in $order) {
    & $py $runner --version $version --out $out --case $case --launch-simulator $sim
    $path = "$out/$case/decision.json"
    if (!(Test-Path $path)) { break }
    $d = Get-Content -Raw $path | ConvertFrom-Json
    if (!$d.mechanically_safe -or ($case -eq 'nominal' -and !$d.passed)) { break }
}
& $py scripts/analysis/report_m6_hinge_dev.py --out $out
```

To repeat the fixed-obstacle probe, choose a new output folder and run the
archived-frame preflight before allowing the dedicated simulator:

```powershell
$out = 'validation/task/m6_hinge_parallax_probe_v5_1_repeat_01'
$probe = 'scripts/analysis/probe_m6_hinge_parallax_v5_1.py'
& $py $probe --out $out
if ($LASTEXITCODE) { throw 'preflight refused' }
& $py $probe --out $out --launch-simulator $sim
```

Each `run.json` binds the raw exposure and scorer-only sidecars, feedback and
actuation logs. Each `decision.json` checks fresh optical receipts, the actual
late-work margin and independently scored structural endpoint/withdrawal.
`matrix.json` reports non-passes, including unattempted cells. A clean mechanical
stop is not a successful recovery. No independent trajectory or M7 comparison
is part of this matrix.

## M6 规则基线封存（v5.2）

有编码试样与三彩球的 M6 规则基线到此封存，作为无编码学习感知和学习型协同控制的对照。
[v1](../validation/task/m6_hinge_dev_v1/matrix.json) 原样保留；
[v2](../validation/task/m6_hinge_dev_v2/matrix.json) 的 `nominal` / `view_bias` 通过，
[v3](../validation/task/m6_hinge_support_v3/matrix.json) 的 `nominal` / `relax_large` 通过。
[v4 遮挡探针](../validation/task/m6_hinge_parallax_probe_v4_r2/decision.json) 未通过；
[v5.1](../validation/task/m6_hinge_parallax_probe_v5_1/decision.json) 重获三标记、主工作图和牵拉代理，
但末帧净空 `8.41 px < 10 px`；[v5.2](../validation/task/m6_hinge_parallax_probe_v5_2/clearance.json)
预测额外净空 `+2.746 px < 3.0 px`，未进入实景。`occlusion_persistent` 和
`occlusion_moving` 均不宣称通过。

停止 v5.3/v6、移动遮挡预测及 `insertion` 联合规则预算分支。既有源码、历史报告、门控与结果均不改写；
本节不构成 M6 或 M7 验收。独立复核使用
[封存回归报告](../validation/safety/regressions_m6_rule_baseline_freeze.json)。
