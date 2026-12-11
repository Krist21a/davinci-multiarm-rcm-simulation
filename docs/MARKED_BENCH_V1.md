# Marked benchmark: offline entry point

The default commands expose **archived** results without launching a simulator.
A separate, opt-in [fixed-policy engineering batch](#fixed-policy-interface) is sealed;
it is not an open dispatcher for new policies, seeds or experiments.
The specimen is a non-anatomical PBD sheet. A successful replay verifies a
simulation record, not clinical safety and not M6/M7 acceptance.

## Two different ways to reproduce a number

From the repository root in PowerShell, with Python 3.13 and
[the pinned environment](../requirements-lock.txt):

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/bench.py list
& $py -B scripts/bench.py report
& $py -B scripts/bench.py score --block 11
```

- `list` shows the 13 registered blocks and their four allocations.
- `report` needs only Git files and the Python standard library. It checks
  the sealed delivery manifest, binds the receipts to protocol, block and arm,
  and counts their verified completions. The nominal identity block appears in
  the table but not in the 12 disturbed pairs (both vs fixed: 0/11/1 W/T/L).
  This is **not** a fresh optical score.
- `score` needs the selected block's M7 NPZ files at their repository-relative
  paths. Use a fresh checkout; never run a historical collector over evidence.
  The command verifies frame and sidecar hashes, calls the frozen per-slot scorer
  in memory, checks the full result against each archived receipt, and checks
  the pairing. JSON goes to stdout, frozen scorer diagnostics to stderr. A valid
  replay of a failed task exits successfully with `verified_done: false` for
  that arm. A missing file, integrity error or score disagreement is an error.
  Do not run with Python `-O`; the historical code uses assertion guards.
- Block 11 is the discordant view-bias pair. Expected: `fixed` and `pull`
  complete; `view` and `both` do not. This example was selected to exercise a
  retained failure, not to estimate performance on a new seed.
  [Local replay evidence](../validation/task/marked_bench_offline_replay_v1.json):
  only that block's 146 NPZ members were restored from the staged ZIP onto a
  clean checkout of `82be90c` with the two entry-point files added. All four
  scores matched. This did not test downloading the archives from Zenodo.

  [Post-publication check](../validation/task/marked_bench_zenodo_public_replay_v1.json):
  an anonymous download of the M7 ZIP (4,780,017,589 bytes, resumed using HTTP
  ranges) matched its published SHA-256. All 1,694 members matched the manifest
  derived from Git. With only block 11 restored onto a clean `ba90bf1` checkout,
  the frozen scorer reproduced all four receipts, including the two failures.
  No new trajectories were collected; the other 12 blocks and the M5-v4/M6
  public download were not tested in this check.

## External artifacts on Windows

The marked `list`, `report` and block replay do not need the markerless `F:` data
drive. Some **offline regression tests** do. Point the following commands to a
directory containing the files named under `F:/davinci_m5_learn/` in the
[external dependency manifest](../config/data/offline_regression_data_v1.json):

```powershell
$env:DAVINCI_M5_LEARN = 'E:\research-data\davinci_m5_learn'
& $py -B scripts/bench.py check-external
$id = [guid]::NewGuid().ToString('N')
& $py -B scripts/bench.py run offline --require-data --require-external --out "validation/safety/regressions_$id.json"
```

`--external-root PATH` overrides the environment. Checking hashes does not
mount a drive or load a DLL. To *run* frozen consumers from a copy, the folder
must be named `davinci_m5_learn` and `F:` must be unused or already point to the
correct data. The wrapper must not replace an occupied drive; no edits to frozen
paths are needed. A temporary Windows `subst` mapping, if needed, is visible to
other processes in the login session; avoid concurrent mapped runs. If the
wrapper is forcibly killed, inspect `subst` before doing anything to `F:`.
`--require-data` and `--require-external` are independent; neither downloads
missing data. Without an alternate root the underlying offline runner keeps its
ordinary fresh-clone skip behavior.

## Published replay dataset

Krist Abra (2026). *Marked hinge RGB-D and scorer sidecars for the da Vinci-style multi-arm simulation benchmark* (v1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25055325

Published 2026-12-11 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Use the version DOI above to cite these exact archive bytes. The [public record](https://zenodo.org/records/25055325)
contains the two ZIP archives, their SHA-256 companions, `replay_npz_v1.json` and `DATASET_README.md`.
Use [the pinned CLI revision](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/ba90bf177584477c6fe72f4d5d07d75176fe416e)
for the replay commands. The data license does not relicense code or third-party assets.

| Public archive | Members | What it adds to Git |
| --- | ---: | --- |
| `m7-marked-replay-public-v1.zip` | 1,694 | Raw M7 captures and scoring/review sidecars for 52 paired slots |
| `marked-m5v4-m6-public-v1.zip` | 699 | Marked M5-v4/M6 archived arrays in the corresponding manifest group |

Before publication, these ZIP files were checked member by member against
the derived manifest by the packer. Expected SHA-256 of the archive bytes
(the identity of these particular packages, not a guarantee of bit-identical
recompression):

```text
b9a5d5e45c2337e8e98accd51ea1c2f3e767f0f7d644be141cfe18f209f16e5e  m7-marked-replay-public-v1.zip
2fe73923b5f8c281fbeb453db23239bf33dfaaf86989c0ca46ef67946c48ead0  marked-m5v4-m6-public-v1.zip
```

The parent inventory includes 52 + 22 simulator logs. These contain local paths
and device identifiers and are **not** public replay inputs. No historical
manifest or source artifact is edited. Public and historical bundle IDs differ
deliberately. The historical M7 replay manifest also references predecessor
inputs: 51 come from the separate [offline-regression release](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/data-offline-regression-v1).
Do not mistake a block replay for a full historical audit. The two new packages
do not include external markerless models, the simulator, or a full experiment
environment.

To verify a downloaded M7 archive (set `$data` to its directory), first compare
its SHA-256 to the published checksum. Use a fresh research-branch checkout
without conflicting captures and extract there. Derive the trusted member
manifest from Git; the destination manifest must not already exist.

```powershell
$zip = Join-Path $data 'm7-marked-replay-public-v1.zip'
$want = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $want) { throw 'Wrong archive' }
$manifest = Join-Path $env:TEMP ("marked-replay-" + [guid]::NewGuid() + ".json")
& $py -B scripts/data/zenodo_replay_manifest.py --out $manifest
if ($LASTEXITCODE -ne 0) { throw 'Could not derive public manifest' }
& $py -m zipfile -e $zip .
if ($LASTEXITCODE -ne 0) { throw 'Extraction failed' }
& $py scripts/data/verify_raw_bundle.py --manifest $manifest --bundle m7-marked-replay-public --require-complete
if ($LASTEXITCODE -ne 0) { throw 'Replay files missing or changed' }
& $py -B scripts/bench.py score --block 11
```

For the companion archive use `marked-m5v4-m6-public` as the bundle ID.
[`pack_bundle.py`](../scripts/data/pack_bundle.py) accepts the same derived
manifest and verifies every member again after compression. The original
[raw inventory](../config/data/raw_data_manifest_v1.json) remains authoritative
for local archives including logs.

## Fixed-policy interface

The trusted Python [policy](../scripts/task/marked_policy_v1.py) implements
`decide(cue: Cue) -> Action`. The adapter passes just one optical request category:
`TRACKING`, `REQUIRED_VIEW` or `SUPPORT_DEFICIT`. It never passes the Port, scene,
block, seed, structural score or a mutable observation dictionary. This is an API
boundary for trusted code, not process isolation for untrusted plugins. There is
no generic plugin loader or direct motion command. The cutter, closed review
and guarded withdrawal remain with the frozen FSM. `HOLD` declines an optional
tracking correction; it cannot turn a mandatory view/support correction into
permission to continue. `REQUEST_GUARDED` can only request the existing control
path; the fixed baseline always returns `HOLD`.

The [protocol](../config/task/marked_fixed_identity_v1.json) was committed at
`f0a4867` before launching the batch via `bench.py run fixed-identity
--run-registered-batch`. The primary comparison hashes the entire recorded run
after excluding its execution UUID, not just the final cut or the sequence of
FSM states. The independently rescored receipts are also compared after checking
their respective run-file hashes and excluding process-specific bookkeeping.

**Registered result: INCOMPLETE.** One nominal slot was debited; 12 challenge
slots were not started. After the fresh simulation and independent scoring
succeeded, the installed ZMQ client had rebound `__main__.require` to its
one-argument RPC helper. The comparison called it as a two-argument invariant
check and stopped. No registered comparison completed; no slot was repeated.
The [batch decision](../validation/task/marked_fixed_identity_v1/decision.json)
counts only fully compared slots, not the nominal scorer's successful endpoint.
The batch root is write-once. Do not move/delete it or resume v1. The CLI
launcher now imports the frozen runner as a module, avoiding that name clash;
this entry-point repair is not a new live verification.

**Post-stop nominal check, no new acquisition.** Reading the retained run in
a separate process found exactly one differing top-level field: `run_id`.
The registered trajectory and normalized receipt hashes both matched. Each
run's 23 raw frames, 23 scorer sidecars and both edge tables were rehashed.
Both had four closures, 9 mm, closed return, and zero corrective camera/traction
motions. Runtime adapter binding/cue counts were not persisted before the
exception and are unknown. This does **not** verify any disturbed trajectory,
nor replace the `INCOMPLETE` decision.
[Nominal audit](../validation/task/marked_fixed_identity_v1/nominal_offline_audit.json)

### Final fixed-arm confirmation (v2)

[Registered at `9ccbf92`](../config/task/marked_fixed_identity_v2.json), before acquisition. The separate `fixed-identity-v2` dispatcher imported the runner outside `__main__` and wrote each adapter counter receipt before comparison. It reused the exact v1 fixed policy, adapter and identity comparator. The [decision](../validation/task/marked_fixed_identity_v2/decision.json) is `IDENTICAL`: all 13 recorded trajectories and normalized independent scorer receipts matched in schedule order, without retries. The nominal and three view-bias slots reached 9 mm; the six occlusion and three large-relaxation slots retained their respective closed refusals at 5 mm. This is completion in 4/13 tasks, not 13/13.

There was one recorded adapter binding per slot. It held 30 optional tracking requests, refused six required view corrections and three support recoveries; no corrective camera or traction motions were issued. The runner verified 197 captures, 159 work sidecars and 38 review sidecars. The [evidence manifest](../validation/task/marked_fixed_identity_v2/evidence_manifest.json) binds the committed JSON; fresh NPZ files remain local. This is fixed-policy identity on one fixture, not an active-policy test, an efficacy result, or authorization for another batch.

## Research budget and next gate

The public offline replay slice used **zero new simulations**. The separate
identity v1 batch had a ceiling of 13 and hard-stopped after one. Unstarted
slots are not a budget to spend after that stop. The separately registered v2 used exactly 13 additional attempts and is also sealed (14 total across v1 and v2); no third engineering batch is planned. The frozen M7 runner remains the reference. This result does not release a general-purpose plugin interface or a v1.0-rc.

Before enabling **any** new research run, register the question, exact schedule,
development/confirmation splits, scoring rule, attempt cap and terminal
conclusions. Debit a slot *before* launch; failed starts and diagnostics consume
slots. At a cap or early-stop, seal the result including missing slots; no new
diagnostic batch, replacement seed, relaxed threshold, or automatic extension.
The fixed-only runner uses write-once pre-launch debits; future research
dispatch must enforce its own ledger. Neither Zenodo publication nor the engineering batch opens Phase 3,
markerless P2/Q4, or a signed acceptance gate.

Working caps for the subsequent questions are recorded here so that a packaging
milestone does not silently turn into a new study. These are **ceilings, not
allocations**; stricter frozen protocols take precedence.

| Future question | Maximum acquisition | Terminal decision |
| --- | --- | --- |
| Marked camera under occlusion | Development: 3 versions x 6 trajectories. Confirmation once: 20 fixed/candidate pairs (40 trajectories). | No qualifying version, failed confirmation or exhausted cap: retain negative/inconclusive result. Report actual paired outcomes; never assume the fixed arm scored zero. |
| Marked traction after large relaxation | Development: 3 x 6. Confirmation once: 10 pairs (20 trajectories). | Stop if the only solution requires widening the optical safety band. No confirmation rerun. |
| Marked combined M7-v2 | Only after a qualifying component: one 21-block, four-policy batch (84 trajectories). | Seal the entire planned matrix beside M7-v1; keep nominal separate and no replacement of the historical baseline. |
| Marked second specimen (optional) | Up to 2 mechanical rounds x 8 trajectories; one five-condition evaluation. | Stop on failed mechanics at cap; report actual evaluated conditions and unstarted slots. |
| Markerless P2 mechanics and optics | At most 2 x 8 mechanical trajectories; optics at most 2 x 16 partial/clean pairs. | Do not proceed without mechanical stability, terminal observability and a registered landing-tolerance screen. If generating pairs or measuring the landing window needs extra runs, register them **inside** a hard total or do not launch. |
| P2 development and Q4 (optional) | One development evaluation and at most one preregistered revision. No training, collection or Q4 until exact trajectory caps, per-band counts and feasibility are frozen. Q4 planning ceiling: 2,000 trajectories; never shrink a started evaluation. | Underpowered counts are inconclusive, not a pass. Stop on missed qualification or depleted budget; no Q5-Q7 by default. |

Use distinct terminal conclusions for **failed in development**, **failed in
confirmation**, and **insufficient data**. A policy might complete some tasks
without passing its registered criterion. Do not report those as zero successes.
