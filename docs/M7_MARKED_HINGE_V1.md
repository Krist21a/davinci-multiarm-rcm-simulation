# Marked hinge: paired view and traction comparison

[Protocol](../config/task/m7_marked_hinge_v1.json) | [Decision](../validation/task/m7_marked_hinge_v1/decision.json) | [Independent evidence check](../validation/task/m7_marked_hinge_v1/audit.json) | [Local replay file hashes](../validation/task/m7_marked_hinge_v1/replay_files.json)

The [closed M6 rule baseline](M6_HINGE_DEV.md) is unchanged. All four arms use its v3 outboard support estimator, v2 view law, printed hinge, three markers, work camera and calibrated primary review. Only optional corrective actions differ. A verified endpoint means a fresh primary TARGET(9), structural agreement, and a closed return to ready with unchanged edges. Moving the camera or recovering optical tension is not the primary endpoint.

| Condition | Both fixed | Active view only | Active traction only | Both active |
| --- | ---: | ---: | ---: | ---: |
| Nominal identity block | 1/1 | 1/1 | 1/1 | 1/1 |
| View bias | 3/3 | 2/3 | 3/3 | 2/3 |
| Large relaxation | 0/3 | 0/3 | 0/3 | 0/3 |
| Persistent occlusion | 0/3 | 0/3 | 0/3 | 0/3 |
| Moving occlusion | 0/3 | 0/3 | 0/3 | 0/3 |

On the 12 disturbed blocks the combined policy versus fixed had 0 wins, 11 ties and 1 loss in verified completions. In the discordant view-bias block, after two view corrections the optical support reading requested recovery; view-only stopped and combined pulled once then refused an above-band span. With large relaxation both traction-enabled arms made three bilateral requests per run and stopped at structural prefixes 9, 7 and 5 mm, without a valid terminal return. Without traction all three stopped at 5 mm. Under both occluders every arm stopped at 5 mm. The moving fixture ran on simulation steps: fixed-view arms stopped at its initial obstruction before a movement step, not after recovering a moving target.

52 registered attempts, no replacements or missing cells; 14 verified target returns and no false targets. Mechanical checks and cleanup passed in all 52; all ended closed. The nominal block reproduced the archive; it is an identity check, not four independent successes. The three seeds vary disturbance magnitude and allocation on one frozen fixture, not anatomy or independent mechanical families. This small simulation comparison does not sign M6/M7 acceptance or qualify markerless Q3. Retain negative results without changing the frozen policy.

The delivery manifest links each slot receipt, which binds its run, exposure tables and scorer sidecars. Restore the hash-matched raw assets before optical replay; a Git checkout with only the JSON and source files is not a complete data snapshot. All historical and study output paths are write-once; do not rerun over them.
