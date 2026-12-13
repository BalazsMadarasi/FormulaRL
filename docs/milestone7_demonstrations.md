# Milestone 7 expert demonstrations

## Task 17B results

The initial archive has 56,243 control decisions from 12 complete laps, 24 recovery sections and two paired expert speed probes. Three workers collected it in 50.0 s, with a peak working set of 167.2 MiB in the largest worker. All 38 episodes reached their objective. The default 180 km/h expert completed the full circuit in 200.601202 s. The randomized full-lap times ranged from 198.193151 to 200.077496 s. The collector ran the existing `SpaController` against the accepted provisional geometry and calibrated profile through `FormulaDrivingEnv.reset` and `step`.

| Partition | Complete episodes | Decisions |
| --- | ---: | ---: |
| Training | 25 | 40,574 |
| Supervised validation | 11 | 14,259 |
| Speed probes | 2 | 1,410 |

The training partition contains one deterministic default-start lap and eight laps with randomized stations and moving starts. Three other randomized laps and one section from each of eight station groups form the supervised validation partition. Section spawns varied independently in station, speed, lateral offset and heading. Initial speeds across the scored demonstrations ranged from 13.90 to 24.66 m/s, lateral offsets from −1.083 to +0.965 m, and heading errors from −0.0674 to +0.0732 rad. The section groups cover approaches to stations 0, 900, 1,900, 2,873, 3,870, 4,900, 5,850 and 6,700 m in simulation coordinates.

All 70 station bins have training support, with 356–1,478 decisions per bin. Recorded training speeds ranged from 11.76 to 50.01 m/s, and horizontal curvature ranged from −0.05689 to +0.05860 m⁻¹. The median steering action was −0.00228 and 22.52% of decisions had absolute steering at least 0.1. The expert requested braking on 31.95% of decisions. Training-state lateral offsets ranged from −1.164 to +1.041 m and heading errors from −0.0910 to +0.0822 rad. The manifest contains the full station histograms and action, speed, curvature and error quantiles for each partition. [Initial manifest](../outputs/training/milestone7/demonstrations/manifest.json)

Both speed ceilings reached a 1,000 m target starting at 2,450 m in 35.217471 s. That trace peaked at 159.82 km/h, below both ceilings. The paired Kemmel test started at 1,200 m and used the same 1,000 m target at both speeds. The 180 km/h expert took 23.281745 s at a peak of 180.001 km/h. The 171 km/h expert took 24.036239 s at a peak of 171.001 km/h. The speed probes were excluded from cloning to keep the target action consistent for the same observations. [Kemmel manifest](../outputs/training/milestone7/expert-ceiling-kemmel/manifest.json)

## Data format and verification

`decisions.npz` stores the 38 raw `spa-v1` features from the current `reset` or previous `step` result, and the two normalized steering and signed-pedal labels sent to the environment during expert collection. Separate columns record executed actions, expert execution flags, step index, timestamp, spawn and current station, speed, curvature, clearance, lateral offset and heading error. `episode_id` joins the arrays to the manifest, which carries outcomes, exact reset options, seeds, expert settings, schema names, regeneration arguments and hashes of the simulator archive, vehicle profile and collection sources. The collector saves every episode and masks failed expert-only episodes out of both supervised partitions.

The initial archive is 9.47 MiB with SHA-256 `3c0da0e26927122630dac7e2d97b1ad0fe4aba14def5d105734072b4533e292e`. A fresh 52.0 s run produced a byte-identical archive. The split uses whole episodes and the validation IDs are disjoint from training IDs. A focused test replays the executed actions through the public environment and checks exact observation-label pairing. A second test verifies that a timed-out expert episode is retained and excluded from cloning, and that corrective expert labels are recorded separately from learner-executed actions. [Initial archive](../outputs/training/milestone7/demonstrations/decisions.npz) · [Verification manifest](../outputs/training/milestone7/demonstrations-verification/manifest.json)

Run the following PowerShell commands from the nested repository to reproduce the archives at fresh paths.

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_demonstrations --output-dir outputs/training/milestone7/demonstrations-reproduction --compare-expert-ceiling
.\.venv\Scripts\python.exe -m scripts.generate_demonstrations --output-dir outputs/training/milestone7/expert-ceiling-kemmel-reproduction --workers 2 --laps 0 --sections-per-station 0 --compare-expert-ceiling --ceiling-probe-start-m 1200
```

## Task 17E corrective collection

The first DAgger pass used the standalone epoch-133 clone on four full-lap starts and 24 perturbed 600 m starts. It queried the 180 km/h expert for every valid pre-action observation and executed deterministic learner actions until clearance fell below 1.1 m. Six episodes triggered that takeover. The expert recovered one to lap completion after taking over near station 245.89 m with 0.965 m clearance. The other five ended in three off-track and two low-speed exits. Takeovers near stations 2,218–2,221 m occurred with heading errors of 0.99–1.19 rad, leaving little scope for recovery by the conventional expert.

The pass recorded 10,765 labels in 25.2 s, with 6,924 learner-executed and 3,841 expert-executed decisions. It reached five section completions with learner actions alone and one assisted lap completion. Nineteen episodes failed with `unsupported_low_speed` and three went off track. In the 15 learner-executed decisions between 8 and 9 m/s, the learner always requested braking and the expert always requested positive pedal. The collection pass serves as direct evidence of a longitudinal control error under the learner's state distribution. The assisted lap stays separate from independent policy evaluation. [DAgger manifest](../outputs/training/milestone7/dagger-round-1/manifest.json)

A supplementary corrective pass ran the expert with correlated action perturbations. Each block drew independent bounded steering and pedal offsets, held for 5–15 control steps, then added them to the clean expert labels and clipped the executed action to the original action space. The labels, sampled offsets and clipped actions are saved separately. Successful episodes are training-only. Failed episodes stay in the archive with both supervised masks disabled.

| Steering / pedal amplitude | Laps | Sections | Recorded decisions | Training decisions | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| ±0.020 / ±0.150 | 5/12 | 8/8 | 36,475 | 22,261 | 26.3 s |
| ±0.012 / ±0.075 | 10/12 | 8/8 | 47,318 | 41,984 | 31.9 s |

Both passes used the same scenarios and random draws. Five low-speed exits and two off-track exits occurred at the higher amplitude. The milder experiment had one of each. Its training partition covered every station bin with 395–1,435 decisions per bin. It reached speeds from 11.04 to 50.61 m/s and lateral offsets from −1.821 to +1.148 m. In its training data, 1% of heading errors were below −0.0559 rad and 1% were above +0.0589 rad, with broader extremes than the original expert data. These are expert-directed recovery rollouts. [Higher amplitude manifest](../outputs/training/milestone7/recovery-perturbed-expert/manifest.json) · [Milder amplitude manifest](../outputs/training/milestone7/recovery-perturbed-expert-mild/manifest.json)

The second DAgger pass targeted the repeat off-track exit near station 6,244 m. The 15 section spawns lay between 5,129 and 6,140 m with initial speeds of 28.2–44.2 m/s, and the targets were 1,300 m downstream. Three additional full-lap starts captured the longer approach. This pass used the epoch-88 DAgger1 policy and gave the expert 40 decisions per intervention after clearance fell below 1.55 m. The section targets had 11/15 completions, all with learner actions. The pass collected 14,433 decisions in 29.6 s, including 5,130 between 5,650 and 6,650 m and 702 between 6,150 and 6,250 m. Seventeen decisions executed the expert. All three full-lap collection attempts exited off track between 6,243.45 and 6,246.69 m after reaching the intervention threshold with heading errors of −0.92 to −1.31 rad. On those approaches from 6,150 to 6,250 m, steering and pedal MAE against the expert were 0.113 and 0.189, respectively. Shortly before station 6,197 m in the default run, the learner requested about −0.12 steering at 42.4 m/s while the expert requested −0.37. The labels capture the earlier correction before the eventual exit. [Round 2 manifest](../outputs/training/milestone7/dagger-round-2/manifest.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_demonstrations --output-dir outputs/training/milestone7/dagger-round-1-reproduction --learner outputs/training/milestone7/bc/checkpoints/bc-best-epoch-133 --seed 18701 --workers 3 --laps 4 --sections-per-station 3 --section-length-m 600 --takeover-clearance-m 1.1
.\.venv\Scripts\python.exe -m scripts.generate_demonstrations --output-dir outputs/training/milestone7/recovery-perturbed-expert-reproduction --seed 18751 --workers 4 --laps 12 --sections-per-station 1 --train-only --steering-noise 0.02 --pedal-noise 0.15
.\.venv\Scripts\python.exe -m scripts.generate_demonstrations --output-dir outputs/training/milestone7/recovery-perturbed-expert-mild-reproduction --seed 18751 --workers 4 --laps 12 --sections-per-station 1 --train-only --steering-noise 0.012 --pedal-noise 0.075
.\.venv\Scripts\python.exe -m scripts.generate_demonstrations --output-dir outputs/training/milestone7/dagger-round-2-reproduction --learner outputs/training/milestone7/bc-dagger-1/checkpoints/bc-best-epoch-088 --seed 18791 --workers 3 --laps 3 --focus-stations 5350 5650 5900 6100 6300 --sections-per-station 3 --section-length-m 1300 --section-min-start-speed-mps 28 --section-max-start-speed-mps 48 --takeover-clearance-m 1.55 --takeover-steps 40
```
