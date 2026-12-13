# Milestone 7 PPO and reward diagnostics

## Task 17A | Pure PPO plateau

The saved development history and checkpoint manifests confirm that all five snapshots below used `spa-v1`, the calibrated profile, signed legacy reward and 300 m training sections, with full-lap development tests on seeds 2101–2103. The 500k and 1M runs continued the earlier pure PPO training. The pilot and selected 500k standalone exports used seeds 3101–3105. Both seed sets are development evidence for Milestone 7.

| Saved checkpoint | Completed development laps | Median progress | Development mean forward speed | Development outcomes |
| --- | ---: | ---: | ---: | --- |
| Pilot final, 102,400 | 0/3 | 2.89% | 52.92 km/h | 3 off-track |
| 500k selected, 131,072 | 0/3 | 20.43% | 54.33 km/h | 3 off-track |
| 500k final, 503,808 | 0/3 | 16.10% | 67.85 km/h | 3 off-track |
| 1M selected, 606,208 | 0/3 | 26.80% | 63.13 km/h | 3 off-track |
| 1M final, 1,003,520 | 0/3 | 21.20% | 79.65 km/h | 2 off-track, 1 low-speed exit |

The pilot and selected 500k standalone medians were 7.35% and 16.30%, respectively, with 0/5 successful laps each. The 606k checkpoint's longest attempt covered 2,120.79 m and its fastest forward speed was 95.46 km/h. The 1M final reached 121.63 km/h but covered at most 1,689.00 m. The expert's default lap was 200.601202 s, approximately 124.70 km/h by horizontal station, with 1.869 m minimum CG boundary clearance, 0.0541 m RMS lateral error and about 0.599/0.606 peak front/rear tyre utilization. The geometry is provisional. [Read the original simulator report](spa_simulation_report.md).

### Track positions and control patterns

- **2,873 m.** From spawns at 751.630 m and 1,010.461 m, selected 606k seeds 2101 and 2102 left the track at 2,872.615 and 2,872.719 m, 0.103 m apart. Positive lateral offset occurred on 93.3% and 92.2% of their decisions, with averages of +1.83 and +1.67 m. Their mean steering actions were −0.0035 and −0.0038. The evidence supports a systematic leftward tracking offset, while a constant signed steering command bias does not explain it. Over the final 40 m, the two runs moved from about +3.2 m to +5.5 m and only turned back toward the centre after most of their clearance was spent. At 2,860/2,872/2,890 m the left limit changes from +6.00 to +5.60 to +2.94 m. Curvature at 2,872 m is only +0.000245 1/m, and terminal front/rear tyre utilization stays below 0.18/0.18. The width transition exposes poor earlier lateral control. The expert cleared this region around its centre, at approximately 134 km/h near 2,872 m versus the policies' 68–69 km/h.
- **6,700 m.** From station 6,596.655 m, 606k and final 1M seed 2103 failed on opposite sides at 6,718.636 and 6,701.741 m. The corridor was 12 m wide at both failures, while curvature flipped from −0.0299 1/m at 6,700 m to +0.0376 1/m at 6,719 m. The 606k run reached 1.95 rad absolute heading error, briefly lost net station progress and went off the right boundary. The 1M run applied positive throttle for every decision, reached 106 km/h near 6,675 m and eventually hit both tyre limits. The expert was already braking as it passed the same spawn station and drove around 51 km/h near 6,680 m. This region exposes braking and heading-control errors on a reversing curvature sequence.
- **Low speed.** Final 1M seed 2102 exited at 2,483.732 m with `unsupported_low_speed`. In the preceding two seconds, pedal actions remained negative and the forward speed fell from 13.60 to about 8.00 m/s. At the final valid projection, CG clearances were still 3.50/8.50 m. The trace is consistent with prolonged braking as a failure mechanism.
- **Action distributions.** In seeds 2101 and 2102, the selected checkpoint spent 11.6–13.0% of decisions braking, versus 13.7–19.2% for the final. The final's 95th-percentile throttle was 0.251–0.271, up from 0.125–0.133. Seed 2103 went from braking on 21.8% of steps to 0%. The expert's default lap had 32.3% braking decisions and a 95th-percentile throttle of 0.381. None of the six 1M episode traces reached ±0.999 in either commanded axis. Tyre saturation and command saturation are distinct here.

The 606k checkpoint logged 88% training section completion, and the final logged 78%. Both reached 0/3 laps. A 300 m section is 4.32% of Spa, starts with a fresh moving reset, and can end before a long drift or a missed braking decision accumulates. Random starts already expose training to different stations. The observed generalization gap supports testing longer episodes and expert recovery states. It cannot identify a causal contribution of horizon, speed diversity, reward or lookahead in isolation. [Measured rollout summary and geometry](../outputs/training/milestone7/diagnostics/plateau.json) · [Failure-site plots](../outputs/training/milestone7/diagnostics/plateau_sections.png).

### Optimization, value predictions and normalization

| TensorBoard at saved step | 606,208 | 1,003,520 |
| --- | ---: | ---: |
| Approximate KL | 0.00554 | 0.00427 |
| PPO clip fraction | 0.04863 | 0.01787 |
| Value loss | 251.20 | 4,393.74 |
| Explained variance | 0.9349 | 0.7335 |
| Mean Gaussian std | 0.2021 | 0.1916 |
| Logged negative entropy | 0.3642 | 0.4768 |

The approximate KL and clip fractions are consistent with bounded PPO updates. Exploration narrowed modestly from initial std 0.20. The archived actor's per-axis std was [0.217, 0.188] at 606k and [0.212, 0.171] at 1M, with zero entropy regularization in both. The logged entropy metric is negative distribution entropy, which increases as this narrow Gaussian tightens. Value loss varied substantially across recent rollouts. Explained variance describes sampled section targets.

Four CPU deterministic replays reproduced archived endpoints for seeds 2101 and 2103 within 1 mm. Full-lap terminal reward at 606k seed 2101 was −9,275.03, while its critic at the action before failure predicted −20.68 and the minimum unnormalized GAE advantage was −9,254.35. Seed 2103's terminal reward was −7,388.26 against a value prediction of −86.63. These counterfactual full-lap critic/advantage calculations expose a large target-scale shift from 300 m training. PPO normalizes advantages in each minibatch. That operation does not rescale critic targets and does not guarantee that the sparse terminal signal dominates a policy update in a useful way. At `gamma=0.999` and `lambda=0.98`, the discount horizon is approximately 50 s and the GAE trace horizon is 2.38 s.

The stored observation counts were 606,220 and 1,003,532. At 606k, `time_remaining` mean/std were 0.9663/0.0218 and `lap_progress` mean/std were 0.4594/0.2912. At 1M they were 0.9699/0.0200 and 0.4651/0.2926. The longer 606k seed 2101 attempt clipped time remaining at normalized −10 on 36.4% of decisions and reached a raw z score of −16.60. The shorter 1M seed 2101 attempt clipped it on 3.3% of decisions. In 606k seed 2103, heading cosine clipped on 18.4% of steps as the car lost heading. These are measurable distribution shifts. Geometry feature means and standard deviations for all 38 channels and every clipped fraction are in the JSON. The archived checkpoints and their frozen normalizers remain the reference. [Pure PPO TensorBoard](../outputs/training/ppo-spa-1m/tensorboard) · [Replayed value and normalization measurements](../outputs/training/milestone7/diagnostics/plateau.json).

### What the expert can observe

`spa-v1` encodes forward and lateral speed, yaw rate, actual steering, normalized lateral offset, heading-error sine and cosine, and two normalized CG clearances. Seven point samples encode horizontal curvature at 0, 15, 35, 70, 120, 180 and 260 m. Relative distance from each reset and remaining time supply two episode context fields. The final 20 fields sample grade, normal curvature, crossfall and signed left and right limits at 0, 30, 90 and 180 m. Default geometry loads without historical-bank sensitivity, so the crossfall channels are zero in these rollouts.

`SpaController` reads exact station, precise vehicle state, metric lateral offset and local surface derivatives at the car. Its steering feedforward interpolates three-dimensional centreline curvature at a speed-dependent 0.12 s offset. It constructs a whole-circuit speed profile on a roughly 2 m grid, with per-station force and cornering feasibility and forward/backward acceleration and braking passes. At every step it uses speed targets at the current station and 2 m ahead, plus local velocity, drag, grade and normal-load compensation. The network can infer much of this on fixed Spa from its local geometry fingerprint. Exact station, exact off-centre derivatives, the continuous road profile between sparse preview samples and the periodic planned target remain unavailable. For example, 5.5 m/s² braking from 50 to 14 m/s alone spans about 209 m before grade or grip adjustments. The 260 m outer curvature sample can carry some upstream information, while coarse spacing can miss short sequences. The failure traces do not isolate insufficient lookahead from poor use of the existing observations. Retain `spa-v1` for the first cloning and corrective comparisons, then test denser geometric preview only if repeatable failures indicate missing information. [Observation encoding](../formularl/driving_env.py) · [Expert implementation](../formularl/spa_controller.py).

## Task 17F | Reward and horizon

Legacy step reward is signed net station increment minus elapsed time. The failure debit adds episode distance, 25, all banked positive progress and unused horizon time. For a failed forward Spa lap with a 300 s horizon, the undiscounted score is always −7,273.56408. Each 300 m failure with net forward progress scores −625. When discounted, most of the late terminal clawback disappears. A zero-progress counterfactual gives −7,273.56 for immediate failure and −96.87 after 250 s of idle time at `gamma=0.999`. A stationary state is outside the simulator's driving domain. This calculation isolates the incentive algebra. The existing circle and representative probes showed the same discount mechanism and found that at `gamma=0.99` delayed failure sometimes outranked valid driving. Regenerating those probes produced the same SHA-256 as the archived JSON. [Original probe and discount analysis](training_report.md) · [Regenerated analytical probes](../outputs/training/milestone7/diagnostics/legacy_analytical_verification.json).

`progress-v1` awards `0.1 × signed station increment − 0.5 × elapsed seconds`, with −5 on task failure and +5 on valid lap or section completion. At zero progress, spending 50 ms costs 0.025, greater than the 0.005 discounted benefit of postponing a −5 failure by one step at `gamma=0.999`. A moving policy must exceed 5 m/s of station progress to earn positive running reward. Timeouts keep signed progress and receive no finish bonus. The reward rewards station progress, with neither a speed-only term nor a centreline term. The version uses the same actions, observations, track limits and physics. `legacy` is still the default for all archived configurations. Initial comparison keeps `gamma=0.999` to isolate reward changes from discount changes.

Every paired scripted Spa replay produced identical termination outcomes, step counts, progress and elapsed time. Discounted values use `gamma=0.999`.

| Scripted behavior | Progress | Time | Legacy discounted / total | `progress-v1` discounted / total |
| --- | ---: | ---: | ---: | ---: |
| Fast valid expert lap | 6,948.6 m | 200.6 s | 1,618.44 / 6,747.95 | 142.29 / 599.55 |
| Early off-track | 11.1 m | 0.9 s | −7,143.64 / −7,273.56 | −4.26 / −4.35 |
| Late off-track after 80% progress | 5,598.9 m | 163.1 s | 1,094.85 / −7,273.56 | 138.67 / 473.32 |
| Slow off-track after 80% time | 2,887.4 m | 241.2 s | 466.58 / −7,273.56 | 34.73 / 163.13 |
| Sustained slow driving, timeout | 3,593.6 m | 300.0 s | 549.15 / 3,293.62 | 34.96 / 209.36 |
| Brake to physical speed floor | 4.5 m | 0.4 s | −7,222.79 / −7,273.56 | −4.71 / −4.75 |
| Attempt stall, 8.05 m/s and full brake | 0.0 m | 0.01 s | −7,273.56 / −7,273.56 | −5.00 / −5.00 |
| Coast to brief time limit | 14.7 m | 1.0 s | 13.60 / 13.73 | 0.96 / 0.97 |
| Facing backward and crossing seam | −14.9 m | 1.0 s | −15.75 / −15.90 | −1.97 / −1.99 |

The revised stationary-delay counterfactual drops from −5.00 at 0 s to −24.87 at 250 s. A forward and backward cycle of prescribed poses repeated over the seam had −3.0 × 10⁻¹³ m net signed distance. Assigning 50 ms per pose yields `progress-v1` −8.20 discounted and −10.00 total. This seam check used geometry, alongside the physical backward-crossing test. The tests cover representative failure and completion behavior. A fast late crash still earns substantial reward for its earlier progress, especially in discounted full laps. Keep checkpoint selection based on completed laps and valid lap times.

| Expert probe from 2,510 m | Valid completion time | Legacy discounted / total | `progress-v1` discounted / total |
| --- | ---: | ---: | ---: |
| 300 m | 10.58 s | 256.89 / 289.42 | 25.92 / 29.71 |
| 600 m | 22.27 s | 468.14 / 577.73 | 42.83 / 53.86 |
| 1,200 m | 38.68 s | 780.69 / 1,161.31 | 69.60 / 105.65 |
| 2,500 m | 79.44 s | 1,185.67 / 2,420.55 | 103.67 / 215.27 |

The completion and failure terms in `progress-v1` stay fixed across those distances. At the 300 m finish, about 81% of the terminal signal remains after discounting. At the 2,500 m finish about 20% remains, and around 2% remains at a 200.6 s lap finish. A controlled horizon comparison can hold reward, initialization, discount and PPO settings fixed at 600 or 1,200 m before paying the runtime cost of full-lap training. Fit or warm up the critic on the new reward and horizon where the budget permits. [Full Spa probe results](../outputs/training/milestone7/diagnostics/reward_probes.json).

## Reproduction

Run from the nested repository and use new output paths when repeating the commands. The diagnostic replay and plots took 15.7 s, and the two-mode scripted reward probe took 99.5 s on the measured host.

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_spa_ppo_plateau --output outputs/training/milestone7/diagnostics-reproduction
.\.venv\Scripts\python.exe -m scripts.probe_spa_milestone7_reward --output outputs/training/milestone7/diagnostics-reproduction/reward_probes.json
.\.venv\Scripts\python.exe -m scripts.probe_training_reward --output outputs/training/milestone7/diagnostics-reproduction/legacy_analytical_verification.json
```
