# FormulaRL Milestone 10B racing-line and speed-profile experiment

The fixed-line 14 m/s² braking challenger completed all development cases and led the archived field at a 133.565741 s median and a 132.089553 s fastest lap. It is the development reference for plan-conditioned imitation design. Matched steering still blocks the challenger from qualification. The speed-local pace-280 profile remains the frozen, blocked verification candidate, and the fresh independent suite remains undriven.

## Frozen references

| Reference | Archived result | Role |
| --- | --- | --- |
| Conventional 280 expert | 153.890427 s development median, 10/10 laps and 4/4 sections | Matched conventional comparator |
| Corrected 220 actor | Passed its independent evaluation | Reliability fallback |
| Milestone 9 corrected 280, epoch 005 | 154.319116 s development median, 153.576803 s fastest development replay and 25/25 development checks. Independent result 10/10 laps and 5/6 sections, rejected. | Frozen actor comparison |

Milestone 10A regularization reduced the targeted high-frequency steering metric 41.74% in diagnostics. Both finalists failed the chicane gate and neither was promoted. The 10B recipe runs conventional experts and preserves those three historical references. [Expert benchmarks](milestone8_expert.md) · [Milestone 9 handover](milestone9_progress.md) · [Milestone 10A closeout](milestone10a_steering_stability.md)

## Geometry and optimization

- The line is a periodic, left-positive cubic B-spline offset over the original 6,948.564 m Spa station. The line's 3D position and derivatives use the frozen track's offset chart, including the XY station metric, grade and modeled crossfall. The cost uses signed in-surface curvature. Normal curvature is projected separately for axle support. The path length integrates the actual derivative of the lifted line.
- A rectangular horizontal planning envelope uses 1.0 m half-width and 2.8 m forward and rear reach from the CG as explicit engineering assumptions. The uncertainty allowance is 0.50 m on paired paint, 1.00 m on interpolation and transitions, and 1.50 m on nominal or disputed boundaries. Coefficient bounds intersect the asymmetric corridor over each spline basis function's dense support, with a further 0.15 m fitting reserve. The fixed-centerline comparison reports its uncertainty-margin residual separately and still requires positive physical footprint clearance.
- The default mesh uses approximately 10 m between knots, 2 m between speed nodes and their midpoints for optimization, and at most 0.50 m between dense audit samples. The audit checks the positive chart metric, CG and sampled footprint, center projection branch, local footprint projections, nonadjacent chord intersections and one-sided seam continuity. It compares fine and coarse length, curvature and traversal estimates. The footprint audit samples corners and side midpoints at each pose. Clearance between samples remains a numerical approximation. The provisional corridor and footprint assumptions define simulator feasibility. [Simulation geometry and evidence](spa_simulation_report.md)
- The first fit minimizes the integral of geodesic curvature squared, with a 10⁻⁵ weight on length and 10⁻⁷ weight on the station integral of squared offset. It uses bounded L-BFGS-B with a configurable iteration limit. A finite, certified fit can be exported at the iteration limit. If the proposed fit fails the dense checks, the planner tries smaller fractions of its displacement from the feasible seed and records the outcome.
- Minimum-time refinement starts from the certified curvature fit. It tries bounded spline perturbations around low-speed regions and resolves the full periodic speed profile for each trial. A trial replaces the incumbent only when estimated total traversal time improves and the finer geometry and force checks pass. The report retains accepted incumbent coefficients and the time and outcome of each trial. The trial budget bounds the search and provides no global optimality guarantee.

## Speed profile and controller

The profile uses the conventional 280 settings for all arms, including the 77.78 m/s ceiling and 0.82 tyre-capacity fraction. The force envelope includes tangent-frame gravity, lateral and normal curvature, closed-DRS drag and downforce, rolling resistance, rear-drive power and force caps, brake split, load-sensitive axle ellipses and approximate longitudinal load transfer. Steady yaw balance apportions lateral force. The cyclic solver restricts cornering speeds to the feasible range connected to the lower supported speeds, then propagates acceleration and braking bounds over 3D path distance in squared speed. It samples both ends and the midpoint of each segment, checks the achieved acceleration at higher resolution including both sides of segment boundaries, and reports any small uniform speed reserve required to certify the profile. The planner uses no new dependencies.

The force checks are quasi-steady and omit transient slip, steering dynamics and track-following deviations. The exported fine samples feed the opt-in controller's lateral and course targets, curvature preview, and speed feedforward. The controller acts through the normal steering actuator and nonlinear vehicle dynamics. The fixed-reference arm follows zero offset with the same opt-in sampling and tracking code as the derived-line arms. The historical conventional controller keeps its default path and profile. Phase and section timing still use forward progress on the frozen Spa station. Offline times apply to the target-speed trajectory, while measured times include the actual reset, transient tracking and vehicle response.

## Smoke evidence

The runner completed a bounded run with 12 curvature iterations and one minimum-time trial. The curvature solver hit its iteration cap and the iterate passed all 13,900-sample geometry and force checks. The time trial improved predicted full-lap time by 0.202 s from that incumbent. The optimized lines had positive minimum footprint margin residuals of 0.131 m and 0.149 m. The reference line had 0.948 m minimum physical footprint clearance and a −0.201 m uncertainty-margin residual. The geometry report records full curvature quantiles, curvature variation, support, intersections and seam residuals. [Optimization report and plan artifacts](../outputs/training/experiments/m10b-racing-line-smoke/plans/optimization-report.json)

| Arm | 3D path length (m) | Peak absolute in-surface curvature (m⁻¹) | Estimated flying lap (s) | Estimated chicane section (s) | Driven chicane section (s) | Measured delta vs A (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Conventional 280 | — | — | — | — | 23.858 | — |
| B · Reference + optimized profile | 6,956.066 | 0.05847 | 152.508 | 23.367 | 23.417 | −0.442 |
| C · Minimum curvature | 6,940.532 | 0.04765 | 143.413 | 21.717 | 21.884 | −1.974 |
| D · Bounded minimum time | 6,940.272 | 0.05159 | 143.211 | 21.758 | 21.930 | −1.929 |

The same archived chicane reset, seed 914140016, carried each arm across the seam on a completed 850 m section. Minimum measured CG clearance was 2.33 m or more in all four traces. The three opt-in controllers tracked within 0.120 m RMS on this section. The full-lap estimate favored D while the actual chicane section favored C. Section-wide 2 Hz high-pass applied-steering RMS was 0.338, 0.310, 1.137 and 1.154 mrad for A through D. In the 1.05 shared seconds of matched 55–65 m/s straights, C and D were about 0.592 mrad versus A's 0.407 mrad. The derived-line runs also increased high-frequency yaw in matched low-speed corners. This smoke run supports the section pace result and leaves steering stability an open acceptance criterion. [Smoke evaluation report](../outputs/training/experiments/m10b-racing-line-smoke/experiment-report.json) · [Section steering and yaw report](../outputs/training/experiments/m10b-racing-line-smoke/driving-quality-section.json)

## Manual experiment

From the nested checkout, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiment configs/experiments/spa_milestone10b_racing_line.toml
```

The recipe fits and audits B, C and D once, then evaluates all four arms on 10 development laps and 16 sections each. The sections include the four original development sections, ten recovery resets, the braking reset and the chicane reset. All arms use the same physical starts and shared 300 s runner horizon. For the historical 60 s braking and recovery checks, require completion within 60 s when reviewing the reported times. The braking reset has a distinct replay seed because the development protocol already uses seed 3102. The consumed chicane reset is a development regression. [Matched protocol](../configs/training/spa_milestone10b_development.toml) · [Experiment recipe](../configs/experiments/spa_milestone10b_racing_line.toml)

Use the approved budgets in `configs/spa_milestone10b_planner.toml` or change the curvature iteration and time-trial counts before a new run. An accepted feasible incumbent is always the last exported time-search plan, including when the bounded search retains the curvature plan. The runner verifies fingerprints and reuses completed artifacts with the same inputs and sources. Use a fresh `--output-dir` to preserve an earlier run if you change settings.

| Under `outputs/training/experiments/m10b-racing-line/` | Contents |
| --- | --- |
| `plans/optimization-report.json` | Solver status, dense checks, candidate estimates, time-trial outcomes and accepted coefficients |
| `plans/{reference,minimum-curvature,minimum-time}/` | `plan.npz`, hashed manifest and dense `trajectory.csv` |
| `{conventional,reference-profile,minimum-curvature,minimum-time}/` | Per-reset completion, times, speed, CG clearance, loads, utilization, line errors, physics and projection diagnostics, plus replay CSVs |
| `quality/driving-quality.json` | Matched full-lap steering and yaw by road class, speed band and station coverage |
| `experiment-report.json` | Paired pace and every paired reset outcome |

Use the full matrix to compare B against A for the fixed-line profile change, C against B for the minimum-curvature line, and D against C for the bounded time search. For development acceptance, require all matched completions, no invalid projections or physics failures, audited margins on the optimized line and at least 0.50 s paired median gain versus A. Review steering and yaw RMS in matched high-speed straight cells and elsewhere, including the chicane. As a starting tolerance, flag increases above 10% wherever at least 90% of baseline band exposure is shared, and report lower overlap as inconclusive. The smoke increase in the chicane is already a reason to scrutinize tracking. The sub-150 s target applies to measured laps. Fresh independent qualification and any learning experiment follow only after a candidate is frozen.

Focused validation passed 17 existing-file tests, including the periodic basis, offset geometry, crossing detection and cyclic pass through the seam. The recipe dry run verified its inputs. The final bounded smoke exercised planning, artifact loading, all four chicane evaluations and paired reporting. [Milestone 10B design](milestone10b_racing_line_plan.md)

## Full manual experiment

| Arm | Predicted flying lap (s) | Measured median lap (s) | Paired median delta vs conventional (s) | Laps | Sections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conventional 280 | — | 153.890427 | — | 10/10 | 16/16 |
| Reference profile | 152.507556 | 153.922565 | +0.055482 | 10/10 | 16/16 |
| Minimum curvature | 140.429619 | 142.125540 | −11.965326 | 10/10 | 15/16 |
| Minimum time | 140.361129 | 142.065769 | −12.039933 | 10/10 | 15/16 |

Minimum time beat the conventional expert on all ten paired laps and logged the fastest lap at **141.396673 s** (seed 2103). Its additional paired gain over minimum curvature was 0.066063 s, and the two controllers had the same failure and chicane outcomes. The measured median exceeded the flying estimate by 1.415 s for reference-profile, 1.696 s for minimum-curvature and 1.705 s for minimum-time. The measured runs include the reset, steering and throttle transients and tracking deviations. All four arms recorded zero invalid projections. Both optimized arms completed the chicane in 22.258 s versus 23.858 s for the conventional arm. [Full evaluation and paired comparisons](../outputs/training/experiments/m10b-racing-line/experiment-report.json)

| Geometry or completed-lap measurement | Reference profile | Minimum curvature | Minimum time |
| --- | ---: | ---: | ---: |
| 3D planned path length (m) | 6,956.066 | 6,929.611 | 6,929.199 |
| Peak absolute planned curvature (m⁻¹) | 0.05847 | 0.04627 | 0.04627 |
| Minimum planned footprint clearance (m) | 0.948 | 0.897 | 0.856 |
| Minimum planned residual after uncertainty margin (m) | −0.201 | +0.096 | +0.096 |
| Lowest measured CG clearance across laps (m) | 1.854 | 1.857 | 1.821 |
| Median of lap RMS tracking errors (m) | 0.072 | 0.064 | 0.064 |
| Worst measured lateral tracking error (m) | 0.689 | 2.751 | 2.751 |

The full curvature fit reached its 100-iteration limit and the resulting trajectory passed the 13,900-sample footprint, branch and seam checks. The time search reduced the estimate by 0.068 s. Both optimized plans passed the offline axle-force audit, with planned peak front/rear utilization of 0.817/0.819 and 0.818/0.819. Runtime loads exceed the quasi-steady estimate during some corrections. At the completed-lap p95, front/rear utilization was 0.744/0.824 for the conventional expert and 0.751/0.816 for minimum time. Minimum time still reached rear utilization 1.00 on a completed lap. Offline footprint and runtime CG clearances answer different questions. [Numerical audit](../outputs/training/experiments/m10b-racing-line/plans/optimization-report.json) · [Minimum-time evaluation and replay index](../outputs/training/experiments/m10b-racing-line/minimum-time/evaluation.json)

Minimum-time pooled full-lap high-pass steering was 0.962 mrad versus 0.489 mrad conventional. High-pass yaw RMS was 0.00657 versus 0.00506 rad/s. In matched 65+ m/s straights, minimum time had 0.856 versus 0.909 mrad steering and 0.0068 versus 0.0098 rad/s yaw with 95.5% reference coverage. At 55–65 m/s the matched steering was 0.537 versus 0.345 mrad with 69.6% coverage. In matched corners below 40 m/s it was 1.043 versus 0.310 mrad at 76.4% coverage. The most significant fast hotspots for minimum time were in curves around 6,100 m and 1,000 m, reaching 1.513 and 1.394 mrad in the 55–65 m/s band. Road classification follows the frozen centerline and the optimized policy moves time between speed bands. The smoother fastest straights coexist with rougher control in corners and transitions. [Full driving-quality report](../outputs/training/experiments/m10b-racing-line/quality/driving-quality.json)

## Seed 5174 and traction-reserve candidate

Both failed trajectories match in the sampled control and vehicle states through the exit. They start at station 2,340 m at 28.0 m/s on the centerline with zero lateral speed and yaw. The racing plan is 1.11 m left, its heading is 0.092 rad to the right of the actual heading, and its target is 45.24 m/s. The first command requests 0.644 normalized throttle and −0.176 normalized steer. The rear first reaches full utilization at 0.25 s with speed 30.17 m/s, target 43.27 m/s, throttle 0.657 and front utilization 0.714. The fixed-reference profile starts with a 39.27 m/s target, its steering demand is lower during acquisition, and it completes the section. The optimized controller's speed is below its planned target throughout the onset. The issue is trying to acquire a curved, offset trajectory and accelerate toward its steady-state speed at the same time.

After rear saturation, lateral speed and yaw grow while the steering begins to countersteer. At 0.94 s and 2,370.24 m the last accepted state still has about 34.93 m/s total speed, of which only 9.53 m/s is forward. Lateral speed is +33.60 m/s, yaw is −5.97 rad/s, both axles have support, projection status is `ok`, and the minimum CG clearance is 4.26 m. The next physics attempt reports `unsupported_low_speed` as rotation drives the forward component outside the model domain. Rear saturation precedes the large state departure and the terminal countersteering. The archived replay supports a transient combined-grip mechanism, while the independent contributions of speed error, line acquisition and steering gains remain unmeasured. [Failed optimized replay](../outputs/training/experiments/m10b-racing-line/minimum-time/seed_5174.csv) · [Fixed-reference replay](../outputs/training/experiments/m10b-racing-line/reference-profile/seed_5174.csv)

The opt-in `--spa-traction-reserve` caps positive drive force on the frozen racing plan using the rear tyre ellipse and the plan's existing 0.82 grip fraction. It budgets for the larger of measured rear slip demand and approximate lateral acceleration implied by applied or requested steering, including lateral gravity. Rear capacity is evaluated at the load estimate before drive-force load transfer. This is a conservative propulsion limit. Steering feedback, brake requests, target speeds, observation schema and the default controller paths keep their existing behavior.

On the same reset, the guard reduced the first pedal request from 0.644 to 0.317 with the same first steering request. At 0.25 s rear utilization was 0.663 and at 0.60 s lateral speed was 0.60 m/s, versus 5.73 m/s on the failed run. The guarded controller completed the section in 20.737090 s with peak rear utilization 0.824 and zero invalid projections. A bounded runner smoke passed 5/5 acquisition checks, including three adjacent perturbations and the chicane. Two perturbed starts still reached approximately full rear utilization, with CG clearance as low as 0.369 m. This clearance is a CG measurement and supplies no executed footprint guarantee. On one full-lap spot check, the guarded seed 2103 completed in 142.303580 s, +0.906907 s versus the same archived optimized lap. These results establish a local fix and a measurable pace cost. They leave the full reliability and steering comparison open. [Acquisition smoke and paired spot-check replay](../outputs/training/experiments/m10b-expert-gate-smoke/experiment-report.json) · [Guarded lap and exact reset](../outputs/training/experiments/m10b-expert-gate-smoke/spot-check/evaluation.json)

## Staged qualification

From the nested checkout, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiment configs/experiments/spa_milestone10b_expert_gate.toml
```

The recipe reuses the saved minimum-time plan. It screens the five acquisition and chicane cases at a 60 s horizon before running the 10-lap, 16-section development matrix. Both gates require full completion and zero invalid projections. The development median must be at most 143.0 s and the paired median loss versus the archived minimum-time controller must be at most 1.0 s. The pace threshold allows a bounded cost for the additional grip reserve. After the development gate, the quality step compares the guarded controller with both the conventional and archived minimum-time controllers. Review matched 55–65 and 65+ m/s steering and yaw, corner and transition regressions, overlap, clearance and saturation. Apply the existing 10% deterioration review threshold where reference overlap is at least 90%. The original braking and recovery cases retain their historical 60 s expectation even in the 300 s combined matrix. Results go to `outputs/training/experiments/m10b-expert-gate/`. [Staged recipe](../configs/experiments/spa_milestone10b_expert_gate.toml)

The fresh independent recipe is pre-registered for that exact plan, controller source, vehicle and settings. It requires the complete development report from the staged recipe. Review the development quality, historical horizons and clearance before invoking it with the same runner. The protocol is separate from all consumed suites. It prescribes ten full laps in eight station octiles and on both sides of the seam, plus six sections covering Eau Rouge, Kemmel, Les Combes, Bruxelles, the fast sweep and the chicane. The draws use a uint32 LCG seeded at 10260413, updated by `state = (1664525 * state + 1013904223) mod 2³²`, in station, speed, offset and heading order. The octile starts exclude the 35 m at either end of each octile and use 13.5–21.5 m/s, offsets within ±0.65 m and headings within ±0.035 rad. The seam starts use opposing offsets and headings at 15–21 m/s. Section offsets and headings draw from ±0.4 m and ±0.026 rad. All 16 resets passed reset-only checks and neither expert drove the reserved starts.

The stage requires 10/10 laps, 6/6 sections, zero invalid projections, a median at most 143.0 s, and at least 0.50 s paired median gain versus a conventional 280 driven on those same fresh starts. Archive the result at `outputs/training/experiments/m10b-expert-independent-v1/` and mark the suite consumed once driven. [Fresh protocol](../configs/training/spa_milestone10b_independent.toml) · [Independent recipe](../configs/experiments/spa_milestone10b_expert_independent.toml)

## Demonstration readiness

Once an optimized expert qualifies, pass the frozen plan and traction-reserve setting into each demonstration worker's `SpaController` and fingerprint both in the collection manifest. The existing collector caches centerline controllers by speed ceiling and records the exact pre-action environment observation and expert action. For an optimized-plan dataset, bind each rollout to its compatible plan and expert settings. Collect recovery starts and nominal laps with episode-level splits, and keep the independent qualification seeds out of collection and tuning.

`spa-v1` provides velocity, yaw, steering angle, centerline-relative pose and sampled centerline curvature and surface. Those channels help represent transient grip demand. They omit the derived line, its course and the desired speed. Relative episode progress restarts at each reset and the current imitation fit masks it. A network might infer phase from local road shape for one fixed plan, but different starts can present similar centerline observations with different optimized targets. Before scaling an expert clone, audit those ambiguities in a small frozen dataset and consider a versioned plan-conditioned observation with current line-relative offset and heading plus local and preview target speeds and plan curvature. The plan lookup must be available at inference from the same projected station and plan fingerprint. Keep `spa-v1` checkpoints and datasets evaluable. The mechanical gate comes before collection and neural-network training. [Observation fields](../formularl/driving_env.py) · [Demonstration collector](../scripts/generate_demonstrations.py) · [Imitation masking](../formularl/imitation.py)

The qualification follow-up passed 18 focused tests and both recipe dry runs. The runner exercised the five screening sections in its smoke recipe, and the separate spot check covered one lap and the two exact sections. The subsequent manual guarded development matrix completed and was rejected on pace. The reserved suite remains undriven.

## Longitudinal follow-up

The original traction-reserve controller is the **development-reliable optimized baseline**. It passed 5/5 screening cases, 10/10 laps and 16/16 development sections with zero invalid projections. The median was **143.181389 s**, the fastest lap was **142.303580 s**, seed 2103, and the paired median regression against the original minimum-time controller was **+1.056094 s**. All ten paired laps were slower by 0.907–1.264 s. The gate rejected it on both unchanged thresholds (143.0 s median and +1.0 s paired delta). [Guarded experiment report](../outputs/training/experiments/m10b-expert-gate/experiment-report.json)

### Where the reserve costs time

Station-split deltas use first passage of fixed station boundaries on each matched lap, adjusted for each reset and the interpolated finish. Positive values are guarded minus original minimum time. They localize the measured loss and do not assign all downstream loss to the decision at the same station. The median sector deltas need not sum to the paired median lap delta.

| Station interval (m) | Paired median added time (s) |
| --- | ---: |
| 0–320, La Source approach and braking | 0.005 |
| 1,250–2,050, Kemmel approach and straight | 0.013 |
| 2,350–3,100 | 0.136 |
| 3,100–3,800 | 0.078 |
| 3,800–4,600 | 0.197 |
| 4,600–5,500 | 0.374 |

Across the ten guarded laps, reconstruction reproduced every archived action. The reserve reduced the pedal actually sent to the environment at **4,962 of 28,692 decisions (17.29%)**, or **23.21%** of positive drive requests. The median reduction where active was 0.131 normalized throttle. There were 292 effective interventions among 6,185 stable straight decisions and **zero among 3,839 stable straight decisions above 55 m/s**. Here, stable uses the existing ±25 m centerline curvature envelope (≤0.001 m⁻¹), applied steering magnitude below 0.015 rad, and next-step rear utilization below 0.90. Stable lower-speed cases can still trigger the conservative reserve. These traces provide no evidence that the reserve caused the low steady pedal across the line or limited the car at its Kemmel plateau. [Reconstructed interventions and station splits](../outputs/training/experiments/m10b-longitudinal-smoke/archived-longitudinal/longitudinal.json)

High-frequency steering persists. Pooled 2 Hz steering RMS changed from 0.962 to 0.937 mrad with the reserve and yaw RMS from 0.00657 to 0.00641 rad/s. On matched straights the 55–65 m/s steering RMS was 0.529 to 0.530 mrad with 97.9% reference coverage, and 65+ was 0.806 to 0.815 mrad with 99.3% coverage. Full-lap brake p95 deceleration was 12.15 m/s² in both runs. The cap reduced propulsion in some corrections while preserving the previous steering and brake laws. [Archive-only driving-quality comparison](../outputs/training/experiments/m10b-longitudinal-smoke/archived-driving-quality.json)

### Seed 2103 across the seam and into La Source

The unguarded minimum-time replay carries about 30–35% throttle from 6,900 m across the seam, then reaches 92.1% around 190.6 m before requesting brake at 196.5 m. The guarded replay shows the same sequence. In the archived profile, squared speed is interpolated on the periodic station grid and the longitudinal feedforward takes the difference between the current target and the target 2 m ahead, scaled by the actual station rate. The speed feedback is 1.6 times the difference between target and actual tangential speed. The steering preview of 0.12 s is separate from longitudinal feedforward.

| Unguarded seed 2103, pre-action station (m) | Actual / target (m/s) | Feedforward / feedback (m/s²) | Applied throttle / brake | Engine force available (kN) |
| --- | ---: | ---: | ---: | ---: |
| 6,900.0 | 36.620 / 36.629 | +3.191 / +0.015 | 0.303 / 0 | 13.00 |
| 1.7 | 40.784 / 40.792 | +3.193 / +0.013 | 0.322 / 0 | 13.00 |
| 176.4 | 56.063 / 56.106 | +7.706 / +0.069 | 0.849 / 0 | 10.70 |
| 196.5 | 58.625 / 58.530 | −12.038 / −0.151 | 0 / 0.223 | 10.23 |
| 1,901.4 | 77.778 / 77.778 | 0 / ≈0 | 0.694 / 0 | 7.71 |

The original seam profile is continuous at about 146.4 km/h and roughly +3.20 m/s² on both sides. The controller tracks that shallow ramp within about 0.01 m/s, and the rise in throttle tracks the plan's increasing acceleration demand and the change to power-limited engine force. At Kemmel's 280 km/h plateau, about 69% throttle holds the imposed target against the local drag, rolling resistance and grade. The data support changing the speed envelope. They provide no compelling reason to change longitudinal feedback gains, the 2 m feedforward or the periodic interpolation. [Original seed 2103](../outputs/training/experiments/m10b-racing-line/minimum-time/seed_2103.csv) · [Guarded seed 2103](../outputs/training/experiments/m10b-expert-gate/development/seed_2103.csv)

### Speed-local reprofiling and numerical limits

The historical cyclic planner takes a running minimum of available acceleration from the planning floor to the current speed grid point. A low-speed axle limit can therefore constrain a faster car even when aero and the current combined-force envelope permit more acceleration. Its conservative lookup can also let a zero-acceleration row at the top of the interval suppress acceleration below it. The opt-in fixed-line reprofile computes feasible edge propagation using the current endpoint speeds and the intervening grid knots. Each propagation checks endpoints and midpoint of the physical edge and solves the local speed-dependent reachability bound. As available drive approaches zero near a terminal-speed cap, the bound allows earlier acceleration to taper toward zero. It still uses conservative holding-speed caps from the connected feasible band and a finer-grid force audit. This can leave speed unused where carrying momentum above local sustainable speed would be feasible.

The conventional controller has a 50 m/s default profile ceiling. The 280 expert settings override it to 77.7778 m/s, and the controller checks the requested setting against the frozen plan manifest. The solver also keeps its 100 m/s (360 km/h) numerical search bound and 10.5 m/s planning floor. The vehicle model retains its separate supported dynamics floor. The existing 9/12 m/s² drive/brake caps, 18 m/s² lateral cap, 0.82 tyre fraction, minimum axle support, 600 kW calibrated power, force limit, aero, braking constraints, rear traction reserve and closed DRS are preserved. **Unpaced** omits the imposed pace ceiling in the profile solve and uses the existing 100 m/s search bound. A flat-road full-drive equilibrium with the calibrated closed-DRS model is about 324.80 km/h. The Spa line's shorter usable straights, grade, braking and combined-grip demands yield lower speeds in the smoke run.

The new solver is opt-in through fixed-line reprofiling. The historical optimizer and controller commands stay available with their existing behavior. All three profiles retain the same minimum-time spline and the same pedal controller. Each writes its own certified plan and matching expert settings. The 300 km/h and unpaced profiles needed a 0.998 speed reserve to pass the dense check. [Fixed-line optimization report](../outputs/training/experiments/m10b-longitudinal-smoke/profiles/optimization-report.json)

| Arm | Pace ceiling | Audited flying estimate (s) | Max planned speed (km/h) | Kemmel/braking smoke peak (km/h) |
| --- | ---: | ---: | ---: | ---: |
| A · Archived guarded baseline | 280 | 140.361 | 280.00 | — |
| B · Speed-local profile | 280 | 129.450 | 280.00 | 280.00 |
| C · Speed-local profile | 300 | 128.839 | 299.40 | 299.34 |
| D · Speed-local profile | Unpaced | 128.708 | 312.89 | 306.16 |

All three new profiles passed the seven-section screen with zero invalid projections and no terminal physics failure. The seven cases combine the earlier acquisition and chicane checks with a Kemmel-to-braking reset and a start-finish-seam-to-La-Source braking reset. The unpaced seed 2103 spot lap completed in **132.906559 s** (9.397021 s faster than A on the same seed), peaked at **312.37 km/h**, and recorded 1.813 m minimum CG clearance with zero invalid projections. This is one lap. Mean pace, completion and steering across the full matrix still need verification. [Smoke screen and unpaced lap](../outputs/training/experiments/m10b-longitudinal-smoke/screen/experiment-report.json) · [Unpaced lap replay and telemetry](../outputs/training/experiments/m10b-longitudinal-smoke/unpaced-lap/evaluation.json)

### Controlled manual comparison

From the nested checkout:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiment configs/experiments/spa_milestone10b_longitudinal.toml
```

The experiment reuses A's archived evaluation and reads the archived unguarded minimum-time evaluation as the unchanged pace-gate reference. It generates B–D from the same spline, screens each for 7/7 completions and zero invalid projections, and runs the 10-lap/16-section matrix only for arms that pass. The development gates remain a median at most 143.0 s and a paired delta at most +1.0 s versus the unguarded minimum-time reference, with all completions and zero invalid projections. B versus A isolates the change to profile propagation. C and D versus B isolate raising and removing the pace ceiling under the same solver and tracking law. The per-arm report records rejection or skipped steps. The workflow can finish with rejected arms. The longitudinal and quality reports still include available completed evaluations, including pace rejections, for comparison.

Results go to `outputs/training/experiments/m10b-longitudinal/`. `profiles/optimization-report.json` records the certified profiles, each arm has evaluation JSON and replay CSVs, `longitudinal/longitudinal.json` records reserve interventions, throttle, braking, speed error and paired station times, and `quality/driving-quality.json` records matched steering and yaw. Review the historical 60 s recovery expectations, boundary margins, low-speed excursions and steering overlap before freezing a candidate. The original qualification artifacts are unchanged. The reserved suite remains undriven until a candidate is selected and frozen. [Experiment recipe](../configs/experiments/spa_milestone10b_longitudinal.toml)

## Completed longitudinal comparison

| Arm | Median lap (s) | Fastest lap (s) | Peak speed (km/h) | Paired median delta vs guarded A (s) | Paired median delta vs original unguarded minimum time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Guarded archive | 143.181389 | 142.303580 | 280.062 | — | +1.056094 |
| B · Pace-280 | 135.061283 | 133.615016 | 280.001 | −8.699137 | −7.595314 |
| C · Pace-300 | 134.450601 | 132.993599 | 299.394 | −9.221297 | −8.107113 |
| D · Unpaced | 134.372347 | 132.906559 | 312.386 | −9.254015 | −8.182149 |

Each revised profile passed 7/7 screening sections, 10/10 development laps and 16/16 development sections, with zero invalid projections and no terminal physics failure. The slowest of the original recovery and braking cases took 28.454 s across the three arms, inside the original 60 s horizon. The guarded archive remains the development-reliable comparison, and its archived qualification status remains rejected.

B and A used the same 280 km/h ceiling, line, controller and reserve. The speed-local acceleration planning contributed **8.699137 s** of paired improvement against A. Raising the ceiling to 300 km/h gained **0.604195 s** against B on all ten pairs. Removing it gained **0.685326 s** against B on all ten pairs and **0.079841 s** against C on nine. The recorded actor medians for C and D differ by 0.078254 s. About 94% of the A-to-D paired gain was already present at 280 km/h, using magnitudes rather than adding medians across comparisons. Station splits put B's major gains around 6,600 m through 800 m. Compared with B, D gained 0.427 s on 1,250–2,050 m and 0.216 s on 5,500–6,200 m at the paired sector medians. [Experiment report](../outputs/training/experiments/m10b-longitudinal/experiment-report.json) · [Paired station times and control metrics](../outputs/training/experiments/m10b-longitudinal/longitudinal/longitudinal.json)

### Grip, tracking and braking

| Measurement | Pace-280 | Pace-300 | Unpaced |
| --- | ---: | ---: | ---: |
| Median lap average forward speed (km/h) | 184.65 | 185.49 | 185.59 |
| Full-throttle share of full-lap time | 14.58% | 21.26% | 25.30% |
| Mean throttle across all full-lap time | 45.68% | 47.21% | 47.42% |
| Reserve interventions / positive drive requests | 42.31% | 43.23% | 43.25% |
| Front / rear utilization p95 | 0.757 / 0.779 | 0.757 / 0.777 | 0.755 / 0.776 |
| Peak front / rear utilization in development | 0.949 / 0.858 | 0.949 / 0.856 | 0.949 / 0.856 |
| Minimum CG clearance in development (m) | 1.810 | 1.811 | 1.812 |
| Median lap RMS line tracking error (m) | 0.066 | 0.067 | 0.068 |
| Braking p95 absolute yaw (rad/s) | 0.566 | 0.557 | 0.557 |
| Braking p95 deceleration (m/s²) | 12.103 | 12.031 | 12.029 |
| Direct drive–brake reversals across ten laps | 405 | 488 | 456 |

The reserve intervened on about 30% of all lap decisions in each revised arm versus 17.29% on A. It intervened on zero of 4,209/4,127/4,105 stable straight decisions above 55 m/s. The revised solver asks for more drive and reaches full throttle more often. Throttle fractions measure commanded effort, and the archive lacks a fuel or energy-efficiency measurement for these runs. The higher ceilings have similar utilization and braking margins. Pace-300 shows no material grip or clearance advantage over unpaced. All three share the same 0.856 m minimum audited planned footprint clearance and +0.096 m uncertainty-margin residual. The screen's worst transient minimum was 0.369 m CG clearance and its rear utilization approached 1.00 in all three arms. Runtime CG clearance provides a different measure from the planned footprint audit. [Optimization and audits](../outputs/training/experiments/m10b-longitudinal/profiles/optimization-report.json) · [Longitudinal telemetry](../outputs/training/experiments/m10b-longitudinal/longitudinal/longitudinal.json) · [Full-lap quality](../outputs/training/experiments/m10b-longitudinal/quality/driving-quality.json)

### Flying estimate versus closed-loop laps

| Arm | Predicted flying lap (s) | Median measured excess (s) | Median excess in first 500 m (s) | Median excess after first 500 m (s) | Speed tracking RMS after first 500 m, median per lap (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pace-280 | 129.450 | 5.611 | 2.653 | 2.945 | 1.676 |
| Pace-300 | 128.839 | 5.612 | 2.644 | 2.951 | 1.643 |
| Unpaced | 128.708 | 5.664 | 2.643 | 3.002 | 1.655 |

The split compares time to cover the same station distances, from the same spawn station and with the recorded finish time. Segment medians are computed independently. Actual resets started at 13.53–16.00 m/s, while the flying target at those stations ranged from roughly 35.5 to 83.5 m/s across the three profiles. About 2.6 s of the median excess appears in the first 500 m, where median per-lap speed error was about 19.4–19.5 m/s RMS. The rest accumulated after launch while following the line under the nonlinear simulator and the rear reserve. The cap, actual cornering state and differences between the quasi-steady force envelope and feedback tracking can all contribute. The archives do not isolate their individual seconds. Maximum observed speed was within 0.51 km/h of the corresponding plan peak in every arm. [Pace-280 evaluation and replays](../outputs/training/experiments/m10b-longitudinal/pace-280-development/evaluation.json) · [Pace-300 evaluation and replays](../outputs/training/experiments/m10b-longitudinal/pace-300-development/evaluation.json) · [Unpaced evaluation and replays](../outputs/training/experiments/m10b-longitudinal/unpaced-development/evaluation.json)

### Steering decision and freeze

| Comparison | Shared 55–65 m/s straight time | Shared 65+ m/s straight time | 65+ straight high-pass steering change | 65+ straight high-pass yaw change |
| --- | ---: | ---: | ---: | ---: |
| Pace-280 vs guarded A | 43.6% | 97.4% | +0.40% | +0.60% |
| Pace-300 vs guarded A | 44.2% | 94.6% | +12.41% | +10.56% |
| Unpaced vs guarded A | 43.7% | 93.7% | +15.58% | +13.15% |
| Unpaced vs pace-300 | 98.2% | 98.7% | +2.37% | +1.87% |

All ten seeds matched. The comparison weights common seed, 100 m station, road and speed cells by shared time. At 700–800 m, the common 55–65 m/s straight exposure versus A fell from 10.0 s to zero in all three arms as they moved to a different band. Their comparison with each other is much better supported: unpaced shares 157.8 s of 65+ m/s straight time across 200 cells with pace-300, retaining 7.5 of 7.6 s in the 700–800 m hotspot. At 6,500–6,600 m the corresponding shared fastest-straight exposure is 1.45 of 1.50 s, too brief for a standalone stability conclusion. The speed bands and road classes still use the frozen track's centerline classification; the same station can have a different effective turn on the racing line.

**No candidate clears every development criterion.** The 10% deterioration review threshold with at least 90% reference coverage flags pace-300 and unpaced on the fastest straights against A. Against the conventional 280, pace-280 is within the reviewed threshold on 65+ m/s straights (−3.87% steering RMS, −29.28% yaw at 97.0% overlap), but has +28.34% steering RMS in 65+ corners at 91.6% overlap and +40.16% in 65+ transitions at 94.5% overlap. All three lack enough reference overlap to clear the 55–65 straight comparison. Unpaced has the best pace, and pace-300 does not offer a material grip advantage over it. Pace-280 offers the best-supported high-speed straight behavior and is frozen as the **verification candidate**, with the covered corner and transition regressions still blocking promotion. The guarded optimized and conventional baselines retain their existing roles. [Guarded comparison](../outputs/training/experiments/m10b-longitudinal/quality/driving-quality.json) · [Conventional archive comparison](../outputs/training/experiments/m10b-longitudinal-closeout/conventional-driving-quality.json)

The frozen record pins the pace-280 plan SHA-256 `c14ba36afc7aedfd027587812d49aa0688f40b98f1f744f75864d4ce233a112e`, its expert settings and manifest, the source spline, the traction reserve, the calibrated vehicle and road identities and the archived development evidence. It sets selection status to `blocked`. The independent recipe uses the original 16-case protocol and pairs this artifact with the conventional 280 on every reset. Its gates remain 10/10 laps, 6/6 sections, zero invalid projections, a median at most 143.0 s and a gain of at least 0.50 s versus conventional. The recipe checks the development readiness record before starting either expert. The reserved protocol hash is unchanged and none of its seeds appears in the 179 existing evaluation reports reviewed or in another training protocol. [Freeze record](../configs/experiments/spa_milestone10b_selection.json) · [Prepared independent recipe](../configs/experiments/spa_milestone10b_selected_independent.toml)

The prepared command is:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiment configs/experiments/spa_milestone10b_selected_independent.toml
```

In the current blocked state the command stops before either expert drives. Archive review and validation used existing traces. The steering regressions and coverage gaps have to be resolved before clearing the readiness record or driving the reserved suite.

## Braking efficiency and final controller stability check

The fastest unpaced lap (seed 2103, 132.906559 s) used a median brake pedal of **19.3%** and peaked at **28.92%** across 810 braking decisions above 3% pedal. Reconstructing the archived unpaced actions from their pre-action states reproduced the stored actions exactly. The force analysis applies the next CSV row's pedal to that state and evaluates the calibrated bicycle model without advancing it. The pedal directly requests a fraction of 30 kN at a fixed 58:42 front/rear split. There is no separate brake lag or slew limit. The peak request at station 2,943.5 m was **8.675 kN**, all delivered at the wheels (5.031 kN front, 3.643 kN rear), at about 72% combined utilization on each axle. Across braking decisions, measured tangential deceleration was **11.49 m/s² median**, **12.03 m/s² p95**, and **12.12 m/s² maximum**. The audited plan plateau is 11.93 m/s² and the controller acceleration request clips at 12 m/s² in this archive. At the Kemmel onset, the pedal rose from 7.4% to 12.0% over 0.25 s and reached 20.2% near mid-event as speed and aero drag fell. Peak pedal and peak net deceleration occur at different stations. [Fastest lap telemetry](../outputs/training/experiments/m10b-longitudinal/unpaced-development/seed_2103.csv) · [Archived longitudinal report](../outputs/training/experiments/m10b-longitudinal/longitudinal/longitudinal.json)

Median front and rear pure-longitudinal peak capacities during braking were **11.55 and 11.84 kN**, with median actual combined utilization of **0.478 and 0.431**. Their p95 utilizations were 0.749 and 0.787. On loaded, fast approaches the same brakes had more aero assistance. At a 50.2 m/s representative braking speed, the calibrated closed-DRS model gives about **6.46 kN downforce and 1.93 kN drag**. At 86.8 m/s those rise to roughly **19.3 and 5.75 kN**. Drag, rolling resistance, gravity on the local grade and brake force all contribute to the observed deceleration. At each snapshot, a pedal search recomputes load transfer, holds the recorded motion and steering, and requires both axles to deliver the longitudinal request and the untrimmed lateral force within the selected ellipse. Median additional pedal force was **14.63 kN at the physical ellipse** and **10.04 kN at the 0.82 planning fraction**. The median instantaneous deceleration headroom at the physical ellipse was **18.04 m/s²**. These are local, frozen-motion estimates. Sustaining that margin into turn-in requires a feasible speed profile and closed-loop evidence. [Calibrated profile](../configs/formula_vehicle_calibrated_spa.toml) · [Force reconstruction](../formularl/spa_braking_diagnostics.py)

| Braking zone | Observed main event, m | Archived plan onset, m | 14 m/s² plan onset, m | Planned onset moved later, m | First 25 m median extra brake force at 0.82, kN |
| --- | ---: | ---: | ---: | ---: | ---: |
| La Source | 133.3–353.7 | 132.0 | 152.0 | 20.0 | 19.74 |
| Eau Rouge–Raidillon approach | 903.2–1,111.1 | 901.8 | 925.8 | 24.0 | 24.06 |
| Kemmel–Les Combes | 2,111.1–2,368.3 | 2,109.6 | 2,141.6 | 32.0 | 26.62 |
| Bruxelles approach | 2,813.6–2,967.8 | 2,811.4 | 2,823.4 | 12.0 | 17.16 |
| Sector at 3,540 m | 3,611.4–3,778.9 | 3,609.3 | 3,625.3 | 16.0 | 21.63 |
| Sector at 4,180 m | 4,249.5–4,436.5 | 4,249.1 | 4,267.1 | 18.0 | 22.91 |
| Blanchimont | 5,991.8–6,143.5 | 5,990.8 | 6,006.8 | 16.0 | 25.03 |
| Final chicane | 6,429.0–6,596.8 (finish) | 6,426.7 | 6,452.7 | 26.0 | 23.21 |

Observed events use the largest contiguous speed drop above 3% pedal in each fixed window. Planned onset uses the main span above 2 m/s² planned deceleration. At the chicane the measured lap ends while braking, and the same lap's reset was on that approach at low speed. The archived controller starts each major event within about 2.3 m of its own plan onset. On the identical line, the feasible faster-braking plan starts about **10–31 m later than the observed replay** across the table. The calculation re-solves entry and exit speeds and supplies evidence of conservative braking starts under the old cap. It measures planned station shifts; paired zone times and closed-loop release still require the development comparison.

### Backward pass and fixed-line braking challenger

The speed-local solver already applies in both directions. Each backward edge tests the speeds between its actual endpoints, including interior speed-grid knots, with the most conservative spatial envelope at the endpoints and midpoint. The force envelope includes speed-dependent downforce and drag, grade, load transfer, the fixed brake split, both combined-grip ellipses and the physical brake-force limit. Backward propagation wraps across the seam and repeats with the forward pass until convergence. The old cumulative minimum over lower speeds is confined to the historical default solver. The avoidable constraint here is the **12 m/s² pacing cap**. Its plateau remains visible in the archived plan and replay despite sizeable grip margin on the approaches. The opt-in `--braking-mps2 14` changes the planning cap and exports matching controller settings. The 0.82 tyre fraction, rear drive reserve, numerical speed ceiling and calibrated brake hardware are held fixed. The challenger retains the same sampled line, curvature, clearance and speed caps. Omission of the option reproduced the archived unpaced plan byte for byte. [Speed solver](../formularl/spa_speed_profile.py) · [Fixed-line planner CLI](../scripts/optimize_spa_racing.py)

The certified flying-lap estimate moves from **128.708374 to 127.804090 s** (−0.904284 s). The new periodic solve converged in three sweeps. The 0.998 speed reserve factor passed the fine-grid audit with **0.8171 front and 0.8183 rear** peak utilization against the 0.82 limit, zero force violations and a 0.000013 s coarse/fine time difference. The four-case preflight passed Les Combes–Bruxelles, the chicane, Kemmel braking and the seam-to-La-Source braking approach with zero invalid projections and minimum CG clearance of 1.809 m. Against the corresponding unpaced screening traces, those sections were 0.09, 0.21, 0.13 and 0.14 s faster. The manual run below completed the full comparison.

### Corner-exit throttle and steering

At 380–400 m after La Source, median pedal was 30.2% (3.93 kN from 13.00 kN available), the acceleration feedforward was 5.11 m/s² and speed feedback added 1.51 m/s². The reserve reduced every request in that window by a median 9.9 pedal points; median rear lateral demand was about 4.96 kN, with 0.747 actual rear utilization. By 450–530 m the reserve was inactive, the acceleration target reached the 9 m/s² cap and median throttle was 65.4%. At 1,112–1,134 m, 40.8% throttle delivered 5.30 kN while rear lateral force was about 7.21 kN. At 2,970–3,010 m the speed profile itself called for −0.64 m/s² feedforward with +0.46 m/s² speed feedback, and median throttle was 2.0% with little reserve intervention before the next acceleration ramp. Across all ten unpaced laps, the reserve reduced 8,058 of 26,869 decisions (29.99%), including 43.25% of positive drive requests and zero of 4,105 stable straight decisions above 55 m/s. The trace separates planned corner pacing, combined-grip reserve and the straight acceleration cap. It supports retaining the existing throttle law for this comparison. [Unpaced telemetry](../outputs/training/experiments/m10b-longitudinal/unpaced-development/evaluation.json) · [Longitudinal reconstruction](../outputs/training/experiments/m10b-longitudinal/longitudinal/longitudinal.json)

On all ten laps, pooled 2 Hz high-pass applied steering RMS rose from **0.937 mrad** on the guarded archive to **1.009, 1.047 and 1.033 mrad** for pace-280, pace-300 and unpaced. The line geometry is identical across those three profiles, so more time in fast bands and covering the same curvature faster change the temporal demand. At 65+ m/s on unpaced straights, the preview-curvature terms, inferred course feedback and measured-yaw damping contributed approximately 0.683, 0.287 and 0.558 mrad RMS individually, with 0.892 mrad in the applied output. The terms are correlated, and their RMS values do not add. No sampled full-lap decision in that band recorded an axle above 0.95 utilization. The matched +15.58% steering and +13.15% yaw regressions against the guarded archive still apply. Using the current-station curvature for the damping reference in a frozen-state check reduced pooled unpaced request RMS to 0.877 mrad, while increasing 65+ straight RMS from 0.892 to 0.915 mrad. This check uses observed station increments to approximate preview and cannot predict closed-loop yaw or acquisition. It provides no basis for changing steering gains or feedforward in this run. [Matched quality archive](../outputs/training/experiments/m10b-longitudinal/quality/driving-quality.json)

### One staged development comparison

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiment configs/experiments/spa_milestone10b_braking.toml
```

The recipe builds one unpaced challenger on the archived line and requires all seven screen sections before running the ten development laps and sixteen sections. Existing numeric gates require full completion, zero invalid projections, a median at most 143.0 s and a paired median regression at most 1.0 s versus the original minimum-time controller. A failed gate stops the recipe. After a pass, the archived unpaced arm provides the same-line paired comparison, including zone split times on all matched laps. Its diagnostics and the challenger's record include brake pedal, reconstructed force and grip margin on each fastest lap, all-lap throttle, traction reserve, peak deceleration, brake yaw, and steering quality. Review acquisition, boundary clearance, the original 60 s section horizons, and the gain of at least 0.50 s versus conventional. Apply the existing greater-than-10% matched steering or yaw deterioration flags wherever at least 90% of reference exposure is covered. Lower coverage remains inconclusive. The runner's development completion and pace status is distinct from this steering and clearance review. [Braking recipe](../configs/experiments/spa_milestone10b_braking.toml)

### Completed manual braking run

The challenger passed **7/7 screen sections, 10/10 development laps and 16/16 development sections**, with zero invalid projections and no terminal physics failures. The minimum CG clearance was 1.807 m in development and 0.369 m in the acquisition screen, where rear utilization approached 1.0. Clearance is measured at the CG. [Experiment report](../outputs/training/experiments/m10b-braking/experiment-report.json) · [Screen evaluation](../outputs/training/experiments/m10b-braking/screen/evaluation.json) · [Development evaluation](../outputs/training/experiments/m10b-braking/development/evaluation.json)

| Metric | Previous unpaced | 14 m/s² challenger |
| --- | ---: | ---: |
| Predicted flying lap (s) | 128.708374 | 127.804090 |
| Measured median lap (s) | 134.372347 | 133.565741 |
| Fastest measured lap (s), seed 2103 in both | 132.906559 | 132.089553 |
| Peak development speed (km/h) | 312.386 | 312.980 |
| Measured full-lap braking deceleration, p95 / max (m/s²) | 12.029 / 12.141 | 14.025 / 14.221 |

The challenger improved all ten matched laps by **0.793–0.868 s**, with a **0.816347 s paired median gain** over the previous unpaced controller. The paired median gain was **9.038879 s** over the original minimum-time controller and **20.870088 s** over the conventional 280. On the [fastest replay](../outputs/training/experiments/m10b-braking/development/seed_2103.csv), measured deceleration peaked at 14.165 m/s² and the brake pedal peaked at 34.14%. These results clear the recipe's numeric development gates.

All 13 measured braking-zone split medians improved relative to the prior unpaced arm on the same starts. The largest gains were the final chicane (0.167 s), La Source (0.166 s), Kemmel–Les Combes (0.132 s), Eau Rouge–Raidillon (0.109 s), and Bruxelles (0.089 s). The 4,180 m and 3,540 m sectors gained 0.079 and 0.053 s, and Blanchimont gained 0.036 s. These are paired zone time gains. The earlier station table records the separate shift in planned braking onset. [Paired braking zones and force reconstruction](../outputs/training/experiments/m10b-braking/longitudinal/longitudinal.json)

### Steering review and expert selection

Pooled 2 Hz high-pass applied-steering RMS was 1.032 mrad versus 1.033 mrad for the previous unpaced expert. Yaw RMS was 7.150 versus 7.100 mrad/s. Against that same-line expert, no band with at least 90% reference exposure exceeded the 10% deterioration threshold. The 55–65 m/s straight band had 80.7% overlap and remains inconclusive. The historical comparator checks still flag these well-covered bands. [Matched steering and yaw report](../outputs/training/experiments/m10b-braking/quality/driving-quality.json)

| Reference | Band | Reference exposure shared | Applied-steering RMS change | Yaw RMS change |
| --- | --- | ---: | ---: | ---: |
| Conventional 280 | 65+ m/s straights | 91.4% | +12.72% | −19.32% |
| Conventional 280 | 65+ m/s transitions | 92.8% | +54.74% | +8.98% |
| Guarded minimum-time archive | 65+ m/s straights | 93.1% | +17.01% | +14.21% |
| Guarded minimum-time archive | 65+ m/s corners | 95.4% | +11.61% | +8.26% |
| Guarded minimum-time archive | 65+ m/s transitions | 94.4% | +16.39% | +12.85% |

The 55–65 m/s straight overlap was also insufficient against the conventional 280 (25.1%) and guarded archive (34.0%). No tested optimized controller has cleared the full development steering review. Select the **14 m/s² unpaced challenger** as the development reference for plan-conditioned imitation design. It has the strongest matched pace and complete development coverage, with steering broadly comparable to the prior same-line unpaced expert. Use the archived plan and replay to design and verify features. Teacher collection and training still require a development-accepted and independently qualified expert. The plan SHA-256 is `2709cfb811c5c2190f2b929c152be6421abbcb7c09df6ad687f4d6fca17319fc`, with the rear traction reserve enabled. [Challenger plan manifest](../outputs/training/experiments/m10b-braking/profile/unpaced/plan.manifest.json)

Pace-280 retains its frozen `blocked` verification record. The prepared independent recipe also retains the earlier pin for `spa_racing_plan.py`, which differs after the optional braking change. The existing pace, completion, steering, coverage, and prerequisite checks still apply. The 16-case independent suite remains undriven.

## Handoff and validation

The next step in the [plan-conditioned imitation plan](plan_conditioned_imitation.md) is to specify and test the opt-in `spa-plan-v1` observation using archive fixtures at the Spa seam and a braking onset. Use the pre-action projected station and the selected development plan. Check field order, sign conventions, periodic preview, and preservation of the `spa-v1` prefix before adding a collector path.

The longitudinal closeout passed 141 tests, Ruff lint and formatting, the installed dependency check and Git whitespace checks. All nine completed longitudinal step receipts matched their output and source hashes at that closeout. The independent recipe passed its dry run then, with the readiness check blocking the live workflow.

The braking preflight dry run passed, and the fixed-line solve reproduced the archived default unpaced plan hash and retained each geometry array in the new profile. The manual closeout passed all 141 tests, Ruff lint and formatting, installed dependency checks and Git whitespace checks. All five braking completion receipts matched their hashes across 47 outputs and 136 input entries.

The accumulated worktree changes can be grouped as follows.

| Suggested commit group | Changed files |
| --- | --- |
| Spa racing-line planner and optimized controller | `formularl/spa_track.py`, `formularl/spa_racing_line.py`, `formularl/spa_racing_plan.py`, `formularl/spa_speed_profile.py`, `formularl/spa_controller.py`, `scripts/optimize_spa_racing.py`, `configs/spa_milestone10b_planner.toml`, `tests/test_spa_track.py` |
| Evaluation, telemetry and braking comparison | `formularl/training_eval.py`, `formularl/spa_braking_diagnostics.py`, `scripts/evaluate_agent.py`, `scripts/run_experiment.py`, `scripts/analyze_spa_longitudinal.py`, `tests/test_training_eval.py`, `configs/experiments/spa_milestone10b_braking.toml` |
| Racing-line and longitudinal development protocols | `configs/experiments/spa_milestone10b_racing_line.toml`, `configs/experiments/spa_milestone10b_expert_gate.toml`, `configs/experiments/spa_milestone10b_longitudinal.toml`, `configs/training/spa_milestone10b_acquisition_screen.toml`, `configs/training/spa_milestone10b_development.toml`, `configs/training/spa_milestone10b_longitudinal_screen.toml` |
| Independent readiness, closeout and imitation plan | `configs/experiments/spa_milestone10b_expert_independent.toml`, `configs/experiments/spa_milestone10b_selected_independent.toml`, `configs/experiments/spa_milestone10b_selection.json`, `configs/training/spa_milestone10b_independent.toml`, `docs/milestone10b_racing_line.md`, `docs/plan_conditioned_imitation.md` |

## Artifact retention

- Keep the selected and final resumable checkpoints plus at most two rolling periodic checkpoints for new runs. Retain any additional bundle cited by a downstream run or report, with optimizer state, normalizer, manifest, and required replay buffer intact.
- Keep full replays for qualification, selected comparisons, cited failures and trace-based diagnostics. For routine screening, retain per-seed outcomes, reset options, metrics and hashes. Release temporary smoke outputs only after checking report, recipe, receipt and inventory references.
- Keep canonical demonstrations, scientific inputs, frozen geometry, calibration and manifests. Archive superseded runs as complete bundles with their relative paths and hashes. Verify an archive restoration before releasing local copies. Use the existing read-only `scripts.manage_artifacts` plan within its supported scope.
- Reuse base configs and existing CLI overrides for routine variations. Record the resolved config, source revision, seeds and input hashes in existing manifests and receipts. Keep one concise closeout with the decision, limits and evidence links. Treat every driven reserved protocol as consumed.
