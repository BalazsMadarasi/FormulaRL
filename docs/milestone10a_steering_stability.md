# FormulaRL Milestone 10A steering stability

The comparison actor is the Milestone 9 braking-corrected 280 at epoch 005. It ran a 154.3191160593 s development median with 10/10 laps, 4/4 original sections, 10/10 recovery sections, 1/1 braking regression and zero invalid projections. The consumed independent suite ended at 10/10 laps and 5/6 sections, despite a 16.085526 s paired median advantage over the corrected 220. The corrected 220 remains the reliability-backed fallback. [Milestone 9 handover](milestone9_progress.md) · [Archived driving quality](../outputs/training/milestone9/driving-quality-development-v1.json)

## What the archive shows

The live policy makes one decision every 50 ms. The environment clips normalized steering to ±1, multiplies it by 0.35 rad and holds that target through five 10 ms physics steps. The existing actuator slews at up to 1.5 rad/s, equivalent to 0.075 rad over a complete control interval. The integrator stops the slew at the requested angle. At both high-speed hotspots, end-of-interval applied and requested steering have identical high-pass RMS and the recorded increments stay below 99% of the actuator limit. The actuator transmits the observed oscillation. The archive has insufficient resolution to recover within-step phase or establish a closed-loop stability margin. [Action mapping](../formularl/driving_env.py) · [Steering integration](../formularl/vehicle_dynamics.py)

Across matched 55–65 m/s straights, high-pass applied steering RMS rose from 2.003 mrad on the original 280 to 2.822 mrad on the corrected 280 over 83.8 shared seconds. In the separate corrected-versus-expert match it was 2.858 versus 0.325 mrad over 80.55 shared seconds. The corrected actor was already smoother than the original 280 in matched fast corners. Its two conspicuous straight bins were 700–800 m at 55–65 m/s (6.63 mrad) and 6,500–6,600 m above 65 m/s (7.89 mrad across 1.1 filtered, pooled seconds). A short high-speed station bin can be sensitive to speed-band crossings and adjacent braking. [Driving quality analysis](../scripts/analyze_driving_quality.py)

I reconstructed pre-action observations from the archived CSVs and frozen geometry using the existing inference audit. I verified the model and normalizer hashes against the archived evaluations. The deterministic probe reproduced the selected logged actions within `5.4e-7` normalized units. On development seed 2101 neither 280 actor clipped observations in the sampled hotspots, straight control or corner. The frozen 280 transforms use count 24,422.0001 and a ±10 clip. The corrected actor reached 1.93 standard deviations in the sample at 700–800 m and 6.48 at 6,500–6,600 m. The 700–800 m probe uses only 7 corrected and 8 original pre-action states at 55–65 m/s from this seed. The pooled quality estimates use all ten laps. [Observation reconstruction](../scripts/probe_spa_racing_limits.py)

The table gives median signed half-differences in requested steering angle for symmetric perturbations around those states. The offset probe changes the offset and both clearances together. The heading probe reconstructs sine and cosine from the perturbed angle. These are local input probes of a frozen actor.

| Actor and sample | +25 mm offset | +0.002 rad heading | +0.020 rad/s yaw | +0.002 rad applied steer | +0.5 m/s speed | +0.0001 m⁻¹ local curvature |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected, 700–800 m | −3.79 mrad | −4.48 mrad | −2.50 mrad | −1.10 mrad | −0.24 mrad | +0.67 mrad |
| Original, 700–800 m | −3.31 mrad | −4.26 mrad | −2.46 mrad | −0.98 mrad | −0.09 mrad | +0.63 mrad |
| Corrected, 6,500–6,600 m | −1.71 mrad | −2.16 mrad | −1.12 mrad | −0.17 mrad | −0.27 mrad | +0.35 mrad |
| Corrected, 1,550–1,800 m straight control | −1.70 mrad | −1.57 mrad | −1.06 mrad | −0.21 mrad | +0.14 mrad | +0.37 mrad |
| Corrected, 940–1,060 m corner samples | −1.92 mrad | −2.26 mrad | −1.53 mrad | −0.01 mrad | −0.02 mrad | +0.48 mrad |

Equal curvature perturbations at 15, 35 and 70 m produced smaller median responses than the local curvature input in these samples. At 700–800 m the 70 m sample was the strongest of those three, at +0.56 mrad for the corrected actor. The conventional expert uses a speed-dependent lateral lookahead, a curvature feedforward term evaluated with a 0.12 s preview, course error gain 1.15 and yaw feedback of −0.08 rad per rad/s. That direct yaw term gives −1.6 mrad for the same yaw step at a fixed state. The actor is most sensitive to pose and yaw around the first hotspot and shows direct feedback from the applied angle there. The second hotspot also has much larger real pose and yaw changes per decision, with comparable probe gains to the straight control. The original actor shares most local sensitivities. These measurements support investigating rapid closed-loop feedback and state changes without singling out one gain, control delay or observation channel as the cause. [Conventional steering and speed planning](../formularl/spa_controller.py)

At 700–800 m on development seed 1171, the corrected actor reversed the direction of successive steering changes 30 times across 36 samples. The original actor reversed 30 times in 36 samples and the conventional 280 expert reversed 7 times in 35. The corrected action correlated −0.49 with the yaw at its input and +0.90 with yaw at the end of the interval. Geometry, correlated inputs and the vehicle's response all contribute to those correlations. Around the chicane the slower movement of the baseline steering angle contributes more strongly to such correlations.

Over pooled 55–65 m/s straight samples the corrected 280's front utilization p95 was 0.422 versus 0.331 for the expert, while rear utilization p95 was 0.623 versus 0.639. In 700–800 m the p95 front values were 0.159 versus 0.061 and mean body-longitudinal acceleration was +3.94 versus +3.86 m/s². In the above-65 m/s bin at 6,500–6,600 m those were 0.452 versus 0.274 and −15.46 versus −11.97 m/s². In the matched original-to-corrected comparison at 55–65 m/s, oscillation rose by 41% while mean longitudinal acceleration moved from +0.69 to +0.63 m/s². Pedal demand and line vary within the matches, and the chicane sample includes heavy braking. Front utilization is a plausible cost channel. The size of any lap-time or acceleration cost attributable to steering alone remains unresolved.

## Chicane regression, seed 914140016

The corrected 280 and 220 share the exact archived reset at 6,307.406390 m and 59.548897 m/s. The 220 first requested meaningful braking (pedal below −0.05) at 6,382.00 m after 1.20 s. The 280 reached that threshold at 6,426.37 m after 1.90 s, at 65.40 m/s, and crossed 0.5 rad/s absolute yaw at 6,432.83 m. By 6,480–6,516 m its high-pass steer RMS was 14.08 mrad versus 2.44 mrad for the 220 and 0.60 mrad for the conventional 280 on its archived development seed 2101. The conventional 280 on that trajectory also first braked in the 6,425 m area, and kept front/rear p95 utilization at 0.324/0.448 over the band versus 0.867/0.864 on the failing actor. The expert trace is station-aligned from a different start and therefore only contextual. Its speed strategy uses a planned target and target slope. [220 trace](../outputs/training/milestone9/independent-qualification-v1/reference-220/seed_914140016.csv) · [280 trace](../outputs/training/milestone9/independent-qualification-v1/corrected-280/bc-periodic-epoch-005/reserved/seed_914140016.csv) · [Expert trace](../outputs/training/milestone8/experts/full/pace-280/seed_2101.csv)

The 280 first reached rear saturation at 6,516.48 m after 3.30 s under braking, went to full throttle during high lateral speed and reached front utilization 0.99 at 6,564.43 m. It exited at 6,593.419321 m after 4.69 s with zero invalid projections. The 220 finished in 23.275 s and peaked at 0.667 front and 0.657 rear utilization. The reconstructed 280 observations remained unclipped before rear saturation. Later lateral-speed and heading fields exceeded the normalizer limits, including heading cosine at more than 78 standard deviations. Alternating requests built up with braking before rear saturation and preceded clipping. The divergence could involve both the braking margin and steering feedback. The development regression gates the combined behavior under the exact consumed reset. [Regression protocol](../configs/training/spa_milestone10a_chicane_regression.toml)

## Bounded supervised experiment

Both arms started from the corrected 280 with the same actor architecture, frozen transform, seed 1171, six archived datasets, 63,228 training decisions, 9,303 validation decisions, batch size 512 and learning rate `5e-5`. The pointwise objective anchored earlier data to the corrected actor and preserved the final braking dataset's expert labels. Both fits completed five epochs (620 supervised Adam updates each).

The treatment adds a steering loss over 7,009 triples of consecutive training decisions in a single episode. Each state in the triple has body-forward speed at least 55 m/s and absolute curvature at both 0 and 15 m at most 0.001 m⁻¹. The loss matches the second difference of the actor's steering means to that of the original expert commands on those same recorded states. A constant command or linear change contributes zero second difference. The expert's own changes remain targets, including on corrective states. Among eligible triples, expert second-difference RMS was 0.00254 normalized units in the pure demonstration dataset and 0.00449–0.00848 in the corrective sets with coverage. Executed corrective steering reached 0.02721. The initial setting weights this objective by 0.1 with residuals scaled by 0.02 normalized units (7 mrad). The control uses the same fit with sequence weight zero. At inference both actors use `spa-v1` and the existing actuator state. The training triples are consumed only by the loss.

## Completed experiment and failure comparison

The run ended **rejected**. Each arm exported `bc-best-epoch-004` based on held-out imitation loss (control 0.055002, treatment 0.054695). The predeclared screen evaluated `bc-final-epoch-005` for both arms. The report, model hashes in both evaluation JSONs and step receipts agree on the epoch 005 bundles. Both went off track in the same chicane regression, completing 0/1 sections with zero invalid projections. The braking, recovery and development stages were skipped. The archived screen contains no chicane result for either epoch 004 export. [Qualification report](../outputs/training/experiments/m10a-steering-stability/experiment-report.json) · [Control training summary](../outputs/training/experiments/m10a-steering-stability/fit-control/summary.json) · [Treatment training summary](../outputs/training/experiments/m10a-steering-stability/fit-steering/summary.json)

The three replays use the same physical reset, vehicle, track, section distance and horizon. The baseline trace is from the consumed Milestone 9 suite and the two finalists use the one-case development protocol. The comparisons below use common station windows on the archived seed 914140016 trajectories. High-pass values use the existing 2 Hz analysis and 48 valid transitions per trace from 6,400 to 6,550 m. Second differences use only the steering samples inside that same window.

| Chicane measurement | Corrected 280 baseline | Matched control 005 | Regularized 005 |
| --- | ---: | ---: | ---: |
| Applied high-pass steering RMS, 6,400–6,550 m | 10.07 mrad | 8.71 mrad | 8.96 mrad |
| Steering second-difference RMS, 6,400–6,550 m | 15.20 mrad | 14.35 mrad | 13.86 mrad |
| Applied high-pass steering RMS, 6,480–6,515 m | 14.08 mrad | 13.01 mrad | 13.18 mrad |
| First pedal below −0.05 | 1.90 s | 1.90 s | 1.90 s |
| First absolute yaw rate at least 0.5 rad/s | 2.00 s | 2.00 s | 2.00 s |
| First rear utilization at least 0.99 | 3.30 s, 6,516.48 m | 4.00 s, 6,556.36 m | 3.55 s, 6,531.11 m |
| Pedal at that rear utilization | −0.557 brake | +0.572 throttle | +0.768 throttle |
| Peak front / rear utilization | 1.000 / 1.000 | 0.995 / 1.000 | 0.966 / 1.000 |
| Exit time and station | 4.69 s, 6,593.42 m | 4.65 s, 6,591.20 m | 4.57 s, 6,587.18 m |
| Peak absolute heading error | 1.460 rad | 0.270 rad | 0.628 rad |

Relative to the frozen baseline, the regularized actor reduced windowed high-pass steering by 11.1% and reached rear saturation 0.25 s later. The matched control reduced high-pass steering by 13.5% and reached rear saturation 0.70 s later. The regularized actor's second-difference RMS was 3.4% lower than the control's, its high-pass RMS was 2.8% higher, and it saturated the rear 0.45 s earlier. Both reached 0.1 rad absolute heading error at 3.00 s and first saturated the rear under throttle. The original baseline first saturated the rear under braking. It reached the boundary in a more developed spin with 22.21 m/s body-forward speed and −47.37 m/s lateral speed. The finalists still had about 52 m/s body-forward speed at their boundary crossings. These differences support a milder terminal rotation for both fits, with altered pedal and yaw trajectories after the common instability onset. The matched fit produced the lower high-pass steering RMS, and both outcomes were off track. [Baseline replay](../outputs/training/milestone9/independent-qualification-v1/corrected-280/bc-periodic-epoch-005/reserved/seed_914140016.csv) · [Control replay](../outputs/training/experiments/m10a-steering-stability/screen/matched-control/chicane/seed_914140016.csv) · [Treatment replay](../outputs/training/experiments/m10a-steering-stability/screen/steering-regularized/chicane/seed_914140016.csv)

The station comparison is one development failure under one reset, with steering, pedal and path jointly varying. Centered high-pass estimates can include neighboring braking transitions. Additional differences in terminal behavior do not isolate their cause. The later development diagnostic measured pace and aggregate steering, while the dedicated recovery and braking suites stayed unreached. Epoch 004's lower pointwise validation loss provides no closed-loop qualification evidence.

## PPO reward decision

Keep `progress-v1` for this milestone. The traces show rapid corrections during very different pedal and load conditions, and important steering during cornering and recovery. A one-step price on every action change may suppress steering that the car needs. There is also no measured time loss to use as a coefficient calibration. At the existing −0.5 reward/s time rate, a 0.10 s gain over equal distance represents only 0.05 undiscounted reward. The archive has about 173 filtered 55–65 m/s straight decisions per lap. Spreading 0.05 reward over that exposure gives about `2.9e-4` per decision. With `gamma = 0.999` and 50 ms decisions the half-life is 34.6 s, so the tradeoff depends on where a section starts. The current PPO recipe with `progress-v1` supplies the settings for a future control if the supervised comparison warrants a reward study. A future requested-action penalty would need a reset rule and explicit previous-command state or an assessment of partial observability. The stored applied angle can differ from the previous request whenever the existing actuator slews across a decision boundary.

## Archived qualification workflow

The recipe checks archive fingerprints up front. It screens each arm on the 1/1 chicane regression, 1/1 braking regression and 10/10 recovery sections before running the 10 laps and 4 original development sections. All stages allow zero invalid projections. For a full development evaluation the candidate must meet the 10/10 and 4/4 completions and paired median lap time at most the selected 280's (candidate minus reference ≤ 0). The driving-quality gate requires at least a 30% reduction in 2 Hz high-pass applied-steering RMS in matched 55–65 m/s straights. Matching is by seed, 100 m station bin, road class and speed band, weighted by shared time. Shared time must retain 90% of the reference in each of the 55–65 and 65+ straight bands and 80% in the respective 700 and 6,500 m hotspot bins. The report includes corner and other speed-band comparisons. If a candidate leaves a speed band, the overlap check can reject the resulting apparent improvement. The control and treatment are directly compared by seed if both reach development. Only the treatment is eligible for selection. [Experiment recipe](../configs/experiments/spa_milestone10a_steering_stability.toml)

| Under `outputs/training/experiments/m10a-steering-stability/` | Contents |
| --- | --- |
| `fit-control/`, `fit-steering/` | Checkpoints, normalizers, training curves and TensorBoard |
| `screen/<arm>/<suite>/` | Each reached evaluation and replay CSVs |
| `screen/<arm>/development-quality/driving-quality.json` | Replayed quality metrics, speed and station overlap |
| `experiment-report.json` | Per-arm gates, matched laps, qualification and selected checkpoint hashes |

A rejected screen exits with code 2 and writes its report, including skipped stages by their absence and any unavailable direct comparison. The same command reuses completed artifacts after checking inputs, sources, packages and outputs. A partially produced step requires a fresh output root via `--output-dir`; keep the partial artifacts for diagnosis.

The setup checks included a one-epoch treatment smoke fit (124 updates, 7,009 sequences, frozen normalizer count), verified cache reuse and exact reproduction of the corrected 280's chicane failure. The original 280 archive gave a 29.03% reduction in the archived quality check and failed the 30% gate.

## Diagnostic-only workflow

From the nested checkout run the pinned epoch 005 finalists on the common development protocol:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiment configs/experiments/spa_milestone10a_steering_diagnostic.toml
```

The completed manual diagnostic evaluated both epoch 005 finalists on the common development protocol and reused the corrected 280's archived development traces. Both finalists completed 10/10 laps and 4/4 sections, with zero invalid projections. The original qualification report remains rejected after both finalists went off track on the chicane regression. [Diagnostic recipe](../configs/experiments/spa_milestone10a_steering_diagnostic.toml) · [Diagnostic report](../outputs/training/experiments/m10a-steering-diagnostic/experiment-report.json) · [Qualification report](../outputs/training/experiments/m10a-steering-stability/experiment-report.json)

Outputs are under `outputs/training/experiments/m10a-steering-diagnostic/`. The two named arm folders contain `evaluation.json` and replay CSVs. `quality/driving-quality.json` gives the steering comparison, and `experiment-report.json` gives matched-seed pace and outcomes.

### Final development results

| Actor | Median lap (s) | Paired median vs corrected 280 (s) | Faster laps vs corrected 280 |
| --- | ---: | ---: | ---: |
| Frozen Milestone 9 corrected 280 | 154.319116 | — | — |
| Matched control 005 | 154.250921 | −0.064436 | 9/10 |
| Steering-regularized 005 | 154.276502 | −0.057005 | 9/10 |

Paired deltas are candidate minus reference on the same lap seeds. The regularized actor was **+0.010771 s** slower at the paired median versus the control, with ten differences from +0.000896 to +0.039775 s. The separate actor medians and the median of paired differences answer different questions. [Paired pace and outcomes](../outputs/training/experiments/m10a-steering-diagnostic/experiment-report.json)

The table gives the percentage reduction in 2 Hz high-pass applied-steering RMS on matched straights. Negative values indicate increased steering motion. All comparisons use ten matched full-lap seeds and time-weighted common 100 m station, road and speed cells.

| Speed band (m/s) | Control vs corrected 280 | Regularized vs corrected 280 | Regularized vs control |
| --- | ---: | ---: | ---: |
| <40 | 35.78% | 41.25% | 8.79% |
| 40–55 | 8.81% | 0.34% | −9.61% |
| 55–65 | 14.96% | **41.74%** | **31.39%** |
| 65+ | 6.78% | 6.93% | 0.45% |

In the primary 55–65 m/s band, the matched corrected-to-control RMS was 2.795 to 2.377 mrad, the corrected-to-regularized RMS was 2.792 to 1.627 mrad, and the direct control-to-regularized RMS was 2.375 to 1.629 mrad. The reference RMS varies slightly with each pair's shared-time weights. [Matched driving quality](../outputs/training/experiments/m10a-steering-diagnostic/quality/driving-quality.json)

| Matched straight coverage, shared/reference seconds | Control vs corrected 280 | Regularized vs corrected 280 | Regularized vs control |
| --- | ---: | ---: | ---: |
| 55–65 m/s, 128 matched cells each | 85.55/86.50 (98.9%) | 85.65/86.50 (99.0%) | 86.20/87.15 (98.9%) |
| 65+ m/s, 127 matched cells each | 99.20/100.60 (98.6%) | 99.40/100.60 (98.8%) | 99.70/100.50 (99.2%) |
| 700–800 m at 55–65 m/s | 10.00/10.00 (100.0%) | 9.95/10.00 (99.5%) | 10.05/10.15 (99.0%) |
| 6,500–6,600 m at 65+ m/s | 1.05/1.10 (95.5%) | 1.00/1.10 (90.9%) | 1.00/1.10 (90.9%) |

Both finalists exceeded the planned 90% speed-band and 80% hotspot coverage thresholds versus the baseline. The primary-band reduction persisted on almost the same speed and station exposure. In the 700–800 m hotspot, pooled per-actor steering RMS moved from 6.63 mrad on the baseline to 5.36 on the control and 2.18 on the regularized actor. At 6,500–6,600 m above 65 m/s it moved from 7.89 to 6.93 and 6.89 mrad. These hotspot RMS values are pooled within each actor. The latter hotspot has only about one second of shared exposure, so the diagnostic offers limited evidence about smoothing there. [Hotspot and coverage report](../outputs/training/experiments/m10a-steering-diagnostic/quality/driving-quality.json)

**Closeout decision.** The added steering objective provided a meaningful advantage over ordinary supervised fine-tuning on the targeted 55–65 m/s straights. It exceeded the 30% development target against the frozen baseline, with the largest visible improvement near 700–800 m. Its benefit was speed-specific. The control was slightly faster on every matched lap, the extra smoothing above 65 m/s was negligible, and both finalists failed the chicane regression. Keep the frozen Milestone 9 corrected 280 as the experimental comparison baseline and the corrected 220 as the reliability-backed fallback. Carry the diagnostic result into Milestone 10B racing-line optimization.

Final repository checks passed all 136 tests, Ruff lint and formatting for 157 Python files, the installed dependency check and Git whitespace checks. The diagnostic reporting path reproduced the archived original-versus-corrected 280 paired result on ten laps and reused its verified artifacts on rerun.

A future candidate must first pass development qualification. Verify and record its model, normalizer and manifest hashes before qualifying it independently. Pre-register a fresh Spa protocol with ten full laps stratified across eight distance octiles and two seam starts, plus six sections covering key approaches including the final chicane. Use a fresh sampling seed and unseen reset tuples and scenario seeds. Confirm reset integrity without driving either policy, then freeze the protocol, geometry, vehicle profile, candidate and corrected 220 hashes before either evaluation. Require 10/10 laps, 6/6 sections, zero invalid projections and a nonpositive candidate-minus-220 paired median. Report every outcome and mark the suite consumed once used. The corrected 220 remains the fallback and seed 914140016 remains a development regression. [Milestone 10B implementation plan](milestone10b_racing_line_plan.md)
