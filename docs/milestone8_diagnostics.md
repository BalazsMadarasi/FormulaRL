# Milestone 8 driving diagnostics

## Matched Milestone 7 trajectories

The diagnosis uses the archived deterministic development exports on the same calibrated vehicle, frozen provisional Spa corridor and 300 s horizon. All three methods completed all ten full-circuit traversals and all four diagnostic sections without projection or physics failures. Two traversals start at the timing seam and eight start at randomized stations. The latter measure time to cover a valid full circuit from different initial conditions. The DAgger parent's former reserved results are separate from these data. [Development scenarios](../configs/training/spa_milestone7_development.toml) · [Per-episode trajectory analysis](../outputs/training/milestone8/diagnostics/comparison.json)

| Development measurement | Conventional | DAgger 2 | DAgger 2 + PPO 200k |
| --- | ---: | ---: | ---: |
| Median valid time (s) | 200.490 | 200.420 | 199.331 |
| Default start time (s) | 200.601 | 200.487 | 199.395 |
| Mean forward speed (km/h) | 125.19 | 125.13 | 125.72 |
| Mean peak forward speed (km/h) | 180.01 | 193.42 | 193.86 |
| Mean time at or below 120 km/h per lap (s) | 98.00 | 98.56 | 95.67 |
| Mean time above 180 km/h per lap (s) | 3.04 | 15.97 | 16.42 |
| Mean time above 200, 220 and 250 km/h (s) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Mean throttle / brake request | 0.181 / 0.033 | 0.175 / 0.030 | 0.178 / 0.031 |
| Mean percentage of braking decisions | 32.66% | 29.87% | 29.29% |
| Mean RMS lateral error (m) | 0.057 | 0.070 | 0.077 |
| Mean RMS heading error (rad) | 0.0140 | 0.0146 | 0.0148 |
| Mean peak front / rear combined tyre utilization | 0.599 / 0.607 | 0.635 / 0.666 | 0.776 / 0.740 |
| Minimum CG clearance over any full lap (m) | 1.869 | 1.854 | 1.833 |

The 200k child improved on its DAgger parent in every paired lap by 0.760–1.093 s, with median gain 0.934 s. It beat the conventional controller in nine pairs, with a median paired gain of 1.044 s. Its one slower lap lost 0.305 s. The fastest peak on any 200k lap was 193.990 km/h. The conventional controller's small time strictly above its 180 km/h target comes from minute tracking overshoot. Time bins use linear interpolation of recorded body-forward speed, with the last interval cut at interpolated finish. [Speed, cumulative time, pedal, steering and grip traces](../outputs/training/milestone8/diagnostics/driving_comparison.png) · [Paired lap-time plot](../outputs/training/milestone8/diagnostics/paired_lap_times.png)

### Where time goes

At the default start the PPO policy takes 17.905 s over Kemmel at stations 1,270–2,150 m, versus 18.345 s conventional and 17.922 s DAgger. The profile briefly reaches 193.97 km/h on the approximately +4% to +5.5% grade, then falls back to 179.03 km/h by the end of the window. Its 50 ms mean forward-acceleration 95th percentile there is +6.30 m/s², versus +3.79 conventional and +5.93 DAgger. The following Kemmel braking and Les Combes window takes 11.413 s, 0.151 s longer than conventional, despite the PPO's higher peak earlier on the straight. The controller's three matched trajectories also show near-identical mean times above 150 km/h, about 63 s. A brief higher peak speed therefore leaves much of the lap-time opportunity untouched.

| Default-start window, horizontal station | Conventional entry / minimum / exit (km/h) | DAgger 2 entry / minimum / exit (km/h) | PPO 200k entry / minimum / exit (km/h) | PPO time change vs conventional (s) |
| --- | ---: | ---: | ---: | ---: |
| La Source, 220–500 m | 143.2 / 42.3 / 119.1 | 137.2 / 42.7 / 115.6 | 137.7 / 44.6 / 114.8 | +0.018 |
| Eau Rouge/Raidillon, 872–1,270 m | 180.0 / 103.3 / 120.4 | 174.2 / 104.3 / 124.2 | 175.9 / 110.0 / 123.3 | −0.240 |
| Les Combes approach/turns, 2,150–2,500 m | 180.0 / 74.5 / 93.9 | 179.8 / 75.1 / 96.6 | 179.0 / 75.2 / 98.3 | +0.151 |
| Boundary dispute, 2,770–2,940 m | 144.1 / 91.6 / 91.2 | 143.0 / 92.7 / 92.0 | 142.1 / 92.5 / 91.6 | −0.002 |
| Prior failure region, 6,150–6,290 m | 136.0 / 125.2 / 165.3 | 136.6 / 128.2 / 170.1 | 136.4 / 126.7 / 166.3 | +0.009 |
| Final chicane, 6,500–6,890 m | 168.2 / 42.4 / 128.7 | 175.3 / 41.4 / 128.6 | 175.3 / 41.4 / 129.0 | −0.129 |

The window minima are recorded interior samples. Entry and exit speeds are interpolated at the endpoints. Earlier braking and slow exits around short curvature peaks consume substantial time. The old 8.5 m/s² controller cap on a 0.0569–0.0586 m⁻¹ horizontal curve predicts a target near 43–44 km/h, consistent with La Source and the chicane. The Eau Rouge/Raidillon region combines positive grade and changing normal load with rapid changes in curvature. The frozen reconstruction identifies a short high-curvature anomaly near this region, with the magnitude sensitive to spatial correspondence. Local speed planning must preserve those geometry constraints. [Simulation geometry and original controller](spa_simulation_report.md) · [Reconstruction acceleration anomaly](spa_acceleration_anomaly.md)

The default PPO used a 95th-percentile throttle of 0.382 and a 95th-percentile brake of 0.150. Its default front/rear 95th-percentile interval peaks were 0.506/0.561, with maxima 0.758/0.676. No full-lap 50 ms interval in the development suite reached 0.90 on either axle. The 872 m diagnostic reset starts at 15 m/s, far below the speed this policy usually carries through that station. It had 0.95 s of control intervals with at least one rear utilisation sample at or above 0.95, including a 0.50 s uninterrupted sequence of such intervals while accelerating from the reset. The maximum reached exactly 1.0, with 0.85 s of intervals at or above 0.999 and positive clearance throughout the section. These durations sum intervals with recorded substep peaks and bound sampled exposure above the threshold. Continuous time at saturation cannot be recovered from maxima alone. [Per-episode pedal and tyre distributions](../outputs/training/milestone8/diagnostics/comparison.json)

## Physical and controller limits

**Vehicle physics.** The env takes bounded steering and signed pedal commands. The vehicle model enforces steering angle and rate, tyre combined-force limits, power and drag, axle support, and a minimum forward-speed domain on Spa. There is no 180–195 km/h ceiling in the learned action path, vehicle model or projection. The observation scale of 80 m/s for forward speed is a divisor. The calibrated 600 kW wheel-power profile and closed-DRS drag give a flat, zero-curvature full-throttle equilibrium of 324.80 km/h in isolated steady-state force balance. At 220, 250 and 280 km/h the corresponding instantaneous full-throttle accelerations are +8.27, +5.74 and +3.38 m/s² on level ground, or +7.49, +4.96 and +2.60 m/s² on an 8% uphill grade. The curve model frequently forces a lower feasible speed via (v^2\kappa), reduced support over crests, the friction ellipse and limited width. These isolated forces do not predict the speed the finite Kemmel straight can reach or calibrate performance against real F1. [Environment and actions](../formularl/driving_env.py) · [Vehicle model](../formularl/vehicle_dynamics.py) · [Calibration scope](vehicle_calibration_report.md)

**Controller restrictions.** The original expert applies a 50 m/s target ceiling, 8.5 m/s² lateral cap, 60% planning utilisation and +3.8/−5.5 m/s² longitudinal bounds. A periodic approximately 2 m grid already accounts for aero, grade, normal curvature, calibrated force envelopes, approximate axle transfers and combined-force demand via backward and forward passes. Tighter bends can constrain the served profile well below 50 m/s. Raising the ceiling only tests the portions where the profile reaches it. The conservative corner and longitudinal bounds explain why a 5 m/s ceiling-only increase in the prior simulator test gained 2.336 s. [Original planner](../formularl/spa_controller.py) · [Archived 55 m/s sensitivity](spa_simulation_report.md)

**Learned behavior.** With the saved transform, raw actor means reproduced all 41,538 decisions to within 5.37 × 10⁻⁷ after action mapping. No raw action mean exceeded the action bounds in either axis. Maximum absolute raw means were 0.574 steer and 0.901 pedal across all archived scenarios. Pedal demand and available tyre headroom leave scope for faster valid driving. The policy's small departure from the demonstration speed profile after 200k interactions is consistent with small updates near that inherited controller behavior. [Checkpoint inference audit](../outputs/training/milestone8/diagnostics/limits.json)

## Preview and braking at racing speeds

The current 38 observations encode geometry via point samples of horizontal curvature at 0, 15, 35, 70, 120, 180 and 260 m. Grade, normal curvature, crossfall and boundary offsets are only sampled at 0, 30, 90 and 180 m. The expert queries exact station, precise vehicle state and local surface derivatives, then uses a dense whole-circuit profile whose current and next targets already incorporate braking at downstream geometry. This target and exact station are unavailable to the policy. Local geometry can identify many fixed-Spa regions and support a learned anticipatory action. Sparse samples still leave gaps. At 220 m before the 0.05689 m⁻¹ La Source peak, the largest absolute available curvature sample is just 0.01442 m⁻¹. At 220 m before the 0.01951 m⁻¹ Les Combes peak the maximum is 0.01142 m⁻¹. A 260 m outer sample alone cannot capture what lies between samples.

| Initial speed (km/h), braking to 60 km/h | Full pedal on flat straight (m) | Half pedal on flat straight (m) | Constant 10 m/s² (m) | Original 5.5 m/s² cap (m) | Distance in 0.25 s at entry speed (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 220 | 64 | 84 | 173 | 314 | 15 |
| 250 | 78 | 108 | 227 | 413 | 17 |
| 280 | 92 | 133 | 289 | 525 | 19 |

The force-based columns integrate (u/(-\dot{u})) using the existing bicycle force evaluator, constant road grade, zero steering and lateral speed, and closed-DRS aero. For 8% downhill, full/half pedal distances increase to 66/87, 80/112 and 95/138 m. Those estimates use the model's optimistic isolated longitudinal envelope, approaching a combined-tyre limit under full brake. Cornering consumes the same grip capacity, and crests and width transitions can force longer margins. At a planning deceleration of 10 m/s², the 250 km/h example can begin braking within the nominal curvature preview with a short margin. The 280 km/h example needs more than 260 m. A slower braking rate can exceed all current preview distances. These are geometry-independent distance bounds and sensitivity cases. Their consequences depend on the target profile and can be evaluated on the matched high-speed closed-loop trajectories. Keeping `spa-v1` for the first race configurations allows the experiment to expose whether preview is the limiting factor. [Spatial samples and force probe](../outputs/training/milestone8/diagnostics/limits.json)

## Normalization, reward and optimization

The saved DAgger-normalization count was 40,574.0001 and PPO used the frozen transform. Of 1,578,444 scalar inputs, six crossed the ±10 clipped-z bound, all lateral-offset inputs on development seed 2102. Maximum raw heading-cosine z magnitude was 9.06. The forward-speed feature alone would have z of +2.46, +3.23 and +4.00 at 220, 250 and 280 km/h, respectively. More aggressive steering, heading and recovery states may shift other inputs. High speed on its own cannot trigger normalization clipping at these values.

| PPO training measurement at 200,704 interactions | Value |
| --- | ---: |
| Logged configured and loaded optimizer learning rate | 0.00001 |
| Loaded Gaussian exploration std, steer / pedal | 0.011990 / 0.012002 |
| Approximate KL, latest / last-ten median | 0.001385 / 0.001589 |
| PPO ratio clip fraction, latest / last-ten median | 0.06177 / 0.08862 |
| Negative entropy, latest | 6.00849 |
| Value loss, latest / last-ten median | 48.43 / 42.89 |
| Explained variance, latest / last-ten median | 0.170 / 0.171 |
| Rolling training section completion, latest | 85% |

The run performed 196 epoch updates and 1,568 optimizer steps. The logged entropy is the negative Gaussian differential entropy, and entropy regularisation was zero. Exploration remained close to the initialized 0.012. Low KL and a narrow policy indicate conservative motion in parameter and action space. The modest explained variance and fluctuating value loss describe critic prediction quality on sampled sections. Changing one setting or section horizon from a common actor provides a cleaner comparison than attributing speed limits to these statistics alone. Actor-only initialization copies deterministic actor layers and separately initializes the critic, optimizer and exploration std. Resume loads full state, so the two operations have distinct implications for changing learning rate and exploration. [Optimization curves](../outputs/training/milestone8/diagnostics/training_curves.png) · [Training and checkpoint loading](../formularl/training.py)

At matched complete distance, the undiscounted progress term is constant and the −0.5/s term favors faster completion. Discounting at 0.999 and 50 ms decisions gives a 34.64 s half-life and a 2.36 s GAE trace e-folding with λ = 0.98. Only 1.83% of a 200 s terminal reward remains in the initial discounted objective, versus 60.64% at 25 s. Randomized 1,200 m starts limit how far weak anticipatory mistakes can accumulate, while ±5 terminal credit permits a sufficiently late, fast failure to earn significant return. The observed reliable driving and undiscounted incentive support keeping `progress-v1` while testing section horizon and measured optimisation settings. Valid completion and no projection failures remain selection criteria. [Reward implementation](../formularl/driving_env.py) · [Archived scripted reward probes](milestone7_diagnostics.md)

### Controlled PPO from the archived actor

Each branch used the same deterministic actor, frozen normalization, seed, `progress-v1` reward and 32,768 interactions with four workers. Initialization verified zero deterministic action difference across 32 matched reset observations, a fresh optimizer with the configured learning rate of 0.00001, and the actual per-axis initial action standard deviation. The horizon comparison holds std at 0.012. The follow-up on the 2,500 m horizon changes std to 0.025. All three passed ten laps and four sections. [Run configurations](../configs/training/) · [Paired development curves and trajectory metrics](../outputs/training/milestone8/diagnostics/ppo-horizon/comparison.json)

| Training section and initial std | Median lap (s) | Median paired delta versus 200k (s) | Wins vs 200k | Final approximate KL / clip fraction / value loss |
| --- | ---: | ---: | ---: | ---: |
| 1,200 m, 0.012 | 199.3511 | +0.0539 | 0/10 | 0.001456 / 0.1003 / 47.07 |
| 2,500 m, 0.012 | 199.4494 | +0.0336 | 1/10 | 0.001572 / 0.0872 / 45.05 |
| 2,500 m, 0.025 | 199.8279 | +0.4774 | 0/10 | 0.000598 / 0.0176 / 45.60 |

The longer horizon was 0.0284 s faster on the median paired lap than 1,200 m, with six wins and paired changes from −0.1573 to +0.1003 s. The higher exploration run was 0.4303 s slower on the median paired lap than the matched 2,500 m experiment and lost all ten pairs. These single-seed engineering probes support testing a higher-pace initialization. [Paired times](../outputs/training/milestone8/diagnostics/ppo-horizon/paired_lap_times.png) · [PPO training curves](../outputs/training/milestone8/diagnostics/ppo-horizon/training_curves.png)

## First high-speed corrective actor

The first high-speed DAgger actor reached all four development section targets and exited all ten full-circuit traversals between 5,614.62 and 5,616.55 m. The expert and learner both passed approximately 5,451 m at 65 m/s in the default-start run. The learner's heading error was −0.050 rad and the expert's was −0.014 rad. Near 5,500 m the learner requested −0.113 steer against the expert's −0.016, then +0.104 at 5,520 m against the expert's −0.024. Rear utilisation reached 1.0 near 5,559 m, and large steering reversals preceded the right-side off-track exit. At 5,616 m the expert maintained 72.6 m/s with front/rear utilisation peaks of 0.030/0.381. The learner's earlier steering excursion, combined-force saturation and later corridor crossing explain the recurring failure in this mostly mild-curvature interval. [Round-1 development trajectory](../outputs/training/milestone8/evaluation/bc-dagger-pace-280-round1-development/seed_1171.csv) · [Expert trajectory](../outputs/training/milestone8/experts/full/pace-280/seed_1171.csv) · [Failure-site plot](../outputs/training/milestone8/diagnostics/dagger-round1-failure/driving_comparison.png)

Fingerprint-checked replay of the round-1 checkpoint found 170 action-box clips on the pedal and zero on steering. Normalization clipped 157 lateral-speed values, 26 yaw-rate values, 87 heading-sine values and 53 heading-cosine values, with zero forward-speed or geometry clips. These recovery-state symptoms emerged during large lateral transients. The local geometry signal and this form of failure support a targeted recovery comparison before changing preview. [Round-1 inference audit](../outputs/training/milestone8/diagnostics/dagger-round1-limits.json)

The next corrective actor used the same `spa-v1` features and completed nine development laps, including a 154.211 s default lap and a 153.787 s randomized-station circuit traversal. Its successful laps averaged 13.267 s above 250 km/h and gained a median 44.438 s over the matching 200k runs. From a 14.19 m/s reset near 5,719 m, it went from about 20.4 m/s to the low-speed floor under braking, with 4.21 m clearance and 0.001 rad heading error at its last valid state. A 15 m/s reset at 872 m ended about 96 m downstream with both tyre utilisation peaks at 1.0, large heading error and a right-boundary exit. This experiment demonstrated that `spa-v1` can support anticipatory braking and stable full-circuit tracking at substantially higher speeds on fixed Spa. The separate reset failures still limit reliability. [Round-2 development comparison](../outputs/training/milestone8/diagnostics/high-speed-development/comparison.json)

A 32,768-interaction PPO run initialized from that round-2 actor retained the same 9/10 development laps and 3/4 section completion. It was 0.0882 s slower in the median paired success than its initialized actor, with all nine paired laps slower. Valid laps averaged 161.77 km/h, reached a mean per-lap peak of 281.89 km/h and spent 59.391/43.922/30.725/13.343 s above 180/200/220/250 km/h. The shortest successful traversal was 153.869 s and the default-start lap was 154.303 s. The minimum successful lap CG clearance was 1.878 m. Rear utilisation peaks at or above 0.95 appeared in a mean of 0.883 s of control intervals per valid lap. The original controller and 200k neural baseline had no such intervals on full development laps. [Six-policy development metrics](../outputs/training/milestone8/diagnostics/pace-280-development-comparison/comparison.json) · [Speed and control traces](../outputs/training/milestone8/diagnostics/pace-280-development-comparison/driving_comparison.png) · [Paired lap-time changes](../outputs/training/milestone8/diagnostics/pace-280-development-comparison/paired_lap_times.png)

The corrected `spa-v1` actor trained from the 220 km/h expert completed all ten development laps and four sections. It gained 27.931 s on the median paired full lap versus the 200k checkpoint. It spent an average of 11.277 s above 220 km/h with 1.866 m minimum CG clearance over all laps. This supplies independent closed-loop evidence that the present preview supports a reliable step up in pace on the fixed simulator. [220 development comparison](../outputs/training/milestone8/diagnostics/pace-220-development/comparison.json)

A retained checkpoint from the fourth 280 correction round also completed all ten development laps and four sections, with a 154.608 s median and 44.513 s median paired gain over the 200k baseline. It reached 282.036 km/h at its highest recorded body-forward speed. A fingerprint-checked inference replay reproduced all 32,373 development decisions to within 8.95 × 10⁻⁷. Across those decisions the forward-speed and all other observation channels stayed within the normalized limits. The raw Gaussian mean triggered 307 pedal clips and zero steering clips. This result rules out normalization or preview as an inherent barrier to reliable high-speed development laps on the fixed track. The measured rear-grip usage increased to 1.030 s per complete lap of control intervals with a peak at or above 0.95. [Qualified 280 development comparison](../outputs/training/milestone8/diagnostics/qualified-clone-development/comparison.json) · [Qualified checkpoint inference](../outputs/training/milestone8/diagnostics/qualified-280-limits.json)

## Reproduction

Run in the nested FormulaRL repository with the local Windows environment. The first command compares the 42 existing development CSVs and exports the baseline plots. Add more `--evaluation 'Name=directory'` arguments for new model comparisons. The first evaluation defines the reference for paired times. Use a separate output directory for comparisons with a different scenario suite.

```powershell
$python = '.\.venv\Scripts\python.exe'
$m7 = 'outputs/training/milestone7'
$m8 = 'outputs/training/milestone8'
& $python -m scripts.analyze_spa_racing --evaluation "Conventional=$m7/evaluation/controller-development" --evaluation "DAgger 2=$m7/evaluation/dagger-2-best-development" --evaluation "PPO 200k=$m7/evaluation/dagger-ppo-200k-final" --training "PPO 200k=$m7/ppo-dagger-2-progress-200k/tensorboard" --output "$m8/diagnostics"
& $python -m scripts.probe_spa_racing_limits --checkpoint "$m7/ppo-dagger-2-progress-200k/checkpoints/final-000000200704" --evaluation "$m7/evaluation/dagger-ppo-200k-final" --output "$m8/diagnostics/limits.json"
```
