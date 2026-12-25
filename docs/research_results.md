# Research results

The current driver is the policy trained on 26 circuits, under [Hairpins, more circuits and
hidden grip](#hairpins-more-circuits-and-hidden-grip). It has no fresh independent
qualification on Spa, but completed every lap on the twelve of 16 sealed invented circuits that
could be planned. Every section names its track file and car, because lap times from different
ones cannot be compared.

The limit controller and the policy distilled from it are described first. The last
sections record the earlier M10 to M13 work. Its learned reference is the M11B PPO at 12,976,128 steps with the M10B target
profile, and its numerical reference is M13D on the M13C profile.

## Driving at the tyre limit

Earlier plans capped acceleration, braking and lateral acceleration at 10, 15
and 18 m/s² and used 82% of the tyre. Those ceilings set the lap time. On the
unchanged M13C line, the project's speed solver gives a flying lap of 126.9 s
with them, 120.9 s with the ceilings removed and 115.7 s at 90% tyre use. The
M13D controller loses the car at Raidillon on every plan without the ceilings,
so a faster plan also needed a new controller.

- The [minimum-time planner](../formularl/spa_minimum_time.py) optimizes the line
  for lap time by sequential linear programming, subject to the tyre envelope.
  It charges cornering tyre drag to the drive force, limits lateral jerk and must
  pass the existing geometry and force audits.
- The [limit controller](../formularl/limit_controller.py) computes the steering
  and slip trim along the plan and applies periodic LQR feedback scheduled on
  station and speed. The pedal is limited to the grip left by cornering.
- The [vectorized simulator](../formularl/batch_env.py) reproduces the scalar
  one to about 1e-11 in state. All results below come from the scalar simulator.
- [Distillation](../formularl/limit_imitation.py) trains the policy by online
  DAgger on 1.97 million decisions, about five minutes on a laptop GPU.

| Protocol | M13D | Selected PPO | Limit controller | Distilled policy |
| --- | ---: | ---: | ---: | ---: |
| Development laps | 10/10 | 10/10 | 10/10 | 10/10 |
| Development sections | 16/16 | 16/16 | 16/16 | 16/16 |
| Development median lap (s) | 133.063 | 132.800 | 116.002 | 115.791 |
| Recovery starts | 61/64 | 58/64 | 64/64 | 64/64 |
| Independent laps | — | — | 10/10 | 10/10 |
| Independent sections | — | — | 30/30 | 30/30 |
| Independent median lap (s) | — | — | 116.030 | 115.851 |

The policy beat its teacher on all 20 paired laps, by 0.08 to 0.27 s. Its
smallest boundary clearance on laps and sections was 1.65 m. The controller also
completed the seven-section screen with at least 1.74 m clearance, against 0.37 m
for M13D. The certified flying lap is 113.75 s. Evaluated laps also include
the launch from low speed.

Controller and planner settings were tuned on Spa, including the development
protocol. The [independent protocol](../configs/training/spa_limit_independent.toml)
was drawn before any driver ran on it and was not used for tuning. It covers new
starts on the same circuit, car and plan.

Two checks bound the result. A 2.5 ms physics step changes lap time by less than
0.1 ms. Scaling both tyres' friction without telling the driver gives the
following, over the ten development laps in the vectorized simulator.

| Grip | Limit controller | Distilled policy |
| ---: | ---: | ---: |
| 103% | 10/10, 115.96 s | 10/10, 115.77 s |
| 97% | 10/10, 116.07 s | 10/10, 115.89 s |
| 95% | 9/10, 116.89 s | 10/10, 116.79 s |
| 94% | 6/10, 116.82 s | 10/10, 118.09 s |
| 93% | 0/10 | 1/10, 119.05 s |

The tyre and downforce values are priors with larger uncertainty than this
margin, so the lap times hold for the modelled car only. A plan at 97% tyre use
completed the development protocol at 115.241 s and was not tested further. A
98.5% trial failed most laps.

### PPO fine-tuning

A 40-million-step PPO run from the distilled policy did not improve it. On the
development protocol the saved checkpoints ranged from 115.788 s to 116.129 s
through 35 million steps, against 115.791 s at the start. The final one reached
115.631 s but left the track in one of 26 cases. The smallest wall clearance on
check laps fell from 1.67 m to 0.95 m by 35 million steps. The distilled
policy remains the selected one.

## Correcting the car in fast corners

The longitudinal calibration left tyre and downforce values at their priors.
[A comparison with 2025 qualifying telemetry](../scripts/fit_cornering.py) shows
the cost. La Source and the Bus Stop agree, but the calibrated car takes
Raidillon at 230 km/h against 312 measured, and Pouhon at 209 against 295.

The [cornering profile](../configs/formula_vehicle_spa_cornering.toml) raises
downforce area and tyre friction and leaves straight-line resistance unchanged.
The table gives the speed error where DRS is closed. The holdout laps were
opened once, after selection.

| Profile | Calibration (km/h) | Development (km/h) | Holdout (km/h) |
| --- | ---: | ---: | ---: |
| Calibrated | 31.58 | 31.18 | 31.71 |
| Cornering | 13.88 | 14.42 | 14.45 |

Downforce and friction trade off: 5.0 m² with 2.05 fits almost as well as 6.0 m²
with 1.87, so only their combination is identified. Cornering stiffness is three
times the old prior and sat at the edge of the scan. Corner minimums remain
about 8 km/h slow. The fit uses the same circuit it is judged on.

The minimum-time plan, controller and distillation were repeated on this car at
95% tyre use. The certified flying lap is 103.280 s.

| Protocol | Limit controller | Distilled policy |
| --- | ---: | ---: |
| Development cases | 26/26 | 26/26 |
| Development median lap (s) | 105.623 | 105.551 |
| Recovery starts | 64/64 | 64/64 |
| Independent cases | 40/40 | 40/40 |
| Independent median lap (s) | 105.623 | 105.509 |
| Development laps at 94% grip | 10/10 | 10/10 |

Those laps start at about 15 m/s. One [flying lap](../configs/training/spa_flying_lap.toml)
between finish line crossings, entered at 62 m/s, takes the policy 103.418 s on
this car and 113.642 s on the calibrated one.

The smallest clearance of the policy on independent laps was 1.65 m. A 2.5 ms
physics step changes its lap time by less than 0.1 ms. Real qualifying laps
integrate to about 100.9 s and use DRS, which stays closed in this comparison.
A 98% plan certifies at 102.183 s, but the controller then completes 7/10 laps at
97% grip and none at 94%, so the 95% plan is kept.
Compare drivers within one profile only.

## Opening the rear wing

With `drs = true` the wing opens in the two zones where the calibration laps
opened it, 1604.5 to 2294 m and 6815 to 263 m through the start line. Braking
closes it. The planner, controller and both simulators share this rule. It is off
by default, and the closed-wing policy still reproduces its flying lap exactly.

| Same car, 95% tyre use | Wing closed | DRS |
| --- | ---: | ---: |
| Certified flying lap (s) | 103.280 | 102.858 |
| Policy, finish line to finish line (s) | 103.418 | 102.988 |
| Policy, development median (s) | 105.551 | 105.151 |
| Policy, independent median (s) | 105.509 | 105.135 |

The DRS policy completed 26/26 development, 64/64 recovery and 40/40 independent
cases, and 10/10 laps at 94% grip. The controller that taught it completed only
8/10 at 94%, against 10/10 with the wing closed.

The plan gains 0.31 s on Kemmel and 0.10 s on the main straight. Its speed late in
each zone is within about 2 km/h of the median qualifying lap (334 against 336 on
Kemmel). Most of the remaining 1.9 s to that lap is elsewhere: 0.52 s just after
Raidillon, which the car takes at 270 km/h against 304 measured, 0.47 s from La
Source to Raidillon and 0.38 s from 4300 to 5300 m. The next section corrects
the Raidillon part.

## Carrying speed up Raidillon

All results above come from a speed solver that accepted only speeds the engine can
hold. No car holds 310 km/h up the 15% climb. Qualifying laps arrive at 314 and
lose about 10 km/h on the way up, while the planner braked to 262 first.
Minimum-time plans may now slow down at full power. The car is unchanged.

| Same car with DRS, 95% tyre use | Before | After |
| --- | ---: | ---: |
| Certified flying lap (s) | 102.858 | 102.140 |
| Policy, finish line to finish line (s) | 102.988 | 102.268 |
| Policy, development median (s) | 105.151 | 104.545 |
| Policy, independent median (s) | 105.135 | 104.421 |
| Policy speed at 1200 m, 304 measured (km/h) | 269 | 292 |

The policy completed 26/26 development, 64/64 recovery and 40/40 independent cases.
At 94% grip it completed 9/10 laps, against 10/10 before, and its smallest
development clearance fell from 1.66 to 0.90 m.

The cornering comparison used the same solver. With the correction, the unchanged
cornering car's speed error falls from 13.88 to 11.79 km/h on calibration laps and
from 14.42 to 12.28 on development laps. A repeated parameter scan ranks it within about
2% of the best loss, so its parameters were kept. The holdout was not reopened.

The car still loses about 10 km/h to the measured laps here. The plan bends to an
8.7 per km curvature near 1120 m, which at the measured speed needs 6.4 g. The track
edges there are an assumed 6 m from a centreline that follows telemetry, so this
gap is not evidence for more grip.

## Measured edges from 4340 to 5410 m

Most of this section had assumed edges, 6 m either side of the telemetry line. The
2024 aerial photograph shows both white lines, up to about 5 m from those edges.
They were traced into a second track file, `spa_v2.npz`. The car is unchanged.

The lap above does not survive the correction. Between 4300 and 5420 m its centre
was beyond a white line for about 39 m of track, by up to 0.96 m.

| Same car with DRS, 95% tyre use | Assumed edges | Measured edges |
| --- | ---: | ---: |
| Certified flying lap (s) | 102.140 | 102.706 |
| Policy, finish line to finish line (s) | 102.268 | 102.840 |
| Policy, 4300 to 5300 m, 15.63 measured (s) | 16.00 | 16.63 |
| Policy, development median (s) | 104.545 | 105.085 |
| Policy, independent median (s) | 104.421 | 105.027 |
| Development laps at 94% grip | 9/10 | 8/10 |

The policy completed 26/26 development, 64/64 recovery and 40/40 independent cases,
and 10/10 laps at 97% grip.

The plan keeps the tyres 0.5 m inside measured paint and further inside assumed
edges. Two diagnostic plans relaxed this over the whole lap. Neither was driven.

| Closest the plan may come to measured paint | Lap (s) | 4300 to 5300 m (s) |
| --- | ---: | ---: |
| Tyres 0.5 m inside | 102.706 | 16.63 |
| Tyres on the line | 102.264 | 16.43 |
| Car centre on the line | 100.789 | 16.01 |

Real drivers may put two wheels over the line and use the kerbs. The simulator had no
kerb surface at this point, so the last row is an indication and not a lap time.

## The whole track measured

The remaining edges were traced on the same photograph into `spa_v3.npz`, so no assumed
width is left. The car is unchanged. The lap of 102.840 s above does not survive this
either: its centre was beyond a real white line for 482 m, by up to 3.1 m.

The track file also lists 40 kerbs. The plan may put the tyres up to 0.6 m past a line
that has one, which plans the centre of the car at least 0.55 m inside. On this
track file the simulator treats kerbs as flat asphalt.

| Certified flying lap at 95% tyre use | Lap (s) |
| --- | ---: |
| First plan, on an earlier build of the file | 106.561 |
| After the planner corrections below | 105.110 |
| Tyres up to 0.3 m onto measured kerbs | 104.064 |
| Tyres up to 0.6 m onto measured kerbs | 103.620 |

The planner lost time to its own numerics. It narrowed the road wherever an edge moved
quickly, slowed the whole lap for a force excess at one spot and used a speed grid too
coarse for short corners. All three are fixed without relaxing an audit.

The limit controller had an error in its brake budget: it used the rear cornering force
from before braking unloads the axle, so it braked too little and ran wide. It now also
slows down when the car drifts away from the line and is about to use up the road.

| Same car with DRS, 95% tyre use | Policy |
| --- | ---: |
| Finish line to finish line (s) | 103.938 |
| Development cases | 26/26 |
| Development median lap (s) | 106.186 |
| Recovery starts | 63/64 |
| Independent cases | 39/40 |
| Independent median lap (s) | 106.338 |
| Development laps at 94% grip | 9/10 |
| Random 500 m starts, vectorized simulator | 2044/2048 |

The [independent protocol](../configs/training/spa_measured_independent.toml) was drawn
new for this track. An earlier policy, trained before the drift correction, was run on
it first and completed 40/40, one of them with 0.04 m to spare. That same case fails
here. The choice between them used development cases only: recovery starts (63 against
62) and random starts (4 failures against 8). Twice as much training gave 61/64.
The policy now drives much closer to the edges, so this is less of a safety margin than
the 1.65 m of earlier laps.

### Against qualifying laps

The [comparison script](../scripts/compare_telemetry.py) aligns laps by station. The policy
loses 3.19 s to the median of twelve measured laps. It is within 0.1 s through
Raidillon, Kemmel, Malmedy, Pouhon and Blanchimont. The largest losses are in slower corners:

| Section | Lost (s) | Slowest point, measured (km/h) | Policy (km/h) |
| --- | ---: | ---: | ---: |
| Bruxelles | 0.55 | 124 | 115 |
| Les Combes | 0.46 | 172 | 153 |
| La Source | 0.45 | 84 | 66 |
| Campus | 0.41 | 173 | 147 |
| Bus Stop | 0.40 | 77 | 68 |

With all of the tyre used, the same car on this line would still lose 1.4 s. The rest is
the 5% reserve and tracking.

Grip was fitted again with the measured edges, on speeds only. The unchanged car fits
this track better than `spa_v1.npz`. On the same 8 m grid, each with its own planned line,
the robust loss is 106 against 114 on calibration laps and 107 against 121 on
development laps. That supports the new edges independently of the photograph. The best
other combination, 5.5 m² with friction 2.0, lowers the development loss by a further
2.7%. Friction and downforce still trade off, so the car was not changed.

## The measured road surface

The slow corners above were the largest loss, and a part of it came from the flat road. In
`spa_v4.npz` height, crossfall and kerb profiles come from the
[2022 LiDAR returns](track_reconstruction.md#loading-and-querying). Corners are banked
about 3 to 8% towards the inside, La Source by about 8%. The edges are those of `spa_v3.npz`.

The comparison itself also had an error. The feed reports speed about 0.10 s later than
position, a delay found from kinematics alone. Correcting it lowers the RMS speed
difference of the same car from 12.1 to 9.7 km/h.

| Same line, delay corrected | Friction | Ideal lap, wing closed (s) | Robust loss, calibration / development |
| --- | ---: | ---: | ---: |
| Flat road | 1.87 | 102.660 | 70 / 71 |
| Flat road | 1.80 | 103.918 | 89 / 88 |
| Measured surface | 1.87 | 100.496 | 59 / 66 |
| Measured surface | 1.80 | 101.729 | 56 / 59 |

The surface explains the speeds better at the same friction, though the delay mattered
more: without it the first row reads 98 / 100. The best friction is lower with banking,
so the [banked profile](../configs/formula_vehicle_spa_banked.toml) sets 1.80 and changes
nothing else. It was selected on calibration laps.

Kerbs now act on the car. Each wheel pair on a kerb feels the measured slope, weighted by
its share of the load, and the planner avoids parts higher than 5 cm. Three things are
assumed: that limit, a kerb grip equal to asphalt, and no bounce or suspension. The driver
below still completes 64/64 laps with kerbs at 80% of asphalt grip, 0.05 s slower, and
0/64 at 60%.

| Lap from the finish line (s) | 95% tyre use | 97% tyre use |
| --- | ---: | ---: |
| Certified plan without kerbs | 103.873 | |
| Certified plan with kerbs | 102.492 | 101.801 |
| Limit controller | 102.843 | 102.216 |
| Policy, 256 × 256 network | 102.785 | 102.146 |
| **Policy, 512 × 512 network** | **102.841** | |

### Which policy, and why

| Development tests | 97%, 256 | 95%, 256 | 95%, 256, wide starts | 95%, 512, wide starts |
| --- | ---: | ---: | ---: | ---: |
| Development cases | 26/26 | 26/26 | 25/26 and 26/26 | 26/26 |
| Recovery starts | 63/64 | 63/64 | 63/64 twice | **64/64** |
| Laps at 94% grip | 1/10 | 10/10 | 9/10 and 10/10 | 10/10 |
| Failed random starts of 2,048 | 14 | 7 | 12 and 9 | 8 |

At 94% grip the numerical controller also completes only 1/10 on the 97% plan, so that is
a limit of the plan and not of learning. All other failures of the learned driver came
from starts its teacher survives. They begin too fast or off the line at La Source, where
training only used slow starts. Covering those starts helped only with a larger network.
Restarting training cars shortly before their failures gave nothing measurable.

The selected policy then completed **39/40** of an
[independent protocol](../configs/training/spa_surface_independent_v2.toml) drawn after the
selection, with 10/10 laps and a median of 105.230 s. The controller fails the same case,
which reaches the La Source apex at 105 km/h where the plan has 70. An
[earlier draw](../configs/training/spa_surface_independent.toml) had narrower starting
ranges by mistake. The 256 policy completed 38/40 of it and the controller all 30 sections.

A search over pedal and steering sequences shows that the failed start can be saved.
Limiting front slip, limiting yaw rate and giving the brakes priority were each tried on
2,048 other overspeed starts. None beat the 616 failures of the unchanged controller, so
saving such starts probably needs a driver that plans ahead. This weakness is unresolved.

| Section, against twelve qualifying laps | Lost on `spa_v3.npz` (s) | Lost now (s) | Slowest point, measured / now (km/h) |
| --- | ---: | ---: | ---: |
| Bruxelles | 0.55 | 0.36 | 124 / 120 |
| Campus | 0.41 | 0.26 | 173 / 154 |
| Les Combes | 0.46 | 0.25 | 172 / 162 |
| La Source | 0.45 | 0.23 | 84 / 68 |
| Bus Stop | 0.40 | 0.21 | 77 / 74 |
| Whole lap | 3.19 | 2.04 | |

The two columns differ in road surface, car friction and driver, so the gain cannot be
assigned to one of them.

At Campus and Speakers corner the measured minimum needs almost the whole legal width, with
the centre of the car over the white line. The simulator ends a lap there and that rule
was not changed.

## Other circuits

The [track builder](../scripts/build_provisional_track.py) makes other circuits from the
published centrelines and widths of the
[TUM racetrack database](https://github.com/TUMFTM/racetrack-database). On Spa its edges lie
a median 0.4 to 0.7 m from the traced ones and its road is 0.85 m too narrow. These circuits
have no measured crossfall or kerbs, and all but Silverstone are flat. Lap times on them
compare drivers and do not predict real laps.

Silverstone also uses twelve 2025 qualifying laps for position, height and DRS zones. The
plan takes 89.117 s where the measured laps have a median of 85.5 s. With DRS closed it is
8.6 km/h too slow on average, mostly in slow and medium corners, as Spa was before its
crossfall was measured. Missing crossfall is a likely cause but not a tested one, and the
published widths are not surveyed. An earlier version with an assumed 12 m road gave 86.166 s with a
car of higher friction, which was closer by accident. The table below used this track. A
later section adds measured height and crossfall.

Three questions are kept apart. Every driver gets a plan computed offline for the circuit,
so the learned driver generalizes in driving and not in finding the line.

The policy was trained on Spa, Austin, Hockenheim, Melbourne, Sakhir, São Paulo and Sepang
together, with 128 cars on each. The four fresh circuits were picked before the last policy was
trained and opened once after it was selected: Brands Hatch, Moscow, Nürburgring and Sochi. Each driver starts
64 laps and 512 sections of 500 m at random places on every circuit, in the vectorized
simulator. The [random-start script](../scripts/evaluate_random_starts.py) repeats this.

| Laps completed without training there | Four fresh circuits | Zandvoort | Silverstone | Yas Marina |
| --- | ---: | ---: | ---: | ---: |
| Numerical controller | 256/256 | 64/64 | 64/64 | 64/64 |
| Policy trained on Spa only | 0/256 | 0/64 | 0/64 | 0/64 |
| Policy trained on seven circuits | 73/256 | 64/64 | 64/64 | 0/64 |
| **The same, with mirrored samples** | **256/256** | 64/64 | 62/64 | 0/64 |

On the fresh circuits the last policy also completes 2,046 of 2,048 sections, like the
controller, and its median laps are within 0.2% of the controller's or faster.

Mirroring came from the failures at Yas Marina. Its hairpins turn left, while every tight
hairpin in training turns right, so the policy saw curvatures outside its training range.
The car is symmetric, so each decision is now also learned reflected. That fixes all but
one corner at Yas Marina, which still stops every lap. Yas Marina served development from
then on and is no independent evidence. Silverstone and Zandvoort had been seen once, and
all of these circuits have now been opened.

Learning other circuits had no measurable cost on Spa. The last row is not an independent qualification, because the protocol had been
opened for the policy in the middle column. The failed case is the same.

| On Spa | Trained on Spa | Seven circuits, mirrored |
| --- | ---: | ---: |
| Finish line to finish line (s) | 102.841 | 102.787 |
| Development cases, recovery starts | 26/26, 64/64 | 26/26, 64/64 |
| Laps at 94% grip | 10/10 | 10/10 |
| Failed random starts of 2,048 | 8 | 6 |
| Cases of the opened v2 protocol | 39/40 | 39/40 |
| Lost to the median qualifying lap (s) | 2.04 | 1.99 |

Training needs a certified plan. The builder now tries less smoothing where a narrow road
leaves its reference curve, and the planner starts from a linear program where its first
corridor was empty. That adds Montreal, Spielberg, Budapest, Catalunya, Mexico City and
Oschersleben. Monza, Suzuka, Shanghai and Norisring remain unsupported. No check was relaxed.

### Twelve training circuits

At the failing corner of Yas Marina the policy asked for a third of the steering of its
teacher, although no single input was out of range. That pointed to combinations it had
never seen. The next policy trained on twelve circuits, 64 cars on each: the seven above,
Zandvoort and the four that had been fresh. Silverstone and Yas Marina stayed development
circuits. Eight new ones were sealed. Monza and Shanghai turned out to be unsupported, and
the other six were opened once, after this policy was chosen. The start seed had been used
on the development circuits. All six are now development circuits as well.

| Completed, of 64 laps and 512 sections | Twelve circuits | Seven circuits | Controller |
| --- | ---: | ---: | ---: |
| Yas Marina (development) | 64, 512 | 0, 448 | 64, 508 |
| Silverstone (development) | 64, 512 | 64, 512 | 64, 512 |
| Montreal (sealed) | 64, 510 | 0, 406 | 63, 505 |
| Spielberg (sealed) | 64, 512 | 64, 512 | 0, 457 |
| Budapest (sealed) | 64, 510 | 64, 511 | 64, 512 |
| Catalunya (sealed) | 64, 512 | 64, 509 | 64, 512 |
| Mexico City (sealed) | 0, 411 | 0, 450 | 0, 449 |
| Oschersleben (sealed) | 64, 512 | 64, 512 | 64, 512 |
| **All sealed laps** | **320/384** | 256/384 | 255/384 |

All checkpoints are kept, and the viewer offers this one as well.

It costs a little elsewhere. The median lap at Silverstone is 89.930 s instead of 89.365 s.
On Spa it laps in 102.763 s and completes all 64 recovery starts, but 25 of 26 development
cases (one misses by 1 mm), 9/10 laps at 94% grip and all but 9 of 2,048 random starts,
where the earlier policy failed 0, 0 and 6.

At Mexico City every driver fails. The plan asked for an 11.6 m radius, more lock than the car
has left once it understeers, because the planner had no steering limit. It now keeps
0.12 rad in reserve, a radius of about 15 m, and lap times barely change. With new plans the
controller completes 62/64 laps at Mexico City but only 43 at Montreal, still none at
Spielberg, and the policy still none at Mexico City. These runs came after the opening and are
development. The controller's trim solver also stalls in hairpins. Interpolating over
stalled points helped Spielberg and Montreal and broke Mexico City, so it was dropped. The
next section repairs the solver.

### Hairpins, more circuits and hidden grip

The controller feeds forward the steering of a steady turn, solved for every 4 m and several
speeds. The solve started from a car without slip. In hairpins it stalled at the kink of the
force ellipse or ended at full lock. On each of six circuits checked, 102 to 226 of the 5,500 to
12,200 solved points had no valid answer. It now starts from inverted tyre curves, and only
three points on Spa keep a small residual. Of 24
laps from random starts the controller completes 24 instead of 0 at Spielberg, 24 instead of 13 at
Montreal and 24 instead of 23 at Mexico City. High-speed circuits are unchanged or
slightly faster. A car that is also too fast now splits tyre force between braking and turning.

A policy learns what its teacher does, so a new one was distilled. Twelve circuits were not
enough: that policy completed 2 of 64 laps at Montreal and 1 of 64 at Yas Marina. The builder
therefore also invents circuits. `multi26` learned the twelve real ones and 14 invented ones.
`multi26-grip` continued from it on roads with hidden grip. Its teacher slows down for what a
driver could know of the road, and the policy reads the same target speeds.

| Dry road, 64 laps and 512 sections per circuit | `multi26-grip` | `multi26` | `multi12` | Controller |
| --- | ---: | ---: | ---: | ---: |
| Laps on eight development circuits | 512/512 | 511/512 | 448/512 | not repeated |
| **Laps on twelve sealed circuits** | **768/768** | not run | 548/768 | 768/768 |
| Sections on the sealed circuits | 6,143/6,144 | not run | 5,865/6,144 | 6,144/6,144 |

None of these circuits was used for training. The eight are Montreal, Spielberg, Mexico City,
Budapest, Catalunya, Oschersleben, Yas Marina and Silverstone, and served selection. For
`multi12` this row counts the plans of its own evaluation. The sealed ones were opened once.
They share no geometry or plan with training, but come from the same generator as the invented
training circuits, so they show less than twelve new real ones would.

**Four of the 16 sealed circuits were never driven**, because the planner found no line that the
car can steer. It needs a radius of 15.4 m, and the best line had 15.0 m for seed 9000, 14.5 m for
9001, 15.1 m for 9007 and 15.0 m for 9009. These have the tightest hairpins, so the test leaves
out the hardest circuits, and 768 of 768 holds only for circuits with a plan. Of the 20
circuits invented for training, six failed in the same way. All drivers need such a plan.

| On Spa, exact simulator | `multi26-grip` | `multi26` | `multi12` | Controller |
| --- | ---: | ---: | ---: | ---: |
| Finish line to finish line (s) | 102.815 | 102.721 | 102.763 | 102.782 |
| Development cases | 26/26 | 26/26 | 25/26 | 26/26 |
| Recovery starts | 63/64 | 63/64 | 64/64 | 63/64 |
| Laps at 94% grip | 10/10 | 10/10 | 9/10 | not repeated |
| Failed random starts of 2,048 | 4 | 5 | 9 | not repeated |

Recovery got slightly worse at one place. The lost start stands 2.9 m off the line near the
apex of La Source, at 21.6 m/s with straight wheels, and leaves the road by 2 to 5 cm. Before the
repair the controller completed it with 0.53 m to spare. With 1,024 random starts between 300 and
400 m it now completes 976 instead of 994: it loses 33 and gains 15. All 33 start
2.1 to 3.0 m off the line at stations 335 to 348 m. Over the whole lap it completes 1,022 instead
of 1,021. The cause is the repaired feedforward and not the new split between braking and turning,
because the start also fails without the split. It was not fixed.

## Silverstone with measured height

Silverstone now takes height and crossfall from the 1 m LiDAR model of the Environment
Agency. It agrees with the height of the telemetry to a standard deviation of 0.08 m. The
median crossfall is 1%. The plan falls from 89.117 s to 88.743 s, so missing crossfall was a
cause of the gap to the measured 85.47 s, but a small one.

Telemetry of twelve real laps shows where the rest is lost. Their median is 85.42 s by the
speed data, 3.32 s faster than the plan. Speeds compared at equal stations account for 2.88 s
of it. The remainder comes from the longer path of the planned line and from integrating median
speeds. The largest losses are 0.79 s from 1780 to 2070 m, where it corners at 146 and not 181
km/h, 0.58 s from 3525 to 4815 m and 0.52 s in the first 975 m.

- **The published edges do not fit the telemetry.** The measured cars leave them on 8.5% of the
  lap, by up to 4.5 m. A road 0.42 m wider on each side gives 88.069 s and one 1.02 m wider
  87.477 s, but the corner at 2010 m still loses 0.72 s. There the shape is probably wrong and
  not only the width. The positions are less exact than a survey, so this is no proof.
- **There is no sign of a larger rear wing.** With DRS closed the drag area fitted to telemetry
  is 1.321 m² at Silverstone (95% interval 1.279 to 1.333) and 1.320 m² on Spa, against 1.318
  m² in the model.
- **DRS is modelled too strong for this wing.** Opened, it fits 1.232 m² at Silverstone and
  1.054 m² on Spa, against 1.034 m². The model is therefore too fast on straights, 337 against
  319 km/h, and hides part of the loss in corners.

Nothing was changed. Assumed widths would only fit the lap time. The next step is to trace the
edges from imagery, as for Spa.

## Driving for the grip that is there

The [adaptive driver](../formularl/adaptive_driver.py) solves speed profiles for seven grips on
one line and estimates the grip from how the car responds. It is never told the grip. Every
decision is compared with predictions for several grips and tyre stiffnesses, and a Bayes
filter keeps a probability for each. It remembers the last lap by stretches of 20 m and
plans its braking for the next 320 m. While it is too fast or drifting out, it simulates its
own driving and tries other steering and braking.

The adaptive policy combines this with learning. The policy under
[Hairpins, more circuits and hidden grip](#hairpins-more-circuits-and-hidden-grip) reads the
target speeds that the belief suggests. The predictive controller takes over while the car is
more than 4% too fast or drifting out, and for up to two seconds after. In four dry runs at
Montreal it never did. On the slippery roads below it made 5% of the decisions at Montreal and 11%
at Budapest. Averaging the actions of two controllers was tried and loses the car in hairpins.

The hardest test gives each car six hidden stretches of 80 to 250 m with 12 to 28% less grip.
Cars start at random places and drive two laps. The first three circuits served development,
12 cars each. The last column is the twelve sealed circuits with a plan, four cars each, opened
once after everything was fixed. All drivers follow 95% plans and meet the same roads. The previous
adaptive driver ran on the repaired controller.

| Cars that finish both laps | Montreal | Budapest | Spa | Sealed circuits |
| --- | ---: | ---: | ---: | ---: |
| Fixed controller | 3/12 | 0/12 | 2/12 | 6/48 |
| Previous adaptive driver | 9/12 | 4/12 | 5/12 | not run |
| Adaptive driver | 10/12 | 7/12 | 6/12 | 40/48 |
| Policy with belief only | 9/12 | 4/12 | 5/12 | not run |
| **Adaptive policy** | **11/12** | **8/12** | **8/12** | **44/48** |

Adapting clearly beats the fixed controller. The lead of the adaptive policy over the numerical
adaptive driver is not proven: 44 against 40 of 48 can be chance (Fisher's exact test, p =
0.36), and so can 27 against 23 on the development circuits (p = 0.44). The takeover was added
after seeing 18 of 36 development runs finish without it. Seven of the nine runs that the
adaptive policy still loses there end on the first lap, before it knows the road. An adaptive
driver that was given the grip map finished 12 of 12 at Montreal.

How much a driver doubts an unknown road is a choice. With a doubt of 0.3 instead of 0.9 the
adaptive driver finished 13 of these 36 development runs instead of 23. The doubt costs time
until the road is known: 1.6 to 2.9 s on a dry first lap and 0.3 to 0.5 s on the second. A
single flying lap on Spa therefore takes the adaptive driver 106.122 s and the adaptive policy
107.658 s, where the plain policy needs 102.765 s. These are the recorded laps of the viewer,
which start elsewhere than the protocol lap above. The previous version, which trusted the plan,
took 102.203 s.

The model of the numerical adaptive driver may be wrong. With 20% softer tyres, 10% less
downforce or 6% more mass than modelled, 8 of 8 cars finished each time on a dry Spielberg, at
a doubt of 0.3. Without the stiffness estimate, soft tyres looked like poor grip and cost 13 s
a lap. With three times the assumed sensor noise 8 of 8 finished, after 1 of 8 without a state
filter. The adaptive policy was not tested with wrong models or noise. One decision takes a
median 34 to 38 ms of the 50 ms available, and up to 4% take longer.

### The first adaptive driver

The version before this one solved speed profiles for several
grips on one line and estimated the grip from how the car responds. It started from the 97%
plan, which the fixed controller cannot drive on a poorer road. Spa, 24 full laps from
random starts, mean times:

| Grip, not told to the driver | Adaptive, 97% plan | Fixed controller, 95% plan |
| --- | ---: | ---: |
| 100% | 24/24, 102.520 s | 24/24, 103.102 s |
| 94% | 24/24, 106.138 s | 24/24, **104.430 s** |
| 85% | 17/24 | 0/24 |

The fixed controller is faster at 94% because its reserve just covers that loss. On the 97%
plan it completes 5 of these 24 laps. A flying lap takes the adaptive driver 102.203 s on Spa
and 88.273 s at Silverstone, where the fixed controller needs 88.857 s on its 95% plan.
Straights reveal no grip, so a first corner on a very poor road can still be too fast: from
the timing line at Spa with 88% grip it leaves the road at La Source.

It also looks 2.5 s ahead when it is too fast and changes its braking or steering if it would
leave the road. On the 95% plan with 1,024 starts at 1.05 to 1.6 times the planned speed,
failures fell from 180 to 153. It saved 30 and lost 3. A slower setting saved more, but could
not keep up with real time. Half of these starts had been used to compare settings. The
estimate trusts the vehicle model. With 10% less downforce than modelled it settled near 95%
grip and completed 94/96 sections, against 92/96 for a driver that assumes full grip. No state
noise was tested. All of these are development runs on Spa.

## Two cars

A small [experiment](../formularl/racing.py) puts two cars on one road. The car behind loses
drag and downforce, and touching ends the race. Drag follows
[simulations of a 2017 car](https://www.mdpi.com/1996-1073/13/19/5183), 21% less one length
behind and 14% at two. Downforce follows the FIA figures for 2022 cars
[published by The Race](https://www.the-race.com/formula-1/exclusive-new-data-f1-aero-losses-ruining-close-racing),
15% less at 10 m and 5% at 20 m. These describe the original design of 2022. The same source gives
35% and 20% for the cars of 2025, which the simulated car is fitted to, so its wake is too weak.
Closer than 10 m the loss is extrapolated, up to 45% below 5 m, and the width of the
wake is assumed. Only the vectorized simulator has a wake. Contact is checked every 50 ms and
has no physical effect. The measurements end a race there.

The driver sees only the position and speed of its rival. It simulates staying behind, going
left and going right at several paces, against the rival's present and its lowest pace. It
changes sides while braking only if every other choice fails. Behind a car with 95% of its pace, 21 of 24 races of 100 s on
Spa stayed clean, without contact, and one pass succeeded. Before the rule about braking, and
with 0.2 m less room to the edges, 16 were clean, with four contacts and four passes. In shorter races of 30 s a driver that ignores
its rival failed in 12 of 12 and an earlier version of this one in 1 of 12. That version passed four
times in 12 races with slipstream and once without, too few to show an effect (p = 0.32). Races
repeat exactly. This is no racing driver yet. The car in
front does not defend, and nothing was learned.

## What the simulator supports

The periodic fit achieved 0.07159 m pooled 3D error on three withheld laps
from the same telemetry session. The feed snaps cars to a stored path, so this
measures how well that path is reproduced and not how accurate the road is. A separate map registration had 2.579 m
withheld XY RMS error. Those quantities describe different uncertainties.
Only 28.76% of the provisional corridor (42.4% in `spa_v2.npz`, 98.6% in `spa_v3.npz`) uses paired paint
observations. The [geometry evidence](track_reconstruction.md) cannot confirm
the complete race-day road.

On the two withheld sprint qualifying laps, powered acceleration RMSE fell
from 1.377 to 0.303 m/s². The strict samples all used open DRS. The
[calibration](vehicle_dynamics.md) gives much weaker evidence for closed-wing
performance, braking and lateral limits.

The conventional controller completed a 200.601202 s default lap and
repeated its recorded trajectory exactly. Its conservative speed ceiling and
force margins make this a useful implementation check.

## Learning before plan conditioning

The protocols changed between studies. Compare drivers within a protocol.

| Study | Finding |
| --- | --- |
| M7 | Pure PPO reached only 54.94% peak median progress in the extended legacy run. A recovery clone completed a 199.875902 s lap. DAgger round 2 completed five reserved laps. Its PPO child reached 199.330763 s on development starts. |
| M8 | The 280 km/h clone and PPO child each completed 3/6 primary reserved laps and 0/2 sections. The corrected 220 clone completed 6/6 laps and 2/2 sections on a separate fallback suite, median 170.714694 s. |
| M9 | Braking correction gained 0.252113 s on paired development laps. The 280 actor completed ten independent laps but failed one of six sections near the chicane. The corrected 220 retained its earlier fallback status. Both fresh and fitted critic PPO finals regressed. |
| M10A | The steering-regularized fit failed closed-loop screening. A lower held-out imitation loss did not establish stability. |
| M10B | A rear traction reserve improved acquisition. High-speed steering concerns kept the pace-280 selection blocked. The unpaced 14 m/s² plan provided a faster development reference. |

## Matched development laps

All three drivers used the same original unpaced plan and completed 10/10
laps and 16/16 sections. A negative paired delta means PPO was faster.

| Driver | Median lap (s) | Paired median PPO minus driver (s) | PPO wins |
| --- | ---: | ---: | ---: |
| M11B PPO | 132.799668 | 0 | — |
| M11A DAgger round 2 | 133.779610 | −0.960 | 10/10 |
| M10B numerical driver | 133.565741 | −0.841 | 9/10 |

The fastest selected PPO lap was 131.357815 s on seed 2103. Its biggest
advantages included carrying speed through La Source and the chicane.
At 1,950–2,100 m on Kemmel it averaged 85.90 m/s at 99.2% throttle.
Drag and grade left little acceleration headroom. Instantaneous force
reconstruction suggested spare braking capacity, but increasing longitudinal
demand can reduce steering authority. These results motivated changes to
the planned speed envelope with unchanged vehicle parameters.

## Numerical controller experiments

The primary comparison fixed the line and increased the braking ceiling.
The adaptive alternative varied the planning limit with squared speed between
60 and 80 m/s while retaining a fixed 16 m/s² feedback ceiling.

| Teacher envelope (m/s²) | Development median (s) | Paired median gain over previous row (s) |
|---|---:|---:|
| 12 | 134.372 | — |
| 14 | 133.566 | .816 |
| 15 | 133.282 | .284 |
| 15–16 | 133.267 | .018 |

The constant 15 arm beat 14 on all ten laps. Both newer arms passed the development gates against 14 and their deterministic repeats. The adaptive arm gained only .015 s by difference of medians over 15. Its planner ramped with squared speed from 60 to 80 m/s while feedback retained a fixed 16 ceiling. Keep it experimental. The constant 15 comparison had insufficient shared exposure on 55–65 m/s straights. Historical steering warnings remain open. Repeats verify determinism on reused development starts and do not establish independent qualification.

**Raidillon correction.** A release mid-stop caused the largest continuous speed drop to start at reapplication. The archived +102.33 m shift for 15 versus 14 is spurious. Bridging a single released decision gives **+6.41 m**. For consistency across arms, measuring the first two consecutive brake commands above .03 at their pre-action stations in 800–1200 m gives +6.41 m for 15 and +10.87 m for adaptive versus 14 (eight reset-filtered pairs). The adaptive archive's +101.52 m also selects the second phase on some starts. Use these corrected onset values. Split times, raw pedals and archived files are unchanged.

### Corner exits and preview

M13C raised the acceleration ceiling from 9 to 10 m/s². Median lap 133.070142 s, fastest 131.620190 s. All ten laps improved over M13B, with a paired median gain of 0.211468 s. La Source gained 89.30 ms and 4880–5500 m gained 10.07 ms, narrowly clearing the second exit gate. Bruxelles and the chicane gained 0.21 and 8.77 ms. All seven screening cases, ten laps and sixteen sections passed. The repeat reproduced outcomes, all 33 times exactly and plan SHA-256 `7e35a41623d1a12595657c2629015ac59290c5f116b77867751002641822e16a`.

M13C used +10/−15 m/s², 18 m/s² lateral, .82 planner fraction and rear traction reserve. Transition 40–55 m/s shared 20.05 of 22.35 reference seconds (89.71%). This remains inconclusive under the 90% rule. Development acceptance leaves historical quality warnings and independent qualification open.

M13D retained that profile and changed the curvature lookup alone. Its primary
benefit was smoother steering. The following comparison uses common exposure
at a 2 Hz high-pass cutoff.

The comparison passed 7/7 screen sections, 10/10 development laps and 16/16 development sections. Median lap was **133.062667 s**, fastest 131.615161 s. All ten matched laps were faster, with a paired median gain of 0.004945 s over M13C. The practical benefit is improved stability. This small time difference on reused starts does not establish a general pace advantage.

|Matched band (m/s)|Shared / reference (s)|Coverage|Applied 2 Hz HF RMS, M13C → M13D (mrad)|Reduction|Yaw HF RMS (mrad/s)|
|---|---:|---:|---:|---:|---:|
|Straight 65+|171.10 / 172.00|99.48%|.866 → .386|55.5%|6.786 → 3.323|
|Transition 65+|96.25 / 96.65|99.59%|.981 → .408|58.4%|7.441 → 3.426|
|Corner 65+|124.55 / 124.90|99.72%|.965 → .400|58.5%|7.073 → 3.253|
|Transition 40–55|20.00 / 20.25|98.77%|.417 → .383|8.0%|3.644 → 3.361|

The stability repeat matched all 33 times and outcomes. Minimum CG clearance
was 0.368716 m on the screen and 1.805251 m in development. Historical steering
warnings and independent qualification remain open.

## Recovery failures

Each follow-up used the same seven-section screen. A failure prevented a
development pace claim. Both original PPO failures occurred at Les Combes
on seeds 10105175 and 10105176.

| Driver | Completed | Interpretation |
| --- | ---: | --- |
| Original PPO | 5/7 | Development baseline with known limitations |
| M13D | 7/7 | Numerical comparison |
| E.1 frozen profile transfer | 5/7 | No additional completion |
| E.2 corrective imitation | 6/7 | Mid-entry failure remained |
| E.2b incremental fit | 5/7 | Lost Kemmel |
| E.2c acquisition and retention | 5/7 | Regained Kemmel and lost downstream recovery |
| F.1 direct PPO, 65,536 steps | 5/7 | No recovery gain |
| F.2 continuation, 524,288 cumulative steps | 5/7 | Same two failures throughout intermediate checks |

All six learned alternatives were rejected. E.2c also increased high-speed
corner steering RMS by 60.4% against the original. F.2 increased it by 49.8%.
Small optimizer updates and high internal training completion did not predict
reliable recovery.

### Why earlier teacher control was insufficient

The M13E.2c correction archive contains 36 successful and 12 off-track sections. Eleven failures ran entirely under teacher control. In the remaining one, the first PPO decision was step 18 (0.90 s). Across the 19 starts at 2353–2378 m, seven at 24.51–27.09 m/s succeeded and twelve at 28.10–32.21 m/s failed. These small, nonpaired groups differ in heading and offset. They do not establish a physical speed limit. All starts had zero steering, yaw rate and lateral velocity.

|Median at reset, absolute errors|36 successes|12 failures|
|---|---:|---:|
|Absolute centerline curvature (1/m)|0.0070|0.0123|
|Forward speed (m/s)|26.98|30.47|
|Speed below plan (m/s)|13.97|9.16|
|Centerline lateral / heading error (m, rad)|0.524 / 0.024|0.234 / 0.015|
|Racing-line lateral / heading error (m, rad)|1.818 / 0.064|1.671 / 0.118|
|Absolute requested steering (rad)|0.207|0.318|
|Signed pedal|0|0|

We reconstructed pre-action states from the archived pose and scaled velocity, yaw and steering fields. Instantaneous force evaluation used the executed action and local road derivatives without integrating trajectories. At 0.50 s, 11/12 failures and 1/36 successes had both axles at ≥99% utilization. Median absolute lateral speed was 5.06 versus 0.92 m/s. All failures had zero pedal through that point. The combination of rapid line acquisition and persistent lateral saturation is a plausible controller limitation. Earlier intervention alone cannot fix a failure already occurring under teacher control.

The M13D screen and collection receipts agree on controller, simulation, track, vehicle, M13C profile and settings. Both use the same preview factory (4 m Gaussian blended over 55–65 m/s), rear reserve, explicit moving resets, rate-limited steering and 50 ms control with 10 ms integration. Collection uses shorter sections and a 300 s horizon versus 60 s screening. The teacher ignores progress and time remaining. Reconstructed teacher actions matched all 2,133 collection labels within 4e-7 normalized units and the two archived numerical screen replays exactly.

On the original two PPO failure trajectories, replay the two policies on each archived state with M13C inputs. At reset PPO requested 48.6% and 24.5% throttle, versus zero for M13D. PPO requested less steering magnitude (0.204 and 0.283 rad versus 0.254 and 0.350). The actuator initially limited both policies. Rear utilization reached 99% at 0.20 and 0.25 s for the original PPO versus 0.40 s for the numerical teacher. The plan swap alone changed either normalized PPO action by less than 0.006 on those fixed states.

No observation field clipped at either screen reset. Later line and heading errors clipped frequently. Across the 48 correction resets, line error clipped in 15 successes and two failures. The observations describe the initial mismatch, although severe slides can lose information. Clipping alone cannot explain the initial divergence.

## Final bounded recovery comparison

The frozen development protocol fixes all resets before policy execution. SHA-256 `f7b820c8cc6aaeb78bbd0a8c308116419435c82ede5bf928480bbb92aebe9801`. NumPy default_rng seed 130064 generated 64 distinct 160 m starts across all eight circuit octiles. Reserved, independent and screening protocols were excluded by seed and start station with a 1 m buffer. No independent qualification or candidate selection occurred.

Absolute M13C racing-line curvature at reset defines four bins cut at 0.001, 0.005 and 0.012 per metre. Within each bin, one station was sampled per ordered sixteenth of eligible line samples. Each bin has four starts per perturbation level. D1 through D4 use successive magnitude intervals of 0.1875 m lateral offset and 0.010 rad heading error relative to track geometry, starting at zero, with all four sign pairs per level per bin. Speed draws span four equal intervals from 18 to 35 m/s capped by local M13C speed, realized 18.61–34.98 m/s.

| Evaluation | Completed | D1 / D2 / D3 / D4 out of 16 | Curvature bins low to high out of 16 | Median line RMS (m) | Minimum clearance all / completed (m) |
|---|---:|---|---|---:|---:|
| Original | 58/64 (90.6%) | 14 / 14 / 14 / 16 | 16 / 16 / 13 / 13 | 0.4084 | −0.034 / 1.464 |
| F.1 | 58/64 (90.6%) | 14 / 14 / 14 / 16 | 16 / 16 / 13 / 13 | 0.4092 | −0.079 / 1.313 |
| F.2 | 58/64 (90.6%) | 14 / 14 / 14 / 16 | 16 / 16 / 13 / 13 | 0.4029 | −0.020 / 1.204 |
| M13D | 61/64 (95.3%) | 15 / 15 / 15 / 16 | 16 / 16 / 14 / 15 | 0.3900 | −0.048 / 1.868 |

Line RMS is the median of episode racing-line RMS errors including truncated failure traces. Clearance is the smallest recorded boundary margin. Failure distances below are progress in metres. L denotes physics-domain unsupported low speed, O denotes off track.

| Seed | Station (m) | Original | F.1 | F.2 | M13D |
|---|---:|---:|---:|---:|---:|
|13006432|310.94|L 54.94|L 54.42|L 54.14|Complete|
|13006434|2577.47|O 33.39|O 33.42|O 33.29|L 65.72|
|13006435|2587.47|L 41.21|L 39.59|L 37.96|O 43.41|
|13006459|4869.99|L 66.15|L 65.83|L 65.57|O 51.92|
|13006461|6674.62|L 10.63|L 10.72|L 10.73|Complete|
|13006462|6719.61|L 26.95|L 27.15|L 26.66|Complete|

Every PPO pair had zero completion gains and zero losses. Paired medians below use the same 58 successes, first policy minus second.

| Pair | Line RMS Δ (mm) | Minimum clearance Δ (mm) | Time Δ (ms) |
|---|---:|---:|---:|
|F.1 − original|−0.04|−3.94|−0.28|
|F.2 − original|+0.05|−12.86|+1.69|
|F.2 − F.1|+0.20|−10.07|+1.82|

Neither fine-tune demonstrated meaningful recovery gains. All failures were in the upper two curvature bins. Perturbation level alone did not rank actual difficulty. Even within those bins the median absolute starting offset from the line was 1.91 m on PPO failures versus 2.16 m on successes. Three teacher failures leave feasibility unresolved. One small stratified sample with nearby starts, short horizons and different original versus fine-tuned plans cannot isolate learning effects or establish full-lap reliability, population rates or equivalence.
