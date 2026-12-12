# Core driving environment

Phase A delivers two flat closed circuits, a Gymnasium environment using
the calibrated Spa profile, a conventional controller, and a CPU
verification and benchmark workflow. The controller completed all
12 calibrated episodes and the nominal-profile comparison through
ordinary `reset` and `step` calls.

## Analytical tracks and coordinates

Both circuits start at station 0, position (0, 0), heading along +X.
Station is metric arc length and increases counterclockwise. The road is
flat with normal (0, 0, 1). The left normal is `(-Ty, Tx)` for centreline
unit tangent `(Tx, Ty)`. The 12 m road width gives boundaries at offsets
±6 m, with configurable width subject to positive inner-boundary tangent
scale. The track-limit rule applies to the vehicle centre of gravity.

| Fixture | Arc length | Geometry |
| --- | ---: | --- |
| Circle | 408.407 m | Radius 65 m, centre (0, 65) m, curvature 1/65 m⁻¹ |
| Representative circuit | 1,060.115 m | Two 200 m and two 70 m straights, two 50 m and two 85 m radius corners, eight 24 m transitions |

The representative track repeats a half turn consisting of a 200 m
straight, a 90° turn at the first corner radius with transitions, a 70 m
straight, and a 90° turn at the second corner radius with transitions.
Each curvature ramp is linear in true arc length. Two 24 m ramps supply
a combined turn of `24/R` radians, leaving a constant-curvature length
of `πR/2 − 24` metres. The repeated half turn rotates through π and
cancels the first half's displacement. The construction uses direct
straight and arc solutions and the Fresnel integral on ramps.
Position, tangent and curvature are continuous at joins and the seam.
The representative centreline spans about 359.73 m by 229.73 m.
With nonnegative curvature and one turn, it is convex. The offset
tangent scale `1 − κe` stays at least 0.88 across the representative
corridor, giving regular nested boundaries and a unique normal
coordinate inside the strip.

`AnalyticalTrack.frame` evaluates the centreline, tangent, heading,
curvature, normal and boundaries at any finite station.
`lookahead_curvatures` handles periodic lookahead distances.
`project` returns the wrapped station, unwrapped station, left-positive
offset, wrapped heading error, clearances and an explicit validity
status. The initial pose has a known station. Independent initial
projections can search the track and reject distance ties, including the
centre of the circle. During driving, projection starts from the
previous unwrapped station and solves `(q − r(s)) · T(s) = 0` using
its derivative `−1 + κe`. The travel bound uses the substep's measured
planar displacement divided by a conservative minimum Frenet metric,
with a small numerical tolerance. The solver rejects excessive travel
or loss of local support and never falls back to another track branch.
An off-track pose can still have a valid local projection.

## Gymnasium API

`FormulaDrivingEnv()` uses the representative track and the archived
600 kW calibrated vehicle parameters by default. Pass another
`AnalyticalTrack` or `VehicleParameters` to choose a different fixture or
profile. The dry plane uses unit grip and 1.14 kg/m³ air density as a
calibration-context assumption. DRS stays closed during this phase.

The default reset starts at 15 m/s with zero lateral velocity, yaw rate
and steering and the body aligned with the tangent. The circle starts
with this transient tangent-aligned state. Optional reset fields
`lateral_offset_m`, `heading_error_rad` and `speed_mps` set the spawn.
`randomize=True` enables independent seeded draws in ±0.75 m,
±0.03 rad and 13.5–16.5 m/s, with explicit options taking precedence.
`reset` returns a new observation and diagnostics. `step` returns the
observation, reward, terminated, truncated and info, and `close` ends
the active episode. The environment is usable directly or with standard
Gymnasium wrappers. [Gymnasium Env API](https://gymnasium.farama.org/api/env/)

The action is a float32 vector of two values in [−1, 1]. The first
scales the road-wheel steering-angle request by the profile's steering
limit. The model enforces its configured angle and slew limits. The
second maps to `throttle = max(pedal, 0)` and
`brake = max(−pedal, 0)`. Zero coasts with modeled drag and rolling
resistance. An action lasts at most 50 ms, normally five 10 ms RK4
substeps. Safety and lap checks inspect each completed substep, and stop
the loop at the first terminal event. The simulator reports accepted
substeps, attempted substeps and actual elapsed time. The recorded lap
time linearly interpolates the station crossing between the last two
valid substep endpoints. The returned state and elapsed time are those
of the completed endpoint.

### Observation

The float32 vector has shape `(16,)`. Each returned array owns its
values. Signed and out-of-track distances are retained without clipping.
The finite Box allows diagnostic terminal excursions, with structural
bounds on the steering and trigonometric encodings and time fraction.

| Index | Feature | Normalization |
| ---: | --- | --- |
| 0 | Body forward velocity | Divide m/s by 80 |
| 1 | Body lateral velocity | Divide m/s by 20 |
| 2 | Yaw rate | Divide rad/s by 2 |
| 3 | Applied steering | Divide by the configured maximum angle |
| 4 | Signed lateral offset | Divide by half-width |
| 5 | Sine of heading error | Unitless |
| 6 | Cosine of heading error | Unitless |
| 7 | Left clearance | Divide by half-width |
| 8 | Right clearance | Divide by half-width |
| 9–13 | Signed curvature at 0, 15, 35, 70, 120 m ahead | Divide m⁻¹ by 0.02 |
| 14 | Net accepted signed progress | Divide by lap length |
| 15 | Remaining time | Divide by episode time limit |

The applied steering state accounts for its rate limit. The pedal is
a direct request and requires no previous-pedal observation.
`info` contains the physical state, progress, lap count, projection
status, clearances, control requests, substep timing, force and contact
extrema, and reward components. On geometry or physics-domain failure,
the terminal observation retains the last supported track-relative
fields and the info marks the unavailable projection. The state includes
the vehicle's latest accepted integration result.

### Reward and end conditions

Let `p` be accumulated valid signed station progress, `L` the track
length, `t` elapsed time, `T` the 120 s default time limit, `c` the
1 m/s default time cost and `F` the 25 m configurable failure margin.

```text
reward = Δp − c Δt + failure
failure = −(L + F + max(0, p) + c (T − t))   on a task failure
failure = 0                                otherwise
```

A crossing advances the signed ledger once, and progress credit stops at
one lap. Backward movement subtracts credit. Invalid and off-track
substeps receive no progress credit. A failure forfeits previous positive
progress and pays the unused time cost. Its undiscounted episode return
is at most `−L − F − cT`. Valid time-limit truncations have
`p > −L`, so they score above this floor. This guard applies to the
built-in horizon and raw return. An external training wrapper that
changes the horizon, discounting or reward scaling changes the
optimization contract.

| Outcome | Gymnasium flag | Meaning |
| --- | --- | --- |
| `lap_complete` | Terminated | One valid net forward lap from station 0 |
| `off_track` | Terminated | The CG crosses either 6 m boundary |
| `physics_domain` | Terminated | Forward speed below 8 m/s, lost contact or another supported-domain exit |
| `invalid_geometry` | Terminated | The local projection or its physical travel bound failed |
| `wrong_way` | Terminated | A net backward circuit would exceed one lap |
| `time_limit` | Truncated | The configured horizon elapsed |

A bicycle-domain rejection can return the unchanged initial state with
zero accepted duration. A straight braking substep that ends below
8 m/s returns its real speed and duration before the environment stops.
Unexpected nonfinite states, unresolved force closure or solver
failures surface as exceptions. The driving domain is separate from the
vehicle's existing straight launch and stop subsystem.

## Conventional controller and completed laps

The controller builds a periodic speed profile at approximately 2 m
spacing. Its speed search starts at 8 m/s and is capped at 50 m/s.
Each station's lateral demand must remain below both 8.5 m/s² and 60%
of the existing point-mass zero-tangential-acceleration cornering
envelope. A backward pass limits deceleration to 5.5 m/s², and a forward
pass limits acceleration to 3.8 m/s². Both passes wrap at the seam.
The speed planner supplies a conservative guide for the bicycle. It does
not supply dynamic tyre forces or a yaw-balance solution.

Steering combines wheelbase–curvature feedforward with 0.12 s of
speed-dependent preview, lateral-error convergence, course error
including measured body sideslip, and yaw-rate damping. A proportional
speed controller follows the local plan, using its local acceleration
slope as feedforward and adding estimated drag and rolling force.
The controller converts the force request to the same signed pedal
action a policy would issue. All evaluation episodes retain the physics
and track-limit checks.

| Calibrated episodes | Completed | Lap time | Peak speed | Maximum absolute lateral error |
| --- | ---: | ---: | ---: | ---: |
| Circle, default | 1/1 | 17.919 s | 84.08 km/h | 0.033 m |
| Representative, default repeats | 3/3 | 39.147 s each | 148.48 km/h | 0.116 m |
| Representative, eight perturbed starts | 8/8 | 38.711–39.648 s | 148.35–148.51 km/h | 1.317 m across runs |

The three default representative trajectories are exactly equal. The
perturbation set used four combinations of ±1.2 m lateral error,
±0.07 rad heading error and 12 or 18 m/s initial forward speed, plus
four seeded randomized spawns. The nominal-profile comparison also
completed in 39.147 s using its own conservative controller plan.
The result is a controller and integration check. These low-demand
laps provide little evidence for distinguishing vehicle calibrations.

The default representative lap used 783 actions and 3,915 substeps,
with 0.035 m RMS lateral error, 0.704° maximum absolute heading error
and 5.884 m minimum CG boundary clearance at control endpoints.
Peak per-substep axle utilization was 0.527 front and 0.582 rear.
The circle's peaks were 0.642 and 0.542. Across the perturbed cases,
the largest utilization was 0.906 and the smallest axle normal load
was 3.561 kN. All recorded drive transitions satisfied force-ellipse and
pitch-closure checks. The circle completed after two substeps in its
final action, with actual elapsed time 17.920 s and interpolated lap
time 17.919 s.

The targeted probes used a one-second horizon and recorded all four
outcomes. A coast-to-timeout episode returned +13.817. Braking from
8.05 m/s terminated at 10 ms and returned −1086.115. A near-boundary spawn
with outward heading crossed track limits at 20 ms and received no
credit for the boundary-crossing substep, also returning −1086.115.
A backward pass through the seam earned −14.807 m of progress and
a −15.807 return on truncation. One hundred alternating seam paths
accumulated only `5.1e−12 m` of numerical residual and no lap.
A station displaced 100 m failed the local travel constraint.

## Scope and Phase B

The fixture is a flat convex track with a CG boundary rule and fixed dry
grip. This phase validates the environment contract and a conservative
controller, rather than high-performance racing or dynamic grip fitting.
The simulator uses substep endpoint track-limit checks. A small crossing
between these endpoints can affect the reported terminal time. The
reward comparison covers raw undiscounted returns on the configured
horizon. Future algorithm choices should test reward scaling and
discounting explicitly.

For provisional Spa integration, first use the frozen reference for
station correspondence and diagnostic trajectory replay. Define a dated
physical road corridor with approved boundaries, grade, crossfall and
gap handling before connecting it to the driving environment. Decide how
to handle vertical contact and unsupported segments explicitly. Retain
the analytical fixtures as the regression and performance baseline while
testing the provisional Spa geometry in a separate configuration.

## CPU performance

Measured in the existing Windows Python 3.12.2 environment on an AMD
Ryzen 7 4800H with 16 logical CPUs. The supplied hardware has 16 GB RAM
and an RTX 3050 Ti Laptop GPU. These measurements use one CPU process.
No rendering or file logging took place inside the sustained timer.

| Workload | Environment steps/s | Physics substeps/s |
| --- | ---: | ---: |
| Public environment with recorded actions | 909 | 4,545 |
| Public environment with live conventional controller | 947 | 4,736 |
| Bare bicycle replay of the same lap, with force diagnostics | — | 5,834 |
| Previous physics-only synthetic workload | — | 3,329 |
| Previous workload rerun in this session, diagnostics off | — | 3,365 |

Each environment speed is the median of three repeats of four complete
laps, with 3,132 environment actions and 15,660 accepted physics
substeps per repeat. All episodes completed. One live-controller repeat
took about 3.31 wall seconds for 156.60 s of simulated time. Small timing
differences between the first two modes are within the observed
run-to-run and workload-order variability. The isolated controller
measurement below measures its cost directly. The original physics-only
benchmark drives a different state and command sequence and changes
steering every 10 ms. The same-lap bare bicycle replay is the appropriate
comparison for integration and environment overhead. It reached the
exact same endpoint. None of the numbers include policy inference,
learning or training data transfer.

| Component | Median time per call |
| --- | ---: |
| Exact track frame | 2.72 µs |
| Continuity-constrained projection | 10.23 µs |
| Observation | 5.04 µs |
| Reward bookkeeping | 0.20 µs |
| Conventional-controller action | 21.14 µs |

The isolated microbenchmarks ran 20,000 calls each per repeat on warm
data. Peak process working set for the benchmark was 60.8 MiB including
the interpreter and numerical packages.

## Verification and reproduction

The official Gymnasium 1.4.0 checker ran with standard registration
and passed its reset, step, space, determinism and close checks.
The focused tests cover metric geometry, seam and backward projection,
ambiguity and jumps, action mapping, seeded observations, force and
time accounting, physics and off-track exits, time-limit truncation,
exception propagation and public controller completion.
[Gymnasium environment checker](https://gymnasium.farama.org/api/utils/#gymnasium.utils.env_checker.check_env)

From the nested FormulaRL checkout, activate the existing virtual
environment or use its interpreter directly.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,env]"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m scripts.validate_driving_env
.\.venv\Scripts\python.exe -m scripts.plot_driving_env
.\.venv\Scripts\python.exe -m scripts.benchmark_driving_env
.\.venv\Scripts\python.exe -m scripts.benchmark_vehicle_dynamics --output outputs/environment/physics_benchmark.json --repeats 3
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

- [Validation summary](../outputs/environment/validation.json) contains every episode, exact observations on the reward probes, and the geometry dimensions. The same directory contains geometry and per-control rollout CSVs.
- [Benchmark](../outputs/environment/benchmark.json) records all repeats, individual latencies and process memory. [Physics-only rerun](../outputs/environment/physics_benchmark.json)
- [Tracks and driven trajectories](../outputs/environment/figures/circuits_and_trajectories.png), [speed, controls, errors and tyre utilization](../outputs/environment/figures/representative_lap_signals.png), and [progress and reward](../outputs/environment/figures/progress_and_reward.png).

The 93-test suite, Ruff lint, Ruff formatting and Git whitespace checks
passed. The fresh replay reproduced all 19 validation, rollout and figure files
byte for byte. All 852 pre-work hashes and 28 independently acquired Spa
source checksums verified. The built wheel includes the optional Gymnasium
extra and the exact calibrated TOML bytes. Original reconstruction, calibration, profiles and physics
fixtures are protected. New generated outputs are Git-ignored.

A logical change split is the analytical track with its projection
tests, then Gymnasium and the controller with their tests, followed by
the validation, plotting, benchmarks and documentation.
