# FormulaRL vehicle dynamics scientific report

## Milestone 3

| Task | Deliverable |
| --- | --- |
| 10A | SI parameter profile, parameter provenance and validity ranges |
| 10B | Forward longitudinal point mass and signed steady cornering envelope |
| 10C | Aerodynamics, rear drive, brake distribution, tyres and pitch equilibrium |
| 10D | Nonlinear dynamic bicycle on a prescribed tangent plane |
| 10E | Deterministic Euler and RK4, steering slew and a straight-line stop event |
| 10F | Twelve analytical and numerical experiments, including two source-epoch Spa LiDAR checks |
| 10G | Standalone latency and rollout benchmark, API contract and reproduction commands |

The nominal vehicle is a generic dry Formula-style model. The profile uses an 810 kg fuel-inclusive mass, a 3.60 m wheelbase, a 46% static front weight share, 0.30 m CG height, 1,000 kg·m² yaw inertia, 700 kW maximum wheel power and 1.70 nominal dry tyre friction. The 2024 FIA rules bound the wheelbase and set a 798 kg minimum without fuel. Component values beyond these constraints are engineering estimates or assumptions. The complete configuration records the validity and provenance of each value. [Parameter specification](vehicle_parameters.md) · [FIA 2024 Technical Regulations](https://api.fia.com/sites/default/files/fia_2024_formula_1_technical_regulations_-_issue_6_-_2024-04-30.pdf)

## Coordinates and balances

$X,Y$ are metre coordinates in a fixed orthonormal road plane. Heading $\psi$ rotates its $+X$ axis toward $+Y$. The body $x$ axis points forward, $y$ points left, and positive yaw rate $r$ and steering angle $\delta$ turn left when viewed from above the plane. Body velocities $u,v$ are in m/s. The front and rear axles lie $a=1.944$ m ahead and $b=1.656$ m behind the nominal CG.

For a fixed grade θ (positive uphill) and bank φ (positive left edge up), start from horizontal axes X, Y and Z with Z up. Raise the forward axis through θ then tilt about that tilted forward axis through φ. Gravity projected onto the resulting plane and its inward normal is

$$
(g_X,g_Y,g_n)=(-g\sin\theta,-g\cos\theta\sin\phi,g\cos\theta\cos\phi).
$$

Rotate the two tangential components through $-\psi$ to obtain the body components. Gravity magnitude is $g=9.80665$ m/s². Position and velocity evolve in the fixed road plane of each experiment. [Lovato et al., three-dimensional quasi-steady race vehicle model](https://www.tandfonline.com/doi/full/10.1080/00423114.2021.1878242)

At the front axle the body-frame velocity is $(u,v+ar)$. Rotate it through $-\delta$ to obtain wheel-frame velocity $(u_f,v_f)$. At the rear, wheel-frame velocity is $(u,v-br)$. Slip is wheel heading minus velocity direction, $\alpha_f=\operatorname{atan2}(-v_f,u_f)$ and $\alpha_r=\operatorname{atan2}(-(v-br),u)$. Rotate the front wheel force back through $+\delta$. Wheel lateral force for positive slip acts left in the wheel frame.

With $(F_x,F_y)$ the sum of tyre, gravity, drag and rolling force in body coordinates, and $(F_{fy}^{b},F_{ry})$ the body-lateral axle forces, the Newton–Euler equations are

$$
\dot X=u\cos\psi-v\sin\psi,\quad
\dot Y=u\sin\psi+v\cos\psi,\quad \dot\psi=r
$$

$$
\dot u=F_x/m+rv,\quad \dot v=F_y/m-ru,\quad
\dot r=(aF_{fy}^{b}-bF_{ry})/I_z .
$$

Tangential gravity and drag act through the CG. Rolling resistance is a lumped contact-plane force opposed to CG motion. It contributes to pitch and dissipates energy. The model accounts for it separately from the driven or braked contact force requests inside the tyre ellipse. Downforce acts inward, split by the aero front fraction. At a fixed plane it changes grip and rolling resistance without producing direct tangential work. [Model sources and component equations](vehicle_parameters.md)

At speed $V=\sqrt{u^2+v^2}$, drag and downforce magnitudes are $\rho V^2(C_D A)/2$ and $\rho V^2(C_L A)/2$. The independently specified DRS modes each supply both coefficient-area products and front load fraction. Rear drive requests the lesser of the force ceiling and the wheel power divided by rear forward speed, with its finite zero-speed force limit. Braking takes priority when both pedals are commanded and uses a fixed requested front fraction. Each axle clips longitudinal force to its load-dependent peak, then limits the smoothly saturating lateral force to its remaining ellipse capacity.

If $A_f,A$ are front and total downforce, and $F_{g,x}$ is the longitudinal ground force, the pitch equation is $N_f=(b/L)m g_n+A_f-(h/L)F_{g,x}$, with $N_r=m g_n+A-N_f$. It uses the delivered, rotated tyre forces plus rolling resistance. The bounded scalar solve returns a signed residual in newtons and reports a support limit when an axle unloads. The quasi-static model omits pitch acceleration, suspension deflection and individual-wheel transfer. [Parameter and force model derivation](vehicle_parameters.md)

The point mass evolves $\dot s=U$ and $m\dot U=F_{x,\mathrm{net}}$ along the prescribed forward axis. It uses the same component forces and pitch closure, including rear-only drive, with zero slip and steering. Its separate banked cornering calculation trims longitudinal force first. For lateral headrooms $B_i\sqrt{1-(F_{xi}/B_{xi})^2}$ with sum $B$, constant-speed curvature lies in

$$
\big[(m g_Y-B)/(mV^2),\ (m g_Y+B)/(mV^2)\big].
$$

This is an instantaneous force bound without yaw equilibrium or a steering solution. A positive left-up bank lowers the left-turn limit and raises the magnitude of the right-turn limit for the same normal force and tyre capacity. The straight point-mass integrator supports flat and grade-only roads. Use the envelope or the bicycle for bank analysis. [Mono-dimensional race-car model](https://www.mdpi.com/2076-3417/10/4/1498)

## Stepping and validity

The stepper holds pedal, DRS and road conditions across the interval. It evaluates classical four-stage RK4 by default and offers forward Euler for comparison. The steering path slews at the configured maximum rate until it reaches its target. The solver evaluates this exact path at the stage times and splits an interval if the target is reached inside it. Each method checks its returned endpoint, including when diagnostics are disabled. [Hairer, Nørsett and Wanner, Solving Ordinary Differential Equations I](https://link.springer.com/book/10.1007/978-3-540-78862-1)

The coupled bicycle requires $u\ge 8$ m/s and forward front-axle flow. Below that limit it supports exact straight motion with zero steering, lateral velocity, yaw rate and lateral gravity. Lateral gravity smaller than $10^{-14}$ m/s² in that symmetry case is treated as roundoff. Stationary steering is allowed when all holding forces and yaw moment balance. Rolling resistance is proportional to the normal load with coefficient 0.015 at speeds of 0.5 m/s and above, tapering linearly to zero at rest. A standstill launch uses the finite force ceiling and traction limit. Brakes at rest request only the slope-holding force permitted by the pedal and axle caps. A hold residual within $10^{-6}$ N is treated as balanced. [Kong et al., Kinematic and Dynamic Vehicle Models](https://www.research-collection.ethz.ch/items/fc80b713-96b1-43f3-b546-3fc0a5eb500b)

When a straight-moving step reaches zero, the solver brackets the crossing in the step and reintegrates over that interval. Moving forces may be evaluated with zero speed in the bracket extension. The returned state uses the event position and speed zero. `stop_time_s` is measured from the beginning of the step. With a valid hold the clock advances the remaining interval at rest. If gravity requires reverse motion, the result gives the last supported boundary and partial elapsed time. The rotating or steered case exits when a required stage falls below the coupled floor. This gives a defined longitudinal stop case and an explicit end of the lateral model's validity.

## Public API

```python
from formularl.vehicle_dynamics import (
    BicycleModel,
    Control,
    RoadPlane,
    VehicleParameters,
    VehicleState,
)

parameters = VehicleParameters.load("configs/formula_vehicle.toml")
model = BicycleModel(parameters)
state = VehicleState(u_mps=35.0)
action = Control(throttle=0.25, steering_rad=0.03, drs_open=False)
result = model.step(state, action, RoadPlane(), diagnostics=True)
if result.status == "ok":
    state = result.state
```

| API | Contract |
| --- | --- |
| `VehicleParameters()` / `.load(path)` | Validated SI defaults or a complete TOML profile. The defaults and profile agree. |
| `VehicleState` | `x_m, y_m, heading_rad, u_mps, v_mps, yaw_rate_rad_s, steering_rad`. Angles are in radians and heading is unwrapped. |
| `PointMassState` | `distance_m, speed_mps`. Uses the same `Control` with zero steering. |
| `Control` | Throttle and brake in `[0,1]`, target road-wheel angle within the parameter limit and explicit `drs_open` boolean. |
| `RoadPlane` | Grade and bank in radians, grip multiplier and air density in kg/m³. The default describes an analytical flat, dry plane. An external road provider must supply supported values before constructing it. |
| `evaluate(state, control, road)` | Returns the instantaneous derivative and signed diagnostics. Invalid-domain entries yield a status, with forces for diagnosis only. |
| `step(state, control, road, dt=0.01, method="rk4", diagnostics=False)` | Returns the state, status, elapsed seconds, optional diagnostics, and event time when a stop occurs. Diagnostics for successful runs describe the returned endpoint. |
| `PointMassModel.cornering_envelope(speed, road, drs_open=False)` | Returns the signed curvature bounds, total lateral tyre headroom and status. An unavailable trim or contact failure leaves both curvature bounds absent. |

Diagnostics expose axle normal loads, signed wheel-frame forces and slip, requested longitudinal force, pure lateral force, peak forces, ellipse utilization and saturation, body tyre/drag/rolling/gravity forces, downforce, normal gravity, yaw moment and pitch residual. `ok`, `stationary` and `stopped` cover successful advancement. `unsupported_low_speed`, `unsupported_axle_flow`, `unsupported_banked_straight`, `reverse_required`, `loss_of_contact`, `load_transfer_unresolved`, `nonfinite_state` and `stop_event_unresolved` are domain exits. An unsupported attempted stage rolls the step back with elapsed time zero, except for a located stop that reports a partial advance to the boundary. Diagnostic output on an attempted invalid stage describes that trial. Invalid numerical arguments, checks on the control bounds or invalid configuration raise an exception.

## Analytical and numerical results

The reproducible validation suite runs 25 checks with named numerical tolerances. The fixtures use direct analytical equations for coastdown, constant-force braking, grade and bank, and terminal power balance. Steady turn solves use prescribed speed and curvature, with separate force and moment checks and a simulated orbit. Effects of model assumptions are examined through controlled comparisons.

### Acceleration, drag and braking

| DRS mode | 0–100 km/h (s) | 0–200 km/h (s) | 0–300 km/h (s) | Terminal speed (km/h) |
| --- | ---: | ---: | ---: | ---: |
| Closed | 2.610 | 4.771 | 9.490 | 329.48 |
| Open | 2.634 | 4.820 | 8.560 | 356.50 |

Point mass and bicycle speed traces agree exactly on the tested straight. With DRS closed, the final sampled traction-limited point is 43.33 m/s. A constant-force interval follows before the 700 kW ceiling takes over at 53.85 m/s. At 80 m/s, opening DRS changes drag from 5,488 to 4,312 N and downforce from 17,640 to 14,896 N. The reduced rear grip makes the early launch slightly slower with DRS open. Reduced drag then dominates the 0–300 km/h run. The terminal runs agree within $5.0\times 10^{-5}$ m/s of the independent $P=V(D+R)$ solve. These results reflect the nominal profile and continuous wheel-power envelope.

| Initial speed (km/h) | Stop time (s) | Distance (m) | Mean deceleration (m/s²) | Peak deceleration (m/s²) | Front / rear saturated sample share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 1.521 | 20.230 | 18.26 | 21.57 | 100% / 100% |
| 200 | 2.541 | 61.513 | 21.87 | 35.57 | 100% / 100% |
| 300 | 3.208 | 107.534 | 25.98 | 44.89 | 86.3% / 86.0% |

The brake hardware cap binds initially at 300 km/h while additional normal load leaves tyre headroom. The low-speed stop is tyre-limited. Saturation shares exclude the stopped sample. A no-aero constant-force fixture matches the analytical 5.877273446 s and 93.154784114 m within $2\times 10^{-9}$ s and $2\times 10^{-9}$ m. Pure quadratic drag uses $U(t)=U_0/(1+kU_0 t/m)$ with $k=\rho C_D A/2$. The numerical speed error over the coast is below $10^{-11}$ m/s, and the distance error is below $10^{-8}$ m. Rolling-only coast matches constant deceleration over the speed range above the rolling transition.

### Grade, bank, cornering and combined forces

At grades −8° and +8° the no-aero coast accelerations were +1.1900 and −1.5396 m/s², including rolling resistance. Both cases supported 7,866.082 N of normal gravity. At banks −10° and +10° the zero-slip initial states had zero tyre lateral force and lateral acceleration +1.70291 and −1.70291 m/s². The corresponding trimmed zero lateral acceleration required about 1,379 N of opposing tyre lateral force. Both bank cases supported 7,822.709 N.

| Radius (m) | Speed (m/s) | Yaw rate (rad/s) | Centripetal acceleration (m/s²) | Steering (rad) | Front / rear slip (rad) | Front / rear utilization | Point-mass bound (m/s²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 35 | 18 | 0.514 | 9.26 | 0.104 | 0.032 / 0.031 | 0.509 / 0.510 | 18.34 |
| 35 | 25 | 0.714 | 17.86 | 0.114 | 0.096 / 0.084 | 0.918 / 0.910 | 19.86 |
| 80 | 27 | 0.338 | 9.11 | 0.046 | 0.030 / 0.029 | 0.451 / 0.455 | 20.38 |
| 80 | 39 | 0.488 | 19.01 | 0.051 | 0.080 / 0.074 | 0.797 / 0.794 | 24.29 |
| 160 | 41 | 0.256 | 10.51 | 0.024 | 0.035 / 0.033 | 0.424 / 0.442 | 25.06 |
| 160 | 56 | 0.350 | 19.60 | 0.026 | 0.070 / 0.067 | 0.621 / 0.643 | 31.97 |

At fixed axle load and slip, increasing brake demand reduced lateral force from 9.099 kN front and 8.837 kN rear to zero at full brake. In the nominal transfer case, the front lateral force initially increased as normal load shifted forward, then fell as braking consumed the combined capacity. The largest utilization exceedance was $2.22\times10^{-16}$ above one. The rate-limited transient reached 0.5135 rad/s peak absolute yaw rate and 0.07461 rad peak sideslip. The 1.5 rad/s steering rate bound held, mirrored trajectories agreed to the validation tolerance, and the maximum observed pitch residual remained below $10^{-5}$ N.

### Work, convergence and the low-speed floor

The force and moment power identity in this planar model is $\dot K=F_xu+F_yv+M_zr$, where $K=m(u^2+v^2)/2+I_zr^2/2$. The rotating velocity terms cancel in the dot product. Independent trapezoidal integration of diagnostic power at 2.5 ms gave 0.0546 J maximum drag-work defect and 0.5075 J maximum combined steering-run defect, within the original 0.5 J and 2 J thresholds. The 10 ms diagnostic sampling initially gave larger quadrature defects. Coastdown state accuracy and the error reduction under finer sampling identify sampling error as the main contribution to those initial defects.

The smooth steering convergence fixture compares trajectories against a 1.25 ms RK4 run at common times. Errors are maxima over the maneuver.

| Step (ms) | Euler position (m) | RK4 position (m) | Euler yaw rate (rad/s) | RK4 yaw rate (rad/s) |
| --- | ---: | ---: | ---: | ---: |
| 20 | 0.345 | $2.86\times10^{-5}$ | 0.0243 | $1.49\times10^{-5}$ |
| 10 | 0.172 | $1.60\times10^{-6}$ | 0.0112 | $8.18\times10^{-7}$ |
| 5 | 0.0859 | $9.39\times10^{-8}$ | 0.00540 | $4.78\times10^{-8}$ |

With aero and rolling off at 8.05 m/s, the linearized nominal lateral and yaw modes are −40.73 and −105.64 s⁻¹. Euler at 20 ms amplifies the faster mode by 1.113 per step near equilibrium. In the nonlinear fixture its yaw-rate disturbance grows from 0.001 to 0.09253 rad/s over 2 s. Euler at 10 ms and RK4 at both tested near-floor steps damp the disturbance. RK4 at 10 ms is the default given these stability and accuracy measurements. Custom tyre stiffness and speed domains require renewed timestep checks.

### Parameter sensitivity

The sweep varies one factor at a time around the nominal vehicle. These are local response ranges from assumed perturbations. The low mass case is 745.2 kg and is a mathematical sensitivity fixture outside the 2024 regulatory mass limit.

| Parameter and perturbation | 0–200 km/h (s) | 200 km/h stop (m) | Terminal speed (m/s) | Steering at 36 m/s and 80 m (rad) |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 4.771 | 61.51 | 91.52 | 0.04830 |
| Mass ±8% | 4.632–4.914 | 59.52–63.35 | 91.48–91.56 | 0.04783–0.04884 |
| Front aero fraction ±0.05 | 4.724–4.827 | 61.48–61.56 | 91.52 | 0.04636–0.05035 |
| Drag area ±15% | 4.716–4.829 | 61.04–61.99 | 87.55–96.33 | 0.04815–0.04845 |
| Downforce area ±20% | 4.680–4.901 | 58.70–64.71 | 91.25–91.80 | 0.04788–0.04897 |
| Tyre grip ±10% | 4.379–5.335 | 56.27–67.85 | 91.52 | 0.04774–0.04948 |
| Tyre cornering stiffness ±20% | 4.771 | 61.51 | 91.52 | 0.04767–0.04931 |
| CG height ±25% | 4.633–4.917 | 61.43–61.63 | 91.52 | 0.04793–0.04868 |

Grip led the launch and stop sensitivities, drag led terminal speed, and front aero fraction produced the largest tested steering change. Straight runs provide no observable dependence on cornering stiffness in this model. Terminal speed on its own constrains a power-to-resistance balance. A single stop test confounds grip, downforce and mass, and steady steering at a single condition confounds aero balance and tyre parameters.

### Historical Spa fixture

The historical interface supplied two measured local normals at stations 1,030.963661 and 4,984.824298 m, at supported left offsets +0.490047 and −6.602397 m. Their point epochs are 28 February and 3 March 2022. Both retain `valid_for_july_2024=False`. Projecting the measured ENU normals independently gives 7,938.730 and 7,937.105 N of normal support and lateral accelerations +0.3140 and −0.2697 m/s² for zero slip at 40 m/s with aero and rolling disabled. Maximum projection and normal-support disagreement was below $10^{-12}$ N. Between-station and outside-support queries returned explicit refusals. The script runs only these instantaneous force balances. [Historical geometry contract](spa_lidar_reconstruction.md)

## CPU benchmark

CPython 3.12.2 on Windows 11 build 26300, AMD Ryzen 7 4800H, 16 logical CPUs. Each timed setting uses one warmup and five repeats. The isolated batch calls `step` 1,500 times from an identical state. The continuous test runs a 100 s maneuver with 10,000 fixed 10 ms physics steps. Both are single-process wall-time measurements with controls precomputed.

| Integrator | Return endpoint diagnostics | Median isolated latency (µs) | Median rollout throughput (steps/s) |
| --- | --- | ---: | ---: |
| Euler | Off | 56.55 | 9,937 |
| Euler | On | 57.82 | 9,972 |
| RK4 | Off | 159.12 | 3,329 |
| RK4 | On | 159.31 | 3,375 |

The continuous RK4 workload is about 33.3 seconds of simulated time per wall second and about three times the Euler cost per step. Returning diagnostics changes isolated medians by +1.27 µs for Euler and +0.19 µs for RK4. Rollout times varied across repeats, with differences of −0.35 and −4.15 µs inside the observed timing spreads. Both modes produce identical endpoints. Force information is already computed during stage and endpoint validity checks. At five substeps per 50 ms control update, one million updates project to about 8.4 minutes of Euler physics or 25.0 minutes of RK4 physics in this workload. Environment, observations and learner costs are additional.

A short `cProfile` run before the optimization put about 61% of cumulative physics time in pitch/contact solving, including about 43% in trial axle-force evaluations. The unsteered case now tries the closed-form load for the unsaturated requests before invoking the same bounded solve. In an alternating single-process microbenchmark this cut unsteered force stage time by 18–45% for launch, braking, unsaturated propulsion and coast. The largest delivered longitudinal force difference was (1.21 × 10⁻⁵) N, consistent with the pitch root tolerance and the load-to-force slope. Mixed steering uses the general solver path. No new runtime framework was used.

## Reproduction

Run from the nested repository using its existing environment. The historical command uses the local archived surface and frozen reference files. Synthetic validation and benchmarking need neither.

```powershell
.venv/Scripts/python.exe -m scripts.validate_vehicle_dynamics
.venv/Scripts/python.exe -m scripts.validate_vehicle_historical
.venv/Scripts/python.exe -m scripts.benchmark_vehicle_dynamics
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
git diff --check
```

The reproducible outputs are in `outputs/vehicle_dynamics/`, covered by the repository's existing ignore rule. The validation command writes numerical summary and tolerances to `validation.json`, sampled traces to compressed NPZ files and diagnostic figures to PNG files. The historical and benchmark commands write `historical_spa.json` and `benchmark.json`.

| Figures | Files under `outputs/vehicle_dynamics/` |
| --- | --- |
| Longitudinal dynamics | `acceleration_aerodynamics.png`, `braking.png`, `coasting_energy.png` |
| Lateral and combined forces | `cornering_envelope.png`, `tyre_combined_forces.png`, `steering_response.png` |
| Numerical and parameter variation | `timestep_convergence.png`, `near_floor_stability.png`, `parameter_sensitivity.png` |

To reproduce the short profiler workload, run the benchmark with `--single-steps 100 --rollout-steps 500 --repeats 1` under `python -m cProfile`. Its instrumented times are separate from the benchmark table.

## Change grouping

1. Physics and SI profile in `formularl/vehicle_forces.py`, `formularl/vehicle_dynamics.py`, `configs/formula_vehicle.toml` and `tests/test_vehicle_dynamics.py`.
2. Analytical validation, historical local checks and profiling in `scripts/validate_vehicle_dynamics.py`, `scripts/validate_vehicle_historical.py` and `scripts/benchmark_vehicle_dynamics.py`.
3. Scientific report, parameters and progress in `docs/vehicle_dynamics_report.md`, `docs/vehicle_parameters.md` and `docs/vehicle_dynamics_progress.md`.

## Physical limits and future work

The dynamics model uses a fixed plane per step, both axles on the same road plane, a still-air coefficient-area model and quasi-static pitch. It defers terrain normal-acceleration effects, roll, heave, wheel-level lateral transfer, camber, kerbs, losses of contact beyond detection, wind and wake, gearing, hybrid deployment, regeneration, wheel spin and lock, and thermal or seasonal tyre changes. The longitudinal-priority ellipse can trade all lateral authority for a sufficiently large brake request. The simple static holding model covers longitudinal grade reactions, while lateral static friction at rest is outside the domain.

For calibration, use independent dry-condition telemetry with known fuel or vehicle mass, tyre state, DRS and power deployment. Separate tests for coastdown, high-speed full-power runs, repeatable braking and steady and transient steering are needed to identify different force parameters. Hold out laps and conditions to test predictions under the fitted uncertainty. Curvature or lateral-acceleration spikes in the wet Spa reconstruction are unsuitable calibration anchors. The existing Spa reference represents a telemetry trajectory with a 6,957.754758 m 3D length. It supplies neither surveyed centreline position nor July 2024 surface validity. [Spa survey limitations](spa_lidar_reconstruction.md)

A future Gymnasium wrapper can hold one action for five 10 ms substeps after defining valid road-plane samples, accumulate actual elapsed time and map physical domain exits to explicit episode outcomes. A reset on a coupled corner requires a valid state above the minimum speed. Standstill steering and turning launch require a supported low-speed extension before those actions become part of the task. Profile observation and reward costs separately from physics before selecting training parallelism.
