# Milestone 6 · Provisional Spa-Francorchamps simulation

The conventional controller completed the 6,948.564 m horizontal circuit in
**200.601202 s** through `FormulaDrivingEnv.reset()` and `step()`. It accepted
20,061 physics substeps over 4,013 controls. The default repeat exported a
byte-identical trajectory. All four targeted sections and all nine full-lap
trials in the main matrix completed with positive axle support, feasible tyre
forces and valid CG clearances. A separate historical-bank sensitivity lap
also completed. The lap timer measures one net forward circuit from the spawn
station. The default origin is the provisional telemetry seam and the FIA
timing line remains unverified.

| Task | Result |
| --- | --- |
| 16A | Versioned periodic corridor, asymmetric limits, station correspondence and source intervals |
| 16B | Telemetry-local elevation, zero-crossfall default and historical-informed sensitivity |
| 16C | Stage-resolved surface-constrained bicycle with explicit contact loss and analytical validation |
| 16D | Bounded local projection, branch and seam checks, accurate fast geometry |
| 16E | Shared Gymnasium environment, versioned Spa observations, configurable starts and sections |
| 16F | Deterministic lap, perturbed starts, performance sensitivity and physical diagnostics |
| 16G | Official environment checkers, timing and convergence, scientific figures and browser replay |

## Geometry, provenance and uncertainty

The simulation uses the frozen telemetry trajectory as its correspondence
backbone. A periodic quintic follows smoothed positions and a local
paint-constrained lateral adjustment. Gauss–Legendre integration supplies the
new horizontal station, and the final quintic and cubic span coefficients
enable inexpensive periodic queries. `reference_station(s)` returns frozen
3D arc metres and `simulation_station(q)` returns horizontal simulation
metres. The independent XY frame uses positive-left horizontal offset.
Position and derivatives are defined across the seam, including both limits
and the supported default and sensitivity surfaces.

The existing proper rigid EPSG:3812 registration uses rotation
−0.01963717420616443 rad, translation (763484.8542572816, 626924.4166069875) m,
and unit scale. Its withheld OSM block residual is 2.579 m RMS, substantial
relative to local CG clearance. The evidence review uses a separate
0.6 m allowance for identifying paint. The frozen
6,957.754758 m 3D trajectory and its 0.07159 m same-session holdout RMSE remain
scientific trajectory results. The provisional reference is 6,956.066 m in
3D and 6,948.564 m in XY. No official-length scaling was applied.

| Simulation limit provenance | Frozen station metres | Lap share |
| --- | ---: | ---: |
| September 2024 paired paint, re-intersected | 2,000.93 | 28.76% |
| Interpolation across short gaps | 705.98 | 10.15% |
| Transitions to nominal width | 1,119.96 | 16.10% |
| 12 m nominal fallback | 3,130.89 | 45.00% |

The source paired coverage was 2,003.93 m. Reconstruction on the shifted
cross sections retained 2,000.93 m, with a maximum 0.0126 m numerical
discrepancy against the re-intersected limits. This number measures
interpolation, while the actual placement still inherits the geographic and
epoch uncertainties. The width interpolation covers gaps up to 110 m.
Longer gaps transition to the nominal limit over up to 40 m at each end.
PICC vectors and April 2022 asphalt corroborate selected edges, with possible
shoulder, access road and branch ambiguities. The historical LiDAR review
strips cover selected interior pavement. These sources leave gaps in the
paired paint record. The resulting width range is 9.101–15.214 m and the peak
sampled absolute width gradient is 0.151 m/m. [Geometry manifest](../outputs/spa_simulation/spa_v1.manifest.json) · [Station provenance](../outputs/spa_simulation/spa_v1.stations.csv)

The rigid registration puts the frozen trajectory across the September left
line at frozen stations **4,970.825–5,018.823 m**. The April asphalt picks and
PICC edges track that boundary within about a metre. The earlier alignment
audit showed sensitivity to the registration hypothesis. The simulator
changes its provisional path locally and re-intersects the same paint
polylines. In the disputed interval the path shifts 2.43–4.16 m to the
right and preserves the measured asymmetry. The original rigid transform
and the paint stay fixed. The station table flags the absolute registration
and event-date interpretation as unresolved. The default drive retained
about 2.24 m minimum CG clearance in that interval in simulation. [Conflict figure](../outputs/spa_simulation/figures/spa_registration_conflict.png) · [Prior evidence review](spa_geospatial_reconstruction.md)

The default keeps all heights in telemetry-local metres. Its elevation range
is 102.377 m and grade spans −9.17% to +15.00%. The historical 0.5 m DTM
comparison used a fitted +0.954 m offset and gave about 0.191 m remaining-half
RMSE. The simulation treats this as comparative evidence and leaves the DNG
height relationship unresolved. The February–March 2022 LiDAR has 1,100
supported stations and 1,081.96 m of adjacent common lateral support
(15.55%). The bank sensitivity uses approximately 266 m of stable interior
crossfall and 494 m of modeled taper, with crossfall from −5.01% to +5.76%.
It applies the historical slope through a modeled linear cross section
where used. Verified July 2024 physical surface coverage remains **0 m**.
The historical-bank test changed the conservative lap by −0.0113 s and the
minimum clearance by +0.0006 m. The sparse, older support and registration
uncertainty favor zero crossfall as the default. [Historical source and support](spa_lidar_reconstruction.md) · [Surface figure](../outputs/spa_simulation/figures/spa_surface.png)

The provisional filters use Gaussian sigma 2 m in XY and 6 m in Z with
periodic support. The smoothing-only XYZ deviation from the frozen samples
is 0.0174 m RMS and 0.1195 m maximum. The full adjustment, including the
path move near paint, gives 0.4034 m RMS and 4.1702 m maximum. Z alone
changes by 0.00661 m RMS and 0.03968 m maximum. The smoothing-only peak
absolute horizontal curvature falls from 0.06212 to 0.05860 m⁻¹ and peak
absolute vertical curvature falls from 0.002521 to 0.002156 m⁻¹.
These differences quantify second-derivative sensitivity alongside the small
positional change. At the 1,031 m anomaly, the provisional horizontal and
vertical curvatures are approximately 0.00974 and 0.00132 m⁻¹. Multiplying
provisional spatial curvature by the squared telemetry-context speed
(85.833 m/s) still gives about 72.4 m/s². The original 75.285 m/s² estimate
came from a reconstructed trajectory and clock, with no direct measurement of
that peak. The simulator uses the actual modeled velocity and road Hessian,
and the controller uses geometric margins. The anomaly supplied no vehicle
calibration target. [Acceleration investigation](spa_acceleration_anomaly.md)

## Surface and vehicle dynamics

For horizontal center coordinates \(r_{xy}(s)\), unit left normal \(n_{xy}\),
and signed horizontal offset \(e\), the road point has horizontal position
\(r_{xy}(s)+e n_{xy}(s)\) and height \(z(s)+e b(s)\), with crossfall
\(b(s)\). The transverse surface differential has length
\(\sqrt{1+b^2}\,|de|\). Analytic derivatives provide the longitudinal and
lateral unit tangents, upward unit normal, grade, bank and height-graph
gradient and Hessian. The along-section derivative includes the offset
metric \(1-\kappa_h e\) and the lateral height term \(e b'(s)\). The
surface reports the local chart and corridor validity. Evidence and conflict
queries report the source class at station level.

The calibrated profile uses 600 kW effective wheel power, the existing dry
grip and aero coefficients, 1.14 kg/m³ air density, and closed DRS. The yaw
state is tangent-frame spin, and the heading is horizontal azimuth.
The road-frame equations project gravity onto the lifted forward, left and
normal axes. Given actual horizontal velocity \(V_{xy}\) and height Hessian
\(H\), upward normal acceleration is
\(a_n = V_{xy}^{T} H V_{xy}/\sqrt{1+|\nabla z|^2}\).
The tangent velocities \(u,v\) give 3D speed \(\sqrt{u^2+v^2}\) for aero.
The yaw connection accounts for the rotation of the lifted frame.

Total support is \(m(g_n+a_n)+A_d\). Front support is
\(f m(g_n+a_n)+A_f-(h_c/\ell)F_{g,x}\), and rear support is the remainder.
The ground force uses delivered tyre forces and rolling resistance. The
quasi-static pitch solve and load-sensitive combined-force ellipses use
the same rules as the fixed-plane model. Nonpositive total support or an
unsupported axle reports contact loss, including at a trial stage. The
moving bicycle checks the 8 m/s forward domain at every varying-road stage.
The model represents a shared surface tangent and quasi-static axle support
at the CG, with no suspension or rigid-body heave, pitch or roll dynamics.
[Equations and independent dynamics validation](spa_varying_road_dynamics.md)

The analytical checks cover fixed-plane equality, both grade signs, constant
bank, combined grade and bank, mirrored turns, mixed Hessian and sideslip,
convex and concave vertical curvature and total or single-axle loss of
support. At 31 m/s on ±0.008 m⁻¹ fixtures, the measured normal acceleration
is ±7.688 m/s² and total load is 4.181 kN crest and 16.636 kN compression.
At 10 ms the stage-resolved sinusoidal coast had peak energy drift
2.10×10⁻¹⁰ J/kg. Holding geometry fixed within each 10 ms substep raised it
to 0.18569 J/kg and changed the endpoint by 5.62 mm over 2 s. On actual
Spa one-substep probes at 4,013 control starts, holding geometry fixed
changed position by up to 9.47 μm and axle load by up to 25.0 N. The full
5 ms Spa lap differed from the 10 ms lap by 0.47 μs and 0.482 μm RMS
(6.20 μm maximum) in station-aligned XYZ. These tests support retaining
10 ms RK4 with stage surface queries. [Benchmark audit](../outputs/spa_simulation/benchmark_audit/validation_summary.json)

## Geometry queries and environment interface

The 0.25 m corridor validation found simple offset boundaries and reference,
an offset tangent-scale minimum of 0.6484 and a minimum origin clearance of
1.947 m. The nearest sampled pair with at least 75 m periodic station
separation was 52.42 m apart in XY. The spatial index seeds initial
projections. Driving uses bounded local Newton projections with the previous
unwrapped station and a displacement bound derived from the minimum local
metric. Unsupported or ambiguous projections report diagnostics. The driving
solver never switches branches using a global search. Analytical crossing
fixtures verify ambiguity and local branch selection, while seam tests cover
both signs of progress. Numerical derivatives and finite differences verify
the surface normal and height Hessian.

Across 768 representative poses, the exact comparison used earlier
provisional quintic evaluation, Gauss–Legendre arc inversion and Brent
orthogonality solves. Fast queries had maximum center XYZ error 0.125 μm,
maximum tangent angle error 1.09×10⁻⁷ rad, maximum horizontal and vertical
curvature errors 3.16×10⁻⁷ and 3.93×10⁻⁹ m⁻¹, and maximum projected station
error 0.470 μm. Exact-offset round trips on the fast model gave at most
1.09×10⁻¹¹ m station error in the drive benchmark. These are internal
numerical errors. [Query comparison and corridor checks](../outputs/spa_simulation/spa_v1.manifest.json)

`FormulaDrivingEnv(track=SpaTrack.load())` uses the ordinary float32 Box
actions `[steer, signed_pedal]` in [−1, 1], 50 ms control and five 10 ms
substeps. Reset defaults to a 15 m/s moving start and a 300 s Spa horizon.
Use `start_station_m` for a fixed origin, `randomize_station=True` for a
seeded draw across the circuit, `randomize=True` for modest pose and speed
perturbations, or `section_length_m` for bounded sections. A full lap ends
at one valid forward period from the chosen origin, while section completion
records a section time and zero laps. Points outside either asymmetric
boundary terminate on the CG limit. Backward station motion subtracts
signed progress. Time-limit expiration truncates. The finish time uses a
substep crossing interpolation, while export states retain accepted
endpoints. The default's last recorded endpoint is at 200.610 s.

`analytical-v1` retains the 16 original features and existing circle and
representative checkpoint behavior. `spa-v1` has 38 features. It preserves
the original prefix, including horizontal curvature at 0, 15, 35, 70 and
120 m. It adds curvature at 180 and 260 m with the same divisor 0.02 m⁻¹.
At 0, 30, 90 and 180 m the added surface channels are grade slope, tangent
normal curvature, horizontal crossfall and both signed boundary offsets,
scaled by 0.15, 0.01 m⁻¹, 0.08 and 6 m per offset. Current clearances and
lateral error in the prefix are scaled by half the local width. Progress
uses the episode distance as its normalization. These previews give policy
inputs for both corner braking and changing vertical support.
Checkpoint metadata identifies the observation schema, and Spa checkpoints
also bind to the geometry hash. Resume checks settings and the artifact.
Model-space comparisons reject incompatible SB3 evaluation policies.

The raw reward retains signed progress minus 1 m/s time cost and the
legacy failure debit using the episode distance. At a full Spa start the
unspent-horizon debit is about 7,274 reward units, while the valid default
run earned approximately 6,748. Each ordinary forward control generates
progress on the order of metres. A 300 m training section reduces the
distance term in that debit. At gamma 0.999 and 50 ms controls, the discount
half-life is about 34.6 s, so early decisions receive little weight from a
full-lap terminal reward. The initial PPO configuration uses sections and
keeps full-circuit evaluation. It preserves raw rewards for reproducibility.

## Controller and measured laps

The controller plans on a periodic grid of about 2 m. For candidate speeds
at most 0.25 m/s apart, it evaluates tangent-plane curvature, grade, bank,
normal acceleration, closed-DRS aero, quasi-static load transfer, calibrated
drive power and the two combined-force limits. It uses 60% of the modeled
ellipse capacity as its planning bound and a 250 N per-axle load floor.
The 10.5–50 m/s candidate range remains connected to its low-speed bound.
Lateral acceleration is capped at 8.5 m/s². Forward acceleration and braking
start from +3.8 and −5.5 m/s², with lower magnitudes where the modeled
envelope requires. Periodic forward and backward propagation in squared
speed uses 3D segment lengths. The resulting center-path plan is a
conservative feedforward approximation. During the drive, steering combines
0.12 s curvature preview, horizontal course error and yaw damping. The pedal
controller uses the target derivative, speed feedback, projected gravity and
modeled resistance. Every control goes through the public environment.

| Run | Completed | Time |
| --- | ---: | ---: |
| La Source, Eau Rouge/Raidillon, dispute, chicane and seam sections | 4/4 | 19.410, 11.427, 12.532, 16.339 s |
| Default and deterministic repeat | 2/2 | 200.601202 s each |
| Three modest seeded fixed-station perturbations | 3/3 | 200.585–200.853 s |
| Two randomized stations (3,295.987 m and 3,550.954 m) | 2/2 | 199.705 and 200.551 s |
| 5 ms substeps | 1/1 | 200.601202 s |
| 55 m/s speed ceiling | 1/1 | 198.265284 s |
| Historical-bank sensitivity | 1/1 | 200.589906 s |

There were no unsuccessful controller episodes in the preserved preflight,
main matrix, sensitivity and benchmark runs. The 55 m/s ceiling is a
controller-only sensitivity and gained 2.336 s. The default remains 50 m/s.

| Default lap measurement | Value |
| --- | ---: |
| Time-weighted mean 3D speed | 34.674 m/s (124.83 km/h) |
| Peak 3D speed | 50.0003 m/s (180.00 km/h) |
| Minimum body-forward speed | 11.736 m/s |
| Brake request active | 64.85 s (32.3%) |
| Peak normalized brake request | 0.1484 |
| Most negative 50 ms mean change of speed | −5.674 m/s² |
| Front / rear peak combined utilization | 0.5994 / 0.6063 |
| Front / rear minimum accepted axle loads | 3.583 / 4.141 kN |
| Front / rear maximum recorded endpoint axle loads | 6.983 / 8.430 kN |
| Surface-normal acceleration range at recorded endpoints | −1.654 to +2.315 m/s² |
| Minimum CG clearance over accepted substep endpoints | 1.869 m |
| RMS lateral error | 0.0541 m |
| Maximum accepted pitch residual | 9.998×10⁻⁶ N |

### Why the default lap takes 200.601 seconds

The controller spent only **34.45 s** (17.2%) at or above 49.5 m/s.
It spent **76.55 s** (38.2%) at or below 30 m/s and **42.35 s** (21.1%)
at or below 25 m/s. The straight ceiling and deliberate turn margins both
shape the average. After the first 10 s the speed tracking RMS error was
0.129 m/s, so the recorded speed mostly follows the conservative plan.
On the 1,390–2,250 m frozen-station fast section, the car reached the
ceiling with peak combined utilization only 0.437. The top speed there
reflects the controller cap despite remaining model capacity.

At La Source near frozen station 369 m and in the final chicane, horizontal
curvature reached about 0.057–0.059 m⁻¹ at sampled vehicle stations. The
8.5 m/s² lateral cap alone gives roughly 12 m/s for those radii. The car
recorded 11.76 and 11.81 m/s minimum 3D speeds in those respective windows.
The +3.8/−5.5 m/s² planning rates imply roughly 310 m to regain 50 m/s
from 12 m/s and 214 m to brake back to 12 m/s at those rates on a flat
distance estimate. Downhill or uphill gravity and combined-force margins
vary the implemented profile. These transitions explain why a 5 m/s ceiling
increase saved 2.34 s over the entire lap.

Through the sampled 930–1,100 m Eau Rouge/Raidillon window, the speed
ranged from 29.47 to 44.42 m/s, peak combined utilization was 0.581 and
normal acceleration reached +2.315 m/s² at station 1,063 m. On the curved
transition out of the climb near 1,203 m, it fell to −1.132 m/s² at
37.45 m/s, with both axles still supported at 4.58 and 6.00 kN. At the
1,031 m anomaly itself, the controller drove at about 29.5 m/s and upward
normal acceleration was about 1.15 m/s². The lap stayed above the forward
speed floor, with positive axle loads and positive corridor clearance. The tyre capacity
reserve and modest brake request explain the margin to the reduced model's
limits. The calibrated power, prior-based grip and downforce, provisional
limits and absence of race-line and DRS optimization all bound what this
engineering result can establish about real Spa performance.

[Validation matrix](../outputs/spa_simulation/validation/validation_summary.json) · [Default CSV](../outputs/spa_simulation/validation/default.csv) · [Bank sensitivity](../outputs/spa_simulation/bank_sensitivity/validation_summary.json)

## Throughput and artifacts

| Workload | Result |
| --- | ---: |
| Warm center frame | 4.19 μs/call |
| Warm full surface query | 8.67 μs/call |
| Bounded local projection | 11.96 μs/call |
| Isolated controller action | 18.86 μs/call |
| RK4 single-substep mixed-control probe, surface queries included | 1,817 substeps/s |
| Same restarted probe, surface held fixed at its initial values | 2,856 substeps/s |
| Sustained public environment, median of two action replays | 527.3 controls/s |
| Public environment with live controller | 515.8 controls/s |
| Complete default lap including trace preparation | 7.97 s wall time |
| Peak benchmark process working set | 700.7 MiB |

The independent RK4 probe starts at the first substep after each control
change and often includes an internal steering split. The sustained replay
has five substeps per control and uses the actual progression of states.
The working-set measurement includes SB3/PyTorch and controller planning
arrays. The geometry archive is 1.55 MiB. A separate load probe measured
9.32 MiB retained and 13.10 MiB peak in traced allocations. The
527.3 controls/s corresponds to 56% of the earlier
947 controls/s synthetic benchmark, whose flat road needs fewer queries.
A million Spa controls take about **31.6 minutes** of single-process
simulation. This supports multi-million-step CPU experiments. The
measurement excludes policy learning, worker IPC and evaluation overhead.
Both PPO and SAC completed inference and environment stepping with four
Windows subprocess workers, and optimization counters stayed at zero.
This smoke check establishes compatibility. Training throughput on the Spa
workload remains to be measured when training is authorized.

The trajectory exports contain time, position, XY heading, body-forward
and upward-normal vectors, spatial velocity, applied and requested
steering, throttle, brake, peak accepted substep tyre utilization, axle
support, clearance, signed progress and outcome. The body-left vector is
the cross product of the surface normal and body forward. Force columns
give the final accepted substep where available. Minima and peaks are
retained for each control as separate fields. The replay uses the accepted
XYZ and heading samples, a 2.5 m road mesh drawn from both provisional
limits, provenance colors, interactive camera, play/pause and a
timestamp-based scrubber. The browser check exercised the mesh, marker,
time display, controls and retained camera.

- [Corridor and coverage](../outputs/spa_simulation/figures/spa_geometry.png)
- [Elevation, grade, banking and curvatures](../outputs/spa_simulation/figures/spa_surface.png)
- [Local conflict and independent evidence](../outputs/spa_simulation/figures/spa_registration_conflict.png)
- [Driven path and diagnostic sections](../outputs/spa_simulation/figures_verified/trajectories.png)
- [Speed, controls, loads, utilization and clearances](../outputs/spa_simulation/figures_verified/driving.png)
- [Standalone 3D replay](../outputs/spa_simulation/figures_verified/spa_lap_replay.html)
- [Browser interaction audit](../outputs/spa_simulation/figures_verified/replay_check.json)
- [Throughput and RK4 benchmark](../outputs/spa_simulation/benchmark_audit/validation_summary.json)

## Verification and reproduction

The final suite passed 116 tests, including the 98-test baseline and focused
varying-surface, geometry and integration checks. Ruff lint and formatting,
pip check, and Git whitespace checks passed. The official Gymnasium and SB3
checkers accepted the 38-element Spa observations. Both installed analytical
checkpoints completed forward inference in their original 16-element
environments. A circle PPO policy was explicitly rejected when passed to
Spa evaluation. The protected snapshot matched for all 319 reconstruction,
calibration, independent-evidence and vehicle profile files. Published
reconstruction and calibration freeze hashes, five independent source
manifests covering 28 files, and the LiDAR archive and 27 inventoried members
also verified. The geometry NPZ, manifest and station table reproduced
byte for byte. The audit matched all 20 recorded trajectory hashes to their
summaries. A final public-environment lap after resuming the session again
matched the original default trajectory byte for byte. [Final integrity audit](../outputs/spa_simulation/final_integrity.json) · [Final lap check](../outputs/spa_simulation/final_lap_check/validation_summary.json) · [Single-process inference](../outputs/spa_simulation/training_smoke.json) · [Four-worker inference](../outputs/spa_simulation/training_smoke_4_workers.json)

From the nested FormulaRL checkout with the existing Windows virtual
environment, these PowerShell commands create a separate reproduction
directory. The geometry builder uses the existing reconstruction and
independent data files. The replay generator uses the existing Plotly package.

```powershell
$SpaPython = '.\.venv\Scripts\python.exe'
$SpaRun = 'outputs/spa_simulation/replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& $SpaPython -m scripts.verify_spa_sources
& $SpaPython -m scripts.build_spa_simulation --output "$SpaRun/spa_v1.npz"
& $SpaPython -m scripts.validate_spa_simulation --geometry "$SpaRun/spa_v1.npz" --output-dir "$SpaRun/validation"
& $SpaPython -m scripts.validate_spa_simulation --geometry "$SpaRun/spa_v1.npz" --historical-bank --case default --skip-checkers --skip-benchmark --output-dir "$SpaRun/bank_sensitivity"
& $SpaPython -m scripts.validate_spa_simulation --geometry "$SpaRun/spa_v1.npz" --case default --output-dir "$SpaRun/benchmark_audit"
& $SpaPython -m scripts.plot_spa_geometry --geometry "$SpaRun/spa_v1.npz" --output-dir "$SpaRun/figures"
& $SpaPython -m scripts.plot_spa_simulation --geometry "$SpaRun/spa_v1.npz" --input-dir "$SpaRun/validation" --output-dir "$SpaRun/figures"
& $SpaPython -m scripts.smoke_spa_training --geometry "$SpaRun/spa_v1.npz" --checkpoint outputs/training/ppo-circle/checkpoints/final-000000065536 --checkpoint outputs/training/sac-circle/checkpoints/final-000000040000 --output "$SpaRun/training_smoke.json"
& $SpaPython -m scripts.smoke_spa_training --geometry "$SpaRun/spa_v1.npz" --n-envs 4 --output "$SpaRun/training_smoke_4_workers.json"
& $SpaPython -m pytest -q
& $SpaPython -m ruff check .
& $SpaPython -m ruff format --check .
& $SpaPython -m pip check
git -c "safe.directory=$((Get-Location).Path.Replace('\','/'))" diff --check
Start-Process (Resolve-Path "$SpaRun/figures/spa_lap_replay.html").Path
```

To open the verified existing HTML from the same directory, run
`Start-Process (Resolve-Path 'outputs/spa_simulation/figures_verified/spa_lap_replay.html').Path`.
The HTML bundles Plotly and runs locally in a WebGL-capable browser.
To repeat the before/after audit against the saved protected snapshot, run
the following from the nested checkout.

```powershell
@'
import hashlib
import json
from pathlib import Path

root = Path("outputs/spa_simulation")
protected = json.loads((root / "protected_before.json").read_bytes())
for name, expected in protected.items():
    with Path(name).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"Checksum mismatch: {name}")
print(f"Verified {len(protected)} protected files")
'@ | & $SpaPython -
```

## Initial PPO configuration and remaining limits

The future starting configuration uses four CPU subprocesses, a 64×64 MLP,
gamma 0.999, GAE 0.98, 1,024 rollout steps per worker, batch size 256, five
epochs, learning rate 3×10⁻⁴ and observation normalization. It samples
300 m training sections, keeps full-lap evaluation independent of spawn,
and retains the legacy raw reward. Start with one million interactions when
that experiment is authorized. The section settings limit the failure debit
and let policies collect experience throughout the lap. Review terminal
reward magnitude and normalized observations in subsequent reward diagnostics
before interpreting full-lap learning curves. The Spa experiments used
forward inference only. [Candidate configuration](../configs/training/spa_initial.toml)

The main uncertainties are absolute registration, event-date paint and
surface, historical bank transfer, and derivative sensitivity at high
speeds. The model omits kerbs, grip changes, wheel-specific loads, suspension,
wind and wake. Track limits are evaluated at accepted substep CG positions,
so wheel footprint and between-sample boundary contact remain out of scope.
Current results validate one conservative controller and selected
perturbations on the provisional corridor.

## Suggested commit groups

1. Geometry and evidence API in `spa_track.py`, boundary/frame protocol in
   `analytical_track.py`, `build_spa_simulation.py`, `plot_spa_geometry.py`
   and `test_spa_track.py`.
2. Varying-road force and RK4 changes in `vehicle_dynamics.py` and
   `vehicle_forces.py`, `test_varying_road_dynamics.py` and
   `spa_varying_road_dynamics.md`.
3. Spa environment, integration tests, training configuration and checkpoint
   guards in `driving_env.py`, `test_surface_driving_env.py`, `training.py`,
   `training_config.py`, `training_eval.py`, `train_agent.py` and
   `spa_initial.toml`.
4. Controller, validation, replay and inference in `spa_controller.py`,
   `validate_spa_simulation.py`, `plot_spa_simulation.py` and
   `smoke_spa_training.py`, with `spa_simulation_report.md` and
   `spa_simulation_progress.md`. Generated files stay gitignored.
