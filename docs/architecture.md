# Software architecture

The project separates fitting a road, stepping a vehicle and evaluating a driver.
The files between those stages let a policy use the same surface and plan
throughout training, evaluation and replay.

```text
FastF1 positions -> prepared laps -> periodic fit -> ReferencePath
SPW imagery + LiDAR + OSM registration ---------> SpaTrack
OpenF1 car data -> calibrated VehicleParameters ----+
SpaTrack + vehicle + road -> optional RacingPlan   |
                         |                         |
                         v                         v
               FormulaDrivingEnv <---- controller or policy
                         |
                evaluation JSON + replay CSV -> browser
```

## Boundaries

| Component | Responsibility |
| --- | --- |
| [Telemetry](../formularl/telemetry.py) and [synchronization](../formularl/synchronization.py) | Load native streams and compare distance over common intervals |
| [Periodic correspondence](../formularl/periodic.py) and [regularization](../formularl/regularized.py) | Assign ordered stations and fit periodic coefficients |
| [ReferencePath](../formularl/reference_path.py) | Query the frozen 3D trajectory by arc length |
| [SpaTrack](../formularl/spa_track.py) | Query the simulation corridor, local surface, limits and projection |
| [Vehicle forces](../formularl/vehicle_forces.py) and [dynamics](../formularl/vehicle_dynamics.py) | Resolve per-axle demands and advance state |
| [Driving environment](../formularl/driving_env.py) | Expose Gymnasium reset, action, observation, reward and terminal semantics |
| [Training configuration](../formularl/training_config.py) | Select circuit, vehicle, observation schema and optional plan |
| [Evaluation](../formularl/training_eval.py) | Evaluate a driver and export episode summaries and traces |

The circle and representative circuits use analytical geometry. They exercise
the same control interface without requiring the geographic data pipeline.
Spa uses horizontal distance along the simulation reference for timing and
a signed lateral coordinate for projection. See [track reconstruction](track_reconstruction.md)
for the relationship to the original telemetry.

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

## Geometry and optimization

- The line is a periodic, left-positive cubic B-spline offset over the original 6,948.564 m Spa station. The line's 3D position and derivatives use the frozen track's offset chart, including the XY station metric, grade and modeled crossfall. The cost uses signed in-surface curvature. Normal curvature is projected separately for axle support. The path length integrates the actual derivative of the lifted line.
- A rectangular horizontal planning envelope uses 1.0 m half-width and 2.8 m forward and rear reach from the CG as explicit engineering assumptions. The uncertainty allowance is 0.50 m on paired paint, 1.00 m on interpolation and transitions, and 1.50 m on nominal or disputed boundaries. Coefficient bounds intersect the asymmetric corridor over each spline basis function's dense support, with a further 0.15 m fitting reserve. The fixed-centerline comparison reports its uncertainty-margin residual separately and still requires positive physical footprint clearance.
- The default mesh uses approximately 10 m between knots, 2 m between speed nodes and their midpoints for optimization, and at most 0.50 m between dense audit samples. The audit checks the positive chart metric, CG and sampled footprint, center projection branch, local footprint projections, nonadjacent chord intersections and one-sided seam continuity. It compares fine and coarse length, curvature and traversal estimates. The footprint audit samples corners and side midpoints at each pose. Clearance between samples remains a numerical approximation. The provisional corridor and footprint assumptions define simulator feasibility. [Simulation geometry and evidence](track_reconstruction.md)
- The first fit minimizes the integral of geodesic curvature squared, with a 10⁻⁵ weight on length and 10⁻⁷ weight on the station integral of squared offset. It uses bounded L-BFGS-B with a configurable iteration limit. A finite, certified fit can be exported at the iteration limit. If the proposed fit fails the dense checks, the planner tries smaller fractions of its displacement from the feasible seed and records the outcome.
- Minimum-time refinement starts from the certified curvature fit. It tries bounded spline perturbations around low-speed regions and resolves the full periodic speed profile for each trial. A trial replaces the incumbent only when estimated total traversal time improves and the finer geometry and force checks pass. The report retains accepted incumbent coefficients and the time and outcome of each trial. The trial budget bounds the search and provides no global optimality guarantee.

## Planning and control

The [speed solver](../formularl/spa_speed_profile.py) propagates a periodic
envelope in squared speed over the lifted line. On a segment of length ds
the change in squared speed is twice the segment acceleration times ds.
The forward drive and backward braking constraints interact across the seam.
The solver checks both axles at entry, midpoint and exit. A denser audit
checks limits on both sides of segment boundaries.

[Plan export](../formularl/spa_racing_plan.py) stores sampled geometry, speed,
acceleration and cumulative time in NPZ with a companion manifest. Fixed-line
reprofiling reuses the geometry. The manifest binds the plan to vehicle and
road parameters, banking mode and simulation geometry. Keep the corresponding
expert settings beside the plan.

[SpaController](../formularl/spa_controller.py) combines preview and feedback.
Its optional traction reserve reduces drive when rear lateral demand is high.
The M13D controller factory smooths only the periodic curvature lookup with a
4 m Gaussian. The blend rises from zero to one over 55–65 m/s of planned
speed. It leaves the frozen plan, feedback and policy action channels intact.
The [minimum-time planner](../formularl/spa_minimum_time.py) writes the same plan
format, and the [limit controller](../formularl/limit_controller.py) follows it.
The [adaptive driver](../formularl/adaptive_driver.py) holds such controllers for several
grips, estimates the grip and can let a learned policy drive for it.
[Racing](../formularl/racing.py) adds a second car on the same road to the vectorized simulator.
`SpaController` stays unchanged because the M13 evidence pins its hash.
A planned flying time assumes perfect tracking. The simulator instead evolves
slip, steering actuator state and speed from the recorded start.

## Execution and replay

Run the Python entry points with `python -m scripts.<module>` from the repository
root. The installed package contains `formularl` and the two vehicle profiles.
Scripts, scenario files, local observations and the browser belong to the checkout.

The [experiment runner](../scripts/run_experiment.py) expands a TOML recipe into
ordered commands. Step prerequisites prevent failed candidates entering later
stages. Step receipts bind arguments, sources, environment versions, input hashes
and output hashes. A run can reuse an existing step only after identity checks.
Fresh repeat runs use distinct roots to avoid reusing the first result.

Each evaluation contains an episode list, provenance, track CSV and per-seed
traces. In a trace, row i contains the state before the action recorded on
row i+1. The final accepted endpoint can fall after the interpolated finish.
The longitudinal diagnostic reconstructs numerical controller commands at the
pre-action state. For policy traces it checks the applied pedal mapping instead.

The [viewer exporter](../scripts/export_viewer.py) builds browser assets
for the circuits of the
[registry](../configs/circuits.toml) from local geometry and recorded trajectories. The
[live server](../scripts/live_server.py) sends the same columns while a lap is simulated. The renderer interpolates
the recorded pose by timestamp. Presentation meshes, terrain corrections and
scenery never enter contact calculations or policy observations.
