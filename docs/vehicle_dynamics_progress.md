# Vehicle dynamics checkpoint

## Baseline and scope

- The nested repository started clean on `main` at `1161856`. The existing virtual environment passed 58 pytest tests, Ruff lint and Ruff formatting.
- The reference trajectory is 6,957.754758 m long and represents reconstructed telemetry. Historical adjacent LiDAR stations share 1,081.96 m of lateral support. September 2024 white-line coverage is 2,003.93 m. Validated July 2024 surface coverage is zero.
- Workstreams cover force models and parameter provenance, analytical experiments, and focused tests and benchmarking. The integration workstream owns simulation stepping and the optional historical fixture.
- Analytical planes define the main validation domain. The local historical check will query a supported cross-section at its source epoch and keep its July validity flag. Validation uses no reconstructed wet qualifying data.

## Implementation decisions

- The bicycle uses a six-component planar rigid-body state plus steering angle. A supported minimum forward speed bounds the coupled dynamic equations. The exact straight-motion subsystem covers launch and stopping without a slip-angle velocity offset.
- The default integrator candidate is classical RK4 at 0.01 s, with forward Euler for comparison. Controls and plane inputs are held across each step. The brake command takes priority over simultaneous propulsion.

## Completed experiments

- Tasks 10A–10E are implemented. The force workstream checked 1,000 deterministic cases against a Brent pitch solve and measured a maximum front-load discrepancy of 1.09 × 10⁻⁵ N. The engineering workstream swept 12,000 supported states and found a maximum pitch residual of 9.96 × 10⁻⁶ N and ellipse utilization equal to one within floating-point roundoff.
- The first work-integral checks used 10 ms power samples and missed the specified tolerances. The final analytical run used 2.5 ms samples for the independent work integrals, held the original limits and measured 0.0546 J drag and 0.5075 J steering-work defects. All 25 declared checks passed. A fresh replay matched all 17 synthetic artifacts and the historical JSON byte for byte. All nine plots were reviewed.
- The near-floor fixture showed that Euler at 20 ms amplifies yaw disturbance. RK4 at 10 ms damped it and had 1.60 µm maximum position difference against the 1.25 ms reference in the smooth convergence maneuver. RK4 at 10 ms is the selected default.
- The historical check used two supported February–March 2022 cross-sections at 1,030.963661 and 4,984.824298 m. Both retained the historical status and explicit July invalidity. The independent ENU projection and normal support matched within 10⁻¹² N, and the queries rejected unsupported offsets and stations.
- Profiling located the largest cost in pitch/load closure. An exact first trial for unsaturated unsteered forces saved 18–45% of standalone force-solve time in the tested straight cases. The final sustained single-process benchmark recorded 9,937 Euler and 3,329 RK4 steps/s, with endpoint diagnostics off.

## Verification and handover

- Tasks 10A–10G are complete in the reduced vehicle scope. The 71-test suite passed, including 13 focused new cases. Ruff lint and formatting and Git whitespace checks passed.
- 210 existing output checksums matched the start-of-milestone snapshot. The documented frozen manifest SHA-256, 10 frozen artifacts, three held-out evaluation tables, three held-out position files and all 28 independently manifested Spa source files also verified. New results are ignored by Git. No commits or pushes were made.
- Final artifacts are under `outputs/vehicle_dynamics/`. The report records numerical results, hardware, validity, reproduction commands and the next calibration and environment work. [Scientific report](vehicle_dynamics_report.md) · [Parameter provenance](vehicle_parameters.md)
