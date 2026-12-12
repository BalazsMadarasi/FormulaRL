# Core driving environment checkpoint

- Phase A started from the clean nested checkout at `a981012`. The 85-test baseline, Ruff lint and formatting for 91 files passed. Hashes of 852 previous output, configuration and core physics artifacts were recorded in `outputs/environment/protected_before.json`.
- Gymnasium 1.4.0 and its essential dependencies were installed into the existing virtual environment. The environment is an optional dependency.
- Use an analytical circle and a convex circuit with exact arc-length clothoid and constant-curvature pieces. Use continuity-constrained projection, centre-of-gravity track limits, signed progress and the existing calibrated bicycle. Check physical validity and track limits at 10 ms substeps.

- The official Gymnasium checker passed. The controller completed the 65 m-radius circle and 1,060.115 m representative circuit through ordinary reset and step calls. Three default representative traces matched exactly in one process, and all eight perturbed starts completed.
- The validation recorded positive axle loads, peak force utilization of 0.906 across perturbed cases, and no off-track states in successful laps. The brake-to-low-speed and off-track probes terminated after 10 and 20 ms. The backward probe earned negative progress, and 100 cartesian seam oscillations accumulated about 5e-12 m.
- Generated and reviewed the three static circuit, rollout and reward figures. The focused geometry and environment tests brought the suite to 93 passing tests. Sustained CPU benchmarks are being repeated in isolation, with a matching-session physics-only reference.

- Final isolated benchmark measured 947 environment steps/s and 4,736 physics substeps/s with the live controller. Recorded actions measured 909 and 4,545 steps/s. The bare bicycle on exactly the same lap measured 5,834 substeps/s and reached the identical endpoint. The original physics-only workload replay measured 3,365 substeps/s.
- The fresh-process rollout replay produced the same experiment outputs and the same three figures. The build packaged Gymnasium as an optional extra and retained the exact calibrated TOML bytes. The [environment report](environment_report.md) records the API, reward contract, all experiments, reproduction commands and provisional Spa requirements.
- Tasks 12A?12G are complete. Final verification passed all 93 tests, both Ruff checks, and Git whitespace checks. The replay matched 19 files, all 852 protected hashes and 28 independent source checksums verified, and generated outputs are ignored.
