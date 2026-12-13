# Spa simulation checkpoint

## Milestone 6 completed · 13 December 2026

- The nested checkout began on `main` with 98 tests passing. All scientific
  reconstruction, independent evidence and calibration inputs remain
  available under their existing paths. The final audit matched 319
  protected files, the five independent manifests and the LiDAR inventory.
- The versioned geometry lives at `outputs/spa_simulation/spa_v1.npz` with
  companion manifest and station table. SHA-256
  `10f78e990aa75228e463247f1d725f0ed3f9d4a8847b06a45c13a8fedd31ac16`.
  The files in `outputs/spa_simulation/reproduction/` match byte for byte.
- `validation/validation_summary.json` in the simulation output directory
  records 4/4 sections and 9/9 full laps. The 200.601202 s default is
  byte-identical to its repeat and the final post-resume check in
  `final_lap_check/`. The two random-station laps and the
  historical-bank and 5 ms sensitivities completed. The 55 m/s controller
  ceiling case completed in 198.265284 s.
- `benchmark_audit/validation_summary.json` includes the 527.3 controls/s
  sustained result and the frozen-versus-stage-resolved road comparison.
  Official Gymnasium and SB3 checkers passed. Single-process and four-worker
  inference verified both learning pipelines with zero optimization.
- The scientific figures were inspected. The browser-openable replay in
  `figures_verified/spa_lap_replay.html` follows the default lap CSV and was
  checked for playback, scrubbing, camera rotation and recorded marker motion.
- 116 tests, Ruff lint and formatting, pip check and Git whitespace checks
  passed. The 4,971–5,019 m frozen-station registration conflict remains
  flagged, and July 2024 verified surface coverage remains zero.
- Work is uncommitted. The candidate PPO setup is available for a future
  training milestone. No PPO or SAC learning was run.

[Scientific report and reproduction commands](spa_simulation_report.md) ·
[Varying-road equations and tests](spa_varying_road_dynamics.md) ·
[Final integrity audit](../outputs/spa_simulation/final_integrity.json)
