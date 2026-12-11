# Circuit reconstruction checkpoint

## Initial state

- The nested FormulaRL checkout started clean on `main`. Prepared 2024
  qualifying datasets and previous reconstruction and baseline artifacts exist
  locally. The initial suite passed 31 tests, Ruff lint and Ruff formatting.
- Development uses only reconstruction position CSVs. The validation position
  assets remain sealed until the selected full fit, baselines, and configuration
  have been written and checksummed.

## Execution order

1. Implement continuous periodic fitting and exact local reprojection. Verify
   synthetic geometry, robustness, ordering and integration.
2. Rebuild correspondence, baselines and weights in each training fold. Run
   feasibility, coarse search, refinement and sensitivity analysis. Persist
   per-fold outputs so interrupted runs can resume.
3. Use fold residuals and derivative diagnostics to choose and freeze a
   candidate. Refit all reconstruction drivers and export the continuous spline
   and true-arc table. Run sealed held-out evaluation against the frozen curves.
4. Verify deterministic reproduction, complete independent review, summarize
   results and document independent Spa data sources.

## Numerical implementation and first experiments

- The joint model uses a cyclic cardinal cubic basis and separate horizontal
  and vertical second-derivative penalties. It solves an augmented, weighted
  least-squares system by rank-revealing SVD. Huber IRLS uses independent
  residual scales for radial XY distance and absolute Z distance. Reprojection
  uses the corresponding weighted XYZ metric in an immutable local corridor.
- The projector checks all real in-span stationary candidates and the corridor
  bounds. Updates that would cross the seam into the wrong winding, introduce
  a step reversal, or move to an ambiguous or corridor-boundary solution leave
  the preceding parameter in place. The optimizer keeps the last accepted fit.
- The real-data feasibility runs completed for all three folds and the full
  reconstruction split. The coarse sweep compared 15 fixed fits plus four
  baselines. All four baselines scored every omitted observation. The best
  coarse positional result used 12 m knot spacing and has 0.07861 m pooled
  spatial RMSE. The native baseline has 0.10996 m.
- The first refinement tested both robust scales, independent Z robustness,
  all three weighting options and iterative fitting. Strict iterative fits
  reached the 80-step budget while successive modifications were small.
  Their agreement with omitted drivers stayed close to fixed-fit results.
  Balanced penalties and local sensitivity were added to the final sweep.
- Experiment artifacts and per-fold checkpoints are in
  `outputs/reconstruction/experiments/`. Re-run a stage to resume. A code,
  dependency or input change invalidates affected fold checkpoints.
- The continuous path loader and evaluator were independently tested against
  adaptive quadrature and across the periodic seam. The research report
  documents Walloon imagery, mapping and elevation data, plus FIA references.
- This stage used reconstruction positions exclusively.

## Completed

- The final experiment tables contain 38 configurations and 114 completed
  fold runs. Every candidate projected all 1,294 omitted observations.
  The selected fit uses a fixed joint spline with 12 m target knots, equal
  driver mass and penalties of 512 m⁴ and 8,192 m⁴. Its pooled 3D RMSE is
  0.07846 m. The formal rationale records the choice before validation.
  [Frozen selection](reconstruction_selection.md)
- The full reconstruction produced the continuous path, a 6,958-row
  true-arc table, four baseline curves and the freeze manifest under
  `outputs/reconstruction/final/`. Manifest SHA-256 is
  `102964db6864969d8dd88949f1676def4c2727b4d0f80466684952a3d6cd5712`.
- Held-out evaluation ran after freezing. It projected all 1,326 validation
  observations on each frozen model. The selected model's 3D RMSE is
  0.07159 m and its p95 is 0.12545 m. The selected length is 6,957.754758 m.
- A repeat freeze in a fresh directory reproduced every frozen artifact
  hash. A repeat held-out score reproduced all three evaluation table
  hashes. The Task 4 and 5A scripts also ran successfully against the
  original prepared dataset with alternate output locations.
- The numerical, validation and engineering reviews are complete. Findings
  were addressed before freeze. Four figures and the scientific report
  document geometry, comparative validation and known limitations.
  [Report and commands](reconstruction_report.md)
- Final verification passed all 41 pytest tests, Ruff lint and Ruff format.
- The next milestone is independent geometric alignment. Confirm Spa-area
  imagery tile dates and PICC feature contents, then register telemetry
  against dated map control. Investigate track surface and banking once
  a source for the relevant race configuration is verified.
  [Independent Spa geometry sources](spa_independent_track_data.md)
