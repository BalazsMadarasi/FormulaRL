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

## Independent Spa reconstruction, 11 December 2026

- The nested checkout began clean on `main`. The frozen manifest SHA-256
  remains `102964db6864969d8dd88949f1676def4c2727b4d0f80466684952a3d6cd5712`.
  The length audit verified every frozen artifact recorded in that manifest.
  The frozen 6,957.754758 m 3D length differs from the FIA 7,004 m centreline
  by 46.245242 m. The 1 m chord grid loses 0.019 m. Registered OSM
  epochs agree closely and support a metric orientation, while the
  proper similarity fit has no withheld validation advantage.
- Acquired the SPW tile and flight indexes, six September 2024 RGB
  views, five April 2022 RGB views, PICC road line and surface extracts,
  four 0.5 m numerical historical DTM clips, and 44 paired DTM/DSM samples.
  Acquired current and July 2024 OSM route versions, the national PROJ
  grid and two FIA event documents. The verify command checks 28 local
  source files from five manifests. The DTM downloader uses a pinned
  archive range index and preserves the measurement CRS.
- The diagnostic rigid Lambert 2008 alignment has 2.46 m route residual
  RMSE and 2.58 m held-out block RMSE. The separate September corridor
  check shows a crossing at roughly 4,971–5,018 m. April pavement and
  PICC road edges corroborate its position. The crossing is sensitive
  to the fit model. The candidate control line is roughly 22–26 m
  upstream of three inferred native lap-timing seams. A well-distributed
  event-dated control network remains unavailable.
- Exported 13 partial September 2024 white-marking pairs over
  approximately 859 m (12.35% of the lap). The median measured width
  is 9.84 m and unsupported stations are explicit. July race-day
  equivalence remains unresolved.
- Compared all 6,958 reference stations against historical DTM.
  A +0.954 m fit-half offset gives 0.191 m remaining-half RMSE.
  Fitted 23 historical raster surface patches inside visually selected
  pavement strips. Only one crossfall sign survives the stated
  sensitivity scenarios. Simulator-ready surface coverage is zero.
- The reproduced Hamilton peak remains 75.285 m/s². Same-lap and
  other-driver diagnostics support a short high model-derived load
  region. Measured imagery and historical elevation support broader
  turn and climb without resolving instantaneous peak curvature.
- The geospatial data specialist found the numeric DTM archive and
  authored SPW/FIA acquisition and pixel collection. The numerical
  geometry specialist authored registration, archived OSM comparison
  and station-normal intersection logic. The vehicle physics specialist
  reproduced the acceleration and analyzed timing, curvature and load
  sensitivity. The resumed session used those results directly.
- Final verification passed 54 pytest tests, Ruff lint, Ruff formatting
  for 60 Python files, and Git whitespace checks. Three focused tests
  cover signed surface slopes, adjacent raster tiles, and periodic grade
  support. A fresh acquisition produced four byte-identical DTM clips.
  The separate offline replay reproduced all 30 compared artifacts byte
  for byte. The frozen manifest and all 13 files recorded in the freeze
  and held-out artifact tables matched their SHA-256 checksums.
- The next milestone is survey-tied registration and dated surface
  coverage. Obtain the 15 SPW historical LAZ tiles using the subset
  order, then inspect the return classes and flight strips. Seek July
  2024 as-built paint and surface data and stable geolocated control
  features before choosing a final physical model.
  [Commands and manual acquisition](spa_independent_track_data.md) ·
  [Geospatial results](spa_geospatial_reconstruction.md) ·
  [Acceleration investigation](spa_acceleration_anomaly.md)

## Classified LiDAR reconstruction, 12 December 2026

- The nested checkout was clean at the start. The existing virtual
  environment passed 54 tests, Ruff lint and Ruff formatting. The SPW
  subset ZIP and its extracted LAZ files are present locally.
- Tasks 9A–9F are in progress. The ingestion workstream verifies the
  provider archive, decodes tile metadata and builds a bounded corridor
  cache. The surface workstream consumes the reviewed candidates and
  fits historical local geometry. The validation workstream is checking
  the two imagery epochs, disputed horizontal corridor and works records.
- Five April 2022 RGB views were rendered in station–lateral coordinates.
  The first extraction uses conservative interior strips across Eau
  Rouge, Raidillon, a middle-sector switchback, the disputed corridor
  and the control straight. The strip anchors and exclusions are
  recorded in `configs/spa_lidar_pavement_strips.json`. The masks extend
  the earlier raster patch investigation. The April image and February–
  March point measurements retain separate acquisition dates.
- The first real inventory verified the archive members, decoded
  159,930,234 returns from 24 LAZ tiles, and cached 17,952,617 returns
  in the 15 circuit-corridor tiles. The first pavement run reviewed
  1,124.96 m across five strips and retained 62,904 SPW class-2 returns.
  An additional 126,786 screened class-0 observations are available
  for classification sensitivity. The baseline uses class 2.
- The frozen manifest and all 13 freeze and held-out hashes match.
  The five independent source manifests still verify all 28 files.
  Final artifacts are in `outputs/independent/spa/lidar/`.
- Tasks 9A–9F are complete for the available evidence. Historical LiDAR
  supports 1,100 stations, with 1,081.96 m between adjacent measurements
  sharing lateral support. Crossfall sign survives the tested
  perturbations at 1,068 stations. There are 730 supported LiDAR
  heights at the provisional telemetry lateral position.
- September white-marking coverage increased by 1,144.96 m to
  2,003.93 m. The existing rigid registration and frozen path were
  retained. New historical measurements corroborate a pavement-to-
  shoulder transition in the disputed bend and add vertical and
  cross-section evidence near the acceleration peak. The July
  instantaneous racing line and acceleration remain unresolved.
- The conditional transfer screen finds 160 m for assumption review.
  July 2024 validated three-dimensional surface coverage is 0 m.
  The historical cross-section query reports its source dates and
  explicit validity. An integrated July Spa simulator needs approved
  geometry, gap and boundary assumptions or event-date data.
- The full suite passed 58 tests, Ruff lint, Ruff formatting and Git
  whitespace checks. Replays matched 38 generated artifacts byte
  for byte. Raw and derived bulk files remain gitignored.
  [LiDAR results, geometry contract and offline commands](spa_lidar_reconstruction.md)
