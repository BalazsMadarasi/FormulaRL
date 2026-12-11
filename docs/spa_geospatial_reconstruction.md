# Spa-Francorchamps geospatial reconstruction

## Status

| Task | Result |
| --- | --- |
| 8B · Acquisition | Acquired dated SPW imagery and metadata, PICC road vectors, numerical historical terrain clips, sparse official DTM/DSM samples, two FIA event PDFs, and current and archived OSM geometry. The source index identifies the LAZ tiles needed for direct deck and crossfall checks. |
| 8C · Registration | Provisional metric alignment in Belgian Lambert 2008 (EPSG:3812). The map fit rejects reflection. Independent imagery constrains parts of the corridor and exposes a local discrepancy. Survey-quality registration remains unresolved. |
| 8D · Verification | Quantified the length gap, historical elevation and multi-scale grade agreement, and broad horizontal heading changes. Reproduced the speed–curvature diagnostic. |
| 8E · Boundaries | Measured both white-marking edges for approximately 859 m in 13 fragments from September 2024 imagery. July equivalence is unresolved. |
| 8F · Surface | Estimated 23 historical interior DTM patches with explicit sensitivity and validity fields. All circuit stations remain unsupported for a July 2024 simulation surface. |

The telemetry reference remains in its original frame and has 3D length
6,957.754758 m. The alignment, shape comparisons and partial road measurements
are separate work products. The length audit verifies the frozen artifact hashes.

## Acquisition and reference frames

The SPW 2024 tile index identified four Spa sources named
`ORTHO_2024__00620131`, `ORTHO_2024__00630131`, `ORTHO_2024__00620132` and
`ORTHO_2024__00630132`. The six local exposure footprints and tile metadata
date to 1 September 2024. The six bounded WMS requests were saved
as adjacent 0.25 m EPSG:31370 RGB GeoTIFF views using their requested map
extents. The local index reports a 0.252 m planimetric statistic for these
source tiles. Rendering, line width, glare, local orthorectification and
interpretation add uncertainty to the extracted marks. September follows
the June 2024 tarmac and white-line changes and the Grand Prix by 35 days.
The images establish the September state. The original acquisition bands
and July survey drawings would improve epoch and edge identification.
[SPW orthophotos and source metadata](spa_independent_track_data.md)

The five 0.25 m historical RGB views use the same projected grid and
18 April 2022 imagery. Their four underlying `ORTHO_2022_HIVER__` tiles
have the same four grid suffixes as the 2024 sources. The Spring 2022
tile index gives 1 m nominal planimetric accuracy for these tiles. The
SPW LiDAR index gives local flight dates of 28 February and 3 March 2022,
horizontal EPSG:3812 and Ostend/DNG vertical EPSG:5710. The imagery follows
those flights and the 16 March reopening. The circuit had works at
Raidillon and other sections that winter. The as-built state at flight
time remains uncertain section by section.
[2022 imagery catalogue](https://geoportail.wallonie.be/catalogue/65a07fc7-b1d8-4bb3-b5c6-d0019a782097.html) ·
[Circuit operator's March 2022 account](https://www.spa-francorchamps.be/en/news/258_2022-a-season-turned-to-the-future-both-on-and-off-the-track)

The four 0.5 m single-band DTM clips come from a public Mapterhorn
re-encoding of the SPW DTM. Exact TAR member offsets are pinned to an ETag
and the acquisition checks each header and HTTP byte range. The 44 direct
official DTM/DSM pairs come from the SPW identify endpoint. The clip's
nearest-pixel heights match all 44 official DTM values to 0.00060 m RMSE
and 0.00101 m maximum error. Bilinear values differ by 0.00887 m RMSE.
These numbers verify data transfer and pixel matching. The DTM catalogue
reports approximately 0.5 m nominal planimetric and 0.12 m nominal
absolute elevation accuracy. Raw classified LAZ and a dense numeric DSM
were unavailable through the acquired public extracts. The relief WMS
TIFF probe delivered RGB visualization.
[SPW DTM catalogue](https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html) ·
[Mapterhorn source archive](https://data.source.coop/mapterhorn/mapterhorn/sources/bewallonie.tar)

The PICC AOI includes 1,544 road lines and 49 road surfaces. The surface
polygons are derived features with undefined per-feature XY/Z accuracy
and no source survey listed in the extract. Many `VOB` road-edge and
`MLC` continuous-marking lines have nominal 0.3 m XY photogrammetry
metadata and missing survey dates. The source remains useful for finding
candidate edges, structures and branches. The OSM route was checked against
the FIA layout with the pit-lane member excluded. The July 29 snapshot of
relation 284560 is version 19 and relevant member edits predate the June
work. The current snapshot is version 23 with main-way edits into 2026.
Edit times describe the database and leave the underlying survey dates
unknown. [PICC and FIA source links](spa_independent_track_data.md) ·
[OSM relation 284560](https://www.openstreetmap.org/relation/284560)

SPW data use CC BY 4.0 with source attribution and identification of
modifications. The OSM geometry retains ODbL attribution and applicable
share-alike requirements. The Belgium datum grid is attributed to IGN/NGI
under CC BY 4.0. FIA notices are publicly readable and stay local. The
workspace manifests give URLs, dates, coverage and checksums.
[Acquisition and licence details](spa_independent_track_data.md)

## Geographic registration

The diagnostics use ETRS89 / Belgian Lambert 2008, with GIS positions in
easting/northing order. The soft-L1 fit uses distances to OSM line
segments within a cyclic progress window. Eight contiguous blocks were
omitted in turn. The proper rigid solution maps column-vector local XY
to grid XY by a counterclockwise rotation of −0.019637174206 rad
(−1.12513°) and translation of `[763484.8542573, 626924.4166070]` m.
Scale is 1. The source Z stays in local metres. The transformation and
matched and withheld residuals are in `registration/`.

| OSM hypothesis | Full fit RMSE | Blocked RMSE | Scale |
| --- | ---: | ---: | ---: |
| Current proper rigid | 2.456 m | 2.579 m | 1 |
| Current proper similarity | 2.399 m | 2.581 m | 0.9987346 |
| July 2024 proper rigid | 2.453 m | 2.574 m | 1 |
| July 2024 proper similarity | about 2.40 m | 2.579 m | 0.9987663 |
| Current reflected rigid | about 671 m | about 1,029 m | 1 |

Matched OSM residuals include the lateral separation between the two paths.
Held-out block RMSE ranges from 1.79 to 3.17 m. Omitting one block changes
rotation by at most 0.0384°, translation at the path centroid by at most
0.406 m, and position by at most 1.042 m anywhere on the lap. Current and
archived OSM rigid positions differ by at most 0.032 m. These are model
sensitivity checks using a shared mapping source. They leave systematic
map error and path position unresolved. The installed PROJ national grid
changes the Lambert 2008 to Lambert 72 conversion by about 0.051–0.053 m
at Spa compared with the no-grid transformation used for original picks.
The EPSG operations report 0.01 and 0.2 m nominal transformation
accuracy, respectively.

The July FIA diagram distinguishes the start and control lines. September
imagery shows plausible transverse candidates at wrapped reference station
6,932 m and about 96 m after the seam. Their separation along the frozen
path is approximately 122 m. The official distance and lap count imply
a 124 m start/control offset. The nominal timing seam estimates from the
three native reconstruction laps are 21.7, 26.1 and 26.2 m downstream
of the earlier stripe under the rigid solution. Possible stripe
misidentification and the relationship between the timing and position
clocks prevent using these features as surveyed controls. A single
straight would provide limited spatial leverage even with known crossing
times. [FIA event decision documents](https://www.fia.com/documents/championships/fia-formula-one-world-championship-14/season/season-2024-2043/event/Belgian%20Grand%20Prix) ·
[Official race distance and lap count](https://www.formula1.com/en/racing/2024/belgium)

## Length, elevation and curvature

FIA Appendix O Article 8 gives the track centreline convention between the
required white lines. Its field method averages both edge lengths, and the
alternative combines the horizontal centreline and longitudinal profile.
The July 2024 FIA circuit map labels the centreline 7.004 km. The actual
Spa survey and computed edge lengths remain unavailable.
[2024 Appendix O, Article 8](https://www.fia.com/sites/default/files/appendix_o_2024_published_11.06.2024_0.pdf#page=22) ·
[FIA event map](https://www.fia.com/sites/default/files/decision-document/2024%20Belgian%20Grand%20Prix%20-%20Event%20Notes%20-%20Circuit%20Map%2C%20Pit%20Lane%20Drawing%20and%20Red%20Zones%20V2.pdf)

- Frozen horizontal arc length is 6,950.237605 m. Elevation adds 7.517153 m.
  The remaining official-to-frozen spatial gap is 46.245242 m, or about
  0.66% of the official length.
- The frozen 1 m chord grid loses 0.019 m against the continuous 3D curve.
  Chords at 5, 10 and 20 m lose 0.472, 1.879 and 7.328 m respectively.
  The four original baseline lengths span 6,952.317–6,958.439 m. These
  bound the observed effect of the evaluated mathematical models, with
  shared telemetry systematics still possible.
- The current OSM route is 7,003.499 m in Lambert 2008 and 7,003.968 m on the
  WGS84 ellipsoid. The archive is 7,003.821 m and 7,004.289 m respectively.
  The grid-to-ellipsoid change is about 0.47 m over the lap. The additional
  ground-height scale term is of order half a metre at Spa elevations.
  Neither convention resolves a 46 m discrepancy.
- OSM grid length exceeds frozen XY length by 53.262 m, including about
  20.27 m in the first 880 m and 15.87 m from 6,098 m to the seam under
  matched progress. The partial September midpoint chords exceed the
  corresponding frozen XY chords by 0.967 m over the measured fragments.
  These comparisons demonstrate dependence on the path and local region.
  The remaining contributions from racing trajectory, centreline convention,
  shared timing/geolocation effects and dated configuration changes remain
  unresolved. Matching the official distance by scaling would require about
  +0.665% isotropic scaling. The map-derived similarity scale implies
  approximately −0.127% in XY with no blocked-validation gain.

The DTM covers all 6,958 approximately 1 m reference stations. Terrain and
telemetry ranges are 102.300 m and 102.393 m on this grid. A single
+0.954 m median terrain-minus-telemetry offset fitted on the first half
gives on the second half a −0.001 m median residual, 0.191 m RMSE and
0.463 m absolute p95. The empirical offset includes any telemetry
measurement-height difference and local systematics. The telemetry's
vertical datum remains unknown. The 44 sparse paired service values have a 0.065 m
median DSM-minus-DTM gap and a 1.035 m maximum, at the left-offset sample
near 1,220 m. DTM and DSM share the same flight data. Close agreement
screens some obstructions and leaves road-deck identity to visual or
point-cloud evidence. A ±4 m lateral sampling swath has 0.265 m median DTM
relief, with p95 0.462 m. This is a sensitivity scenario, without an
assumed distribution for horizontal errors.

| Nominal along-track secant window | Grade residual RMSE, percentage points | Inclination-change-rate residual RMSE, rad/m |
| --- | ---: | ---: |
| 20 m | 0.318 | 0.000202 |
| 50 m | 0.219 | 0.0000613 |
| 100 m | 0.156 | 0.0000248 |

The measured broad climb and turns support the gross trajectory shape.
The inclination comparison uses secants at separated stations to avoid
interpreting raster second differences as local vertical curvature.
Near reference metre 1,031, the September white-line midpoint shows
4.84°, 13.61° and 17.60° of heading change at 20, 40 and 60 m separation.
The frozen path gives 9.94°, 16.85° and 20.28°. The July and current OSM
curves contain a 17.4 m chord at that location and give a similar broad
turn. Position support and lateral path differences limit the inference
about the instantaneous trajectory curvature. The reproduced Hamilton
peak is 75.285 m/s² (7.677 g) at 1,031.135 m and 309 km/h. The same-model
lobe above 70 m/s² is about 6.14 m wide, and nearby samples from LEC and
VER also show elevated values. Timing perturbations of ±120 ms leave the
result at 75.04–75.29 m/s² at fixed position. Other frozen curvature
models give 56.59–92.00 m/s² at their nearest corresponding XY.
[Acceleration reproduction and sensitivity](spa_acceleration_anomaly.md)

## Partial boundary geometry and the disputed left edge

Visual tracing used the thin white marking at the main racing asphalt.
Kerbs, coloured runoff, service roads and parallel pit-lane paint were
inspected separately. The deliverable has 206 georeferenced anchors and
13 paired fragments. Points between anchors are straight chords. The
cross-section evaluator searches only each fragment's declared station
range. It checks signed ordering, uniqueness and transversality. The
exported fragments passed self-intersection and pairwise crossing checks.
Supported sections cover 859 sampled stations, approximately 859 m or
12.35% of the lap. The gap ranges in `boundaries/summary.json` and
unsupported statuses in `cross_sections.csv` are part of the deliverable.
Widths have p05/median/p95 of 9.21/9.84/14.81 m and range 9.10–14.90 m.
These widths describe the measured sections only. Wider grid-straight
sections account for the upper tail.

The median absolute adjustment to the brightest neutral pixel in a
±0.75 m search band was 0.25 m. Five of 206 peaks landed on the search
boundary. Adjacent kerbs and other paint can dominate this metric, so
the manual interpretation supplies the delivered geometry. The working
allowance is ±0.6 m per edge, or up to 1.2 m on a width under opposed
endpoint perturbations. Registration, survey and date uncertainties are
additional. PICC has a `VOB` edge within 1 m of 169/206 anchors,
with median distance 0.321 m and a long tail. Only 5/206 anchors
have an `MLC` feature within 1 m. Nearest distance alone can pair an
unrelated feature. The PICC road edge corroborates many visual locations.
Regulatory interpretation relies on the visible paint.

Around 4,970–5,018 m the rigid reference crosses the left September mark.
Outside clearance peaks at approximately 1.83 m, and about 42 sampled
metres exceed the 0.6 m picking allowance. The April 2022 asphalt edge
and the nearby PICC `VOB` geometry are also inward of the September
left marking, with signed median offsets of −0.70 m and −0.66 m at
seven disputed anchors. Their differing definitions, resolution and
dates leave a shift of that magnitude unresolved. The local RGB peak
varies by at most 0.25 m from the visual picks. The July OSM snapshot
changes the rigid solution by at most 0.012 m here, and current
leave-block-out fits shift it by at most 0.375 m. The similarity fit
changes it by up to 1.34 m and brings all 46 tested stations within the
0.6 m allowance. An approximately 0.88 m max-component translation can
also satisfy the fixed-normal corridor inequalities within that allowance.
Both tests leave a physical correction undetermined. FIA documents white-line
changes in the broader T14–T15 area. The qualifying-day position remains
unresolved between the imagery dates. A different racing line,
systematic registration error and configuration differences remain
plausible. The corridor result provides no finding of an actual
track-limits breach.

## Historical surface feasibility

Twenty-four small, explicit interior patches were selected using the
April pavement imagery and sampled with actual 0.5 m raster pixel
centres. A plane uses 1 m cell medians with independent along-track grade
and left-positive crossfall coefficients. Files include the plane
residual, source point and cell counts, and raster-derived normal. For
forward F and left L in the horizontal frame, the unnormalised normal
is up − grade × F − crossfall × L. Banking about the pitched tangent
is `atan2(crossfall, sqrt(1 + grade²))`. The output is a collection
of isolated historical raster patches and contains no interpolation
across gaps.

There are 23 usable plane fits, with median residual 0.011 m,
historical crossfall from −5.15% to +5.02% and corresponding banking
from −2.94° to +2.87°. Station 1,005 m fails the minimum local support
requirement. Changing the along-track window from ±5 m to ±3.5 and ±7.5 m,
shifting the window ±0.75 m laterally, and testing opposed 0.12 m
endpoint perturbations leaves one crossfall sign stable, at 3,815 m.
The endpoint scenario alters slope by 4.0–5.33 percentage points on these
baselines. The DTM's surface smoothing and spatial correlation mean a
small plane residual characterizes fit to that raster. Local cross-track
accuracy requires stronger independent measurements.
Aircraft flight and imagery dates, bridge or ground classification,
works, kerbs, and differential errors preclude using these values as a
validated July 2024 surface. The simulation-valid mask is false for
every patch and zero metres of the lap are approved for that purpose.

## Local results

| Artifact under `outputs/independent/spa/` | Contents |
| --- | --- |
| `registration/`, `registration_osm_2024/` | Transform, aligned reference, georeferenced OSM overlays, residuals and length comparisons |
| `coverage.png`, `orthophoto_sections/`, `orthophoto_2022/` | Source footprints, registered map overlay and selected imagery evidence |
| `length_audit.json` | Continuous and sampled lengths and frozen checksums |
| `boundaries/`, `boundary_conflict/` | Partial OGC:CRS84 GeoJSON, metric station CSV, source and hypothesis comparisons, timing-line audit |
| `elevation/`, `relief_points/` | Dense DTM profile and sparse independent service pairs, masks, residuals and multi-scale grade checks |
| `historical_surface/` | Historical patch parameters, sensitivity and validity with source hashes |

The anomaly scripts write under `outputs/reconstruction/acceleration_anomaly/`.
The acquisition and replay commands are in the [source instructions](spa_independent_track_data.md).

## Verification and staging

The final suite passed 54 pytest tests. Ruff lint and formatting passed
for 60 Python files, and Git's whitespace check passed. The added coverage
checks signed surface gradients, native raster interpolation across a tile
seam, and periodic grade windows with missing support. All 28 recorded
input files matched their checksums. The four newly acquired DTM clips
matched the earlier files byte for byte. The offline replay reproduced
both registration runs and the boundary, relief, historical surface,
length and coverage products, 30 byte-identical files in total. The
original frozen manifest and the 13 frozen or held-out files named by
the original manifests still match the recorded checksums.

Suggested commits are acquisition and manifests tooling with optional
dependencies, registration and boundary infrastructure with numerical
tests, applied Spa paint/elevation/length experiments and configurations,
and the standalone acceleration diagnostic. The source guide and progress
checkpoint can accompany the applied results. Keep raw and derived
artifacts in the ignored local cache and output directories. No commits
or pushes were made.
