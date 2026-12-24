# FormulaRL Spa viewer

A browser film of one recorded lap of Spa-Francorchamps. It opens on the car, drives the lap and starts over. The simulation and model inference stay in Python.

## Install and launch

Use Node.js 22 (22.12 or later) or 24, npm, and a WebGL 2 browser. Run from the FormulaRL checkout, which contains `formularl`, `scripts`, and `outputs`. The exporter uses NumPy, SciPy, Rasterio, Pillow, and Shapely from the existing Python environment. For a fresh environment, use Python 3.11 or later and install the project's geographic extras with `python -m pip install -e ".[geo]"`.

```powershell
& .\.venv\Scripts\python.exe -m scripts.export_spa_viewer
npm.cmd --prefix viewer ci --no-audit --no-fund
.\scripts\launch_spa_viewer.cmd
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The launcher uses the existing portable Node under `outputs/spa_viewer/tools/node-*-win-x64` when present and otherwise uses Node on PATH. It accepts Vite flags such as `--port 5174`. Other platforms can use `npm --prefix viewer run dev`. npm needs registry access for the initial dependency install. Normal operation uses local dependencies and assets. To check and serve the production bundle, run `npm.cmd --prefix viewer run build` and `npm.cmd --prefix viewer run preview`, then open [http://127.0.0.1:4173](http://127.0.0.1:4173).

The exporter writes road meshes, terrain, the selected replay, a mipmapped aerial atlas source, tree instances and a manifest to the ignored `viewer/public/data` directory. Run the same command after changing the default replay or updating the local source cache. The manifest lists available assets and their coverage. `--dtm-dir` and `--scenery-dir` select alternate local source folders. Use `--no-scenery` for the plain DTM, `--no-terrain` for just the road and replay, or `--output outputs/spa_viewer/export-check` for a separate export.

The page shows a flying lap between two crossings of the finish line. The exporter rejects a Spa lap that starts elsewhere. The first command records the default lap with the learned policy for the car with DRS on `spa_v4.npz`. The second drives the numerical controller on a faster plan, which the export shows as a translucent ghost car. Leave out `--ghost` to show one car. Pass another trajectory with `--replay`, add `--geometry` with the earlier track file if it was driven on one, and reload the page.

```powershell
& .\.venv\Scripts\python.exe -m scripts.evaluate_agent --checkpoint outputs/limit/banked/multi-95-mirror/checkpoints/distilled --scenarios configs/training/spa_flying_lap.toml --output-dir outputs/limit/banked/policy-multi/flying-lap
& .\.venv\Scripts\python.exe -m scripts.limit_driver evaluate --drs --vehicle-profile banked --geometry outputs/spa_simulation/spa_v4.npz --config configs/training/spa_cornering.toml --spa-plan outputs/limit/banked/plan-kerb60-97/tyre-97/plan.npz --scenarios configs/training/spa_flying_lap.toml --output-dir outputs/limit/banked/ctl-97-flying
& .\.venv\Scripts\python.exe -m scripts.export_spa_viewer --ghost outputs/limit/banked/ctl-97-flying/seed_1.csv
```

## Controls

The corner readout shows the recorded throttle and brake inputs in percent, whether DRS is open, the speed and the lap time. The rear wing flap opens with it.

If the calibration laps are present, the readout also shows the median speed of twelve 2025 qualifying laps at the same place and the time lost to them since the start line. Only their reported speeds are used. `--measured-laps` selects another folder.

With a ghost car, the readout adds the time lost to it at the same point of the lap. The Ghost button or the G key hides it. Both laps run on one clock from the start line.

Pick a camera at the bottom of the screen: Chase, Onboard, Trackside or Helicopter. Keys `1` to `4` do the same, `C` steps through them and Space pauses. Drag the slider to move through the lap, or use the arrow keys while it has focus. The slider and camera buttons fade when the pointer rests. There are no graphics settings: the viewer lowers its resolution by itself when frames take longer than 21 ms.

## Rendering

- One sky photograph supplies the background, the ambient light and the reflections. The sun light is placed where the photograph shows the sun, with two nested shadow maps around the car.
- Asphalt, turf, gravel and forest floor use photographed surfaces with relief. The aerial photograph decides where each appears. Rubber darkens the line that the replayed car drives.
- Trees are scanned models baked into images from eight sides and two elevations, with normals so that they react to the sun. They cast and receive shadows.
- The image passes add contact shading, camera and vehicle motion blur, light bloom and an AgX film curve.

The car has the wheelbase, width and tyre sizes of a 2025 Formula 1 car, but its bodywork is a generic design. Colours, car livery, weather, crowd, buildings and tree species are illustrative. None of it reaches the simulation.

## Geometry and terrain

- The exporter loads `spa_v4.npz` through `SpaTrack.load`, which verifies its SHA-256 against the versioned manifest. It samples both road configurations at up to 1.5 m intervals, adds provenance transitions from the station table and evaluates asymmetric limits and analytic normals. The rendered seam repeats the first cross-section. Positions are rebased and mapped from simulation XYZ to Three.js `(X, Z, −Y)` in metres. [Simulation geometry and provenance](../docs/track_reconstruction.md)
- The export also stores which boundary samples come from September 2024 paint, interpolation or nominal assumptions. The viewer does not draw them. The historical support flags are derived from the available February–March 2022 LiDAR station fit table. [Historical LiDAR reconstruction](../docs/track_reconstruction.md)
- The paint evidence comes from SPW orthophotography (CC BY 4.0), and the existing provisional registration used route geometry © OpenStreetMap contributors. [SPW orthophoto catalogue](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html) · [OpenStreetMap attribution and licence](https://www.openstreetmap.org/copyright)
- The terrain uses the four cached SPW 2021–2022 bare-earth DTM rasters in EPSG:3812, redistributed as COGs by Mapterhorn. The exporter applies the registration from the simulation manifest, checks that it reproduces the station table eastings and northings, averages the source heights on a 5 m grid, and builds indexed tiles. Triangles with missing raster samples are omitted. DNG heights are lowered by the documented +0.954 m DNG-minus-telemetry fit as a visual approximation. The exporter also lowers terrain locally around the road to keep the surface clear. These changes apply to the terrain mesh. Data © Service public de Wallonie, CC BY 4.0. [SPW source catalogue](https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html) · [Mapterhorn source recipe](https://github.com/mapterhorn/mapterhorn/tree/main/source-catalog/bewallonie) · [Registration and elevation comparison](../docs/track_reconstruction.md)

## Scenery and source attribution

Six 1 September 2024 RGB clips in Lambert 72 reproject to the north-up Lambert 2008 DTM grid. The 2,154 × 3,072 atlas is about 0.85 m/texel, covers the complete corridor and 73.1% of the atlas rectangle. Five 18 April 2022 clips are eligible to fill gaps and lie within September coverage in this export. It sets the broad ground cover and never appears directly.

Fifteen February–March 2022 corridor tiles, with source returns retained within 50 m of the registered circuit, are processed one at a time in 8 m cells. SPW class 4 vegetation returns 3.5–40 m above the contemporaneous DTM inform occupancy and an approximate upper canopy height. The export bin counts estimate canopy density and use a binned 85th percentile for height. Seeded placement and height variation yielded 2,040 trees on valid rendered terrain, with road clearance and buffered PICC paved polygons and building footprints excluded. Species, tree shapes and exact stem positions are illustrative. Woods and fields beyond the survey are procedural.

September roof imagery locates approximate models of the pit building, the main-straight grandstand and the Raidillon grandstand. Kerb positions and widths on `spa_v3.npz` and `spa_v4.npz` are measured. `spa_v4.npz` also has measured heights, drawn at true scale except that a kerb below the road plane is shown flush. Barriers, bridges, marshal posts, paddock buildings, pit-lane markings and signals are illustrative props with no effect on the simulation.

Orthophotos, classified LiDAR, DTM and PICC data © Service public de Wallonie under CC BY 4.0. The viewer reprojects, resamples, blends, shades and derives scenery from those inputs. The DTM clips came through the Mapterhorn redistribution. The provisional geographic fit uses © OpenStreetMap contributors under the ODbL. [September orthophotos](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html) · [April orthophotos](https://geoportail.wallonie.be/catalogue/65a07fc7-b1d8-4bb3-b5c6-d0019a782097.html) · [Classified LiDAR](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) · [PICC vectors](https://geoportail.wallonie.be/catalogue/b795de68-726c-4bdf-a62a-a42686aa5b6f.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Local source inventory](../docs/track_reconstruction.md) · [OpenStreetMap licence](https://www.openstreetmap.org/copyright)

Run `python -m viewer.relief` from the repository root to reproduce `viewer/spa-relief.bin` from the four pinned [Mapterhorn Wallonia](https://github.com/mapterhorn/mapterhorn/tree/main/source-catalog/bewallonie) COGs. The 16 m overview is adapted from [2021–22 DTM data](https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html) © Service public de Wallonie, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The files in `viewer/assets` derive from [Poly Haven](https://polyhaven.com/) scans, released under [CC0](https://polyhaven.com/license): the sky Kloofendal 48d Partly Cloudy (Pure Sky), the surfaces Asphalt Track, Grass Ground, Gravel Floor 02 and Forrest Ground 01, and the plants Fir Tree 01, Fir Sapling Medium, Island Tree 01, Tree Small 02 and Jacaranda Tree. Surfaces were evened out and recoloured.
