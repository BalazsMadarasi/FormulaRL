# FormulaRL Spa viewer

The viewer opens the provisional Spa simulation corridor and a recorded conventional lap. It reads exported geometry and trajectories in the browser. The simulation and model inference stay in Python.

## Install and launch

Use Node.js 22 (22.12 or later) or 24, npm, and a WebGL 2 browser. Run from the nested FormulaRL checkout, which contains `formularl`, `scripts`, and `outputs`. The exporter uses NumPy, SciPy, Rasterio, Pillow, and Shapely from the existing Python environment. For a fresh environment, use Python 3.11 or later and install the project's geographic extras with `python -m pip install -e ".[geo]"`.

```powershell
& .\.venv\Scripts\python.exe -m scripts.export_spa_viewer
npm.cmd --prefix viewer ci --no-audit --no-fund
.\scripts\launch_spa_viewer.cmd
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The launcher uses the existing portable Node under `outputs/spa_viewer/tools/node-*-win-x64` when present and otherwise uses Node on PATH. It accepts Vite flags such as `--port 5174`. Other platforms can use `npm --prefix viewer run dev`. npm needs registry access for the initial dependency install. Normal operation uses local dependencies and assets. To check and serve the production bundle, run `npm.cmd --prefix viewer run build` and `npm.cmd --prefix viewer run preview`, then open [http://127.0.0.1:4173](http://127.0.0.1:4173).

The exporter writes road meshes, terrain, the selected replay, a mipmapped aerial atlas source, tree instances and a manifest to the ignored `viewer/public/data` directory. Run the same command after changing the default replay or updating the local source cache. The manifest lists available assets and their coverage. `--dtm-dir` and `--scenery-dir` select alternate local source folders. Use `--no-scenery` for the plain DTM, `--no-terrain` for just the road and replay, or `--output outputs/spa_viewer/export-check` for a separate export. The viewer can also read existing Phase 1 exports.

## Camera and playback controls

| Mode | Controls |
| --- | --- |
| **Orbit** · `1` | Drag to rotate. Right-drag to pan. Scroll to zoom toward the cursor. Double-click road or terrain to focus. |
| **Free flight** · `2` | Click the scene or **Capture mouse**. Use the mouse to look, WASD to move horizontally, Q to descend, E to climb, and Shift for 4× movement speed. Esc releases the pointer. Adjust speed with the flight slider while the pointer is free. |
| **Chase** · `3` | Follows the recorded vehicle pose. Use the follow distance slider to change the gap. |
| **Cockpit** · `4` | Follows the recorded forward and normal vectors from a generic driver viewpoint. |
| **Overview** · `R` | Restores the full-circuit orbit. |
| **HUD** · `H` | Toggles the telemetry panel and minimap. |

Use **Play** or Space, the timeline, and the 0.25×–4× rate menu. The circular arrow returns to the start, and `[` and `]` step by recorded sample. Pause to inspect any camera. The conventional replay uses the CSV sample clock, ending at 200.610 s. Its separate 200.601202 s result is the simulator's interpolated finish-line crossing from the validation summary.

The **Layers** menu controls terrain, road banking, boundary evidence, historic LiDAR support, recorded trajectory, and elevation coloring. Coral segments on the boundary layers flag the existing registration conflict. The historical support line marks stations where adjacent LiDAR fits exist, while **Historical bank sensitivity** switches the road mesh to the model's supported historical-informed crossfall and taper.

## Graphics

| Preset | Render scale | Tree detail by batch distance | Texture anisotropy cap | Default vehicle shadow |
| --- | ---: | --- | ---: | --- |
| Low | 80% | Simplified through 480 m | 2× | Off |
| Medium | 100% | Detailed within 150 m, simplified through 950 m | 4× | On |
| High | 150% | Detailed within 210 m, simplified through 1,500 m | 8× | On |

Use **Graphics** to switch imagery, vegetation, illustrative trackside scenery and vehicle shadows independently. Changing quality reapplies the preset's shadow default. Turning off the historical DTM also hides its imagery, trees and buildings. In **Layers**, **Scientific overlays** hides or restores the selected provenance and elevation layers together. The recorded trajectory has a separate toggle.

## Load another replay

Click **Open replay CSV** and select a Spa validation trace such as `outputs/spa_simulation/validation/section-eau-rouge.csv`, or a Spa PPO/SAC assessment trajectory such as `outputs/training/evaluation/spa-500k-best/seed_3101.csv` when it is available. The file is read locally. Match the banking toggle to the surface used by the episode. **Restore default** brings back the exported replay and its banking configuration.

Both CSV formats carry timestamps, XYZ, recorded orientation, and whatever telemetry the producer provides. For Spa policy evaluation, the viewer reconstructs the forward vector from the recorded XY heading and vertical component. The HUD labels per-control minimum axle loads when the episode exports minima. Blank fields display as a dash. If evaluation explicitly flags a missing projection, the car is hidden for that part of the trace and follow cameras hold the last valid pose. The outcome and endpoint marker show the recorded result. Uploaded CSVs lack a trusted geometry fingerprint, so use replays from the same geometry version and coordinate frame.

To export a future PPO or SAC replay, run the existing evaluator on a saved **Spa** checkpoint. From the nested checkout, replace the checkpoint path in the following command and then open `outputs/spa_viewer/policy-evaluation/seed_3101.csv` in the viewer.

```powershell
& .\.venv\Scripts\python.exe -m scripts.evaluate_agent --checkpoint outputs/training/YOUR_SPA_RUN/checkpoints/YOUR_CHECKPOINT --seeds 3101 --output-dir outputs/spa_viewer/policy-evaluation
```

To make a trajectory the bundled default, pass it to the exporter as `--replay path/to/trajectory.csv`. The default validation export also checks the sibling summary for a matching trajectory checksum, lap time and banking mode when available.

## Geometry and terrain

- The exporter loads `spa_v1.npz` through `SpaTrack.load`, which verifies its SHA-256 against the versioned manifest. It samples both road configurations at up to 1.5 m intervals, adds provenance transitions from the station table and evaluates asymmetric limits and analytic normals. The rendered seam repeats the first cross-section. Positions are rebased and mapped from simulation XYZ to Three.js `(X, Z, −Y)` in metres. [Simulation geometry and provenance](../docs/spa_simulation_report.md)
- Boundary colors indicate September 2024 paint re-intersections, interpolation, and nominal assumptions, including transitions. The separate historical support layer is derived from the available February–March 2022 LiDAR station fit table. [Historical LiDAR reconstruction](../docs/spa_lidar_reconstruction.md)
- The paint evidence comes from SPW orthophotography (CC BY 4.0), and the existing provisional registration used route geometry © OpenStreetMap contributors. [SPW orthophoto catalogue](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html) · [OpenStreetMap attribution and licence](https://www.openstreetmap.org/copyright)
- The terrain uses the four cached SPW 2021–2022 bare-earth DTM rasters in EPSG:3812, redistributed as COGs by Mapterhorn. The exporter applies the registration from the simulation manifest, checks that it reproduces the station table eastings and northings, averages the source heights on a 5 m grid, and builds indexed tiles. Triangles with missing raster samples are omitted. DNG heights are lowered by the documented +0.954 m DNG-minus-telemetry fit as a visual approximation. The exporter also lowers terrain locally around the road to keep the surface clear. These changes apply to the terrain mesh. Data © Service public de Wallonie, CC BY 4.0. [SPW source catalogue](https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html) · [Mapterhorn source recipe](https://github.com/mapterhorn/mapterhorn/tree/main/source-catalog/bewallonie) · [Registration and elevation comparison](../docs/spa_geospatial_reconstruction.md)

## Scenery and source attribution

| Feature | Evidence and visual processing |
| --- | --- |
| Aerial drape | Six 1 September 2024 RGB clips in Lambert 72 reproject to the north-up Lambert 2008 DTM grid. The 2,154 × 3,072 atlas is about 0.85 m/texel, covers the complete corridor and 73.1% of the atlas rectangle. Five 18 April 2022 clips are eligible to fill gaps and lie within September coverage in this export. The renderer mipmaps the atlas, feathers coverage edges over 30 m and shades uncovered terrain with a procedural palette. The aerial imagery supplies the visible footprint of verges, gravel and paved runoff. |
| Vegetation | Fifteen February–March 2022 corridor tiles, with source returns retained within 50 m of the registered circuit, are processed one at a time in 8 m cells. SPW class 4 vegetation returns 3.5–40 m above the contemporaneous DTM inform occupancy and an approximate upper canopy height. The export bin counts estimate canopy density and use a binned 85th percentile for height. Seeded placement and height variation yielded 2,040 trees on valid rendered terrain, with road clearance and buffered PICC paved polygons and building footprints excluded. Species, tree shapes and exact stem positions are illustrative. Outside the sampled corridor, distant canopy is visible in the aerial imagery. |
| Trackside | September roof imagery locates three approximate models for the main pit building, main-straight grandstand and Raidillon grandstand. Ground height follows the visual DTM. Heights, seats, roof segmentation and facades are illustrative. Short graphics-only kerbs reference visible red-and-yellow areas at La Source, Eau Rouge/Raidillon and Les Combes. The red and yellow bands, width and road-relative placement are illustrative. |
| Vehicle and lighting | A procedural asphalt microtexture and worn edge paint respond to sun and sky lighting. The generic Formula model adds wheel and wing detail, a visible cockpit halo and optional local shadows. Wheel steer follows recorded steering when available. Wheel rotation follows recorded pose-to-pose forward displacement, including when seeking. |

Orthophotos, classified LiDAR, DTM and PICC data © Service public de Wallonie under CC BY 4.0. The viewer reprojects, resamples, blends, shades and derives scenery from those inputs. The DTM clips came through the Mapterhorn redistribution. The provisional geographic fit uses © OpenStreetMap contributors under the ODbL. [September orthophotos](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html) · [April orthophotos](https://geoportail.wallonie.be/catalogue/65a07fc7-b1d8-4bb3-b5c6-d0019a782097.html) · [Classified LiDAR](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) · [PICC vectors](https://geoportail.wallonie.be/catalogue/b795de68-726c-4bdf-a62a-a42686aa5b6f.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Local source inventory](../docs/spa_independent_track_data.md) · [OpenStreetMap licence](https://www.openstreetmap.org/copyright)

The terrain uses an approximate vertical fit as described above. Photo edges, paint and adjacent pavement can visibly depart from the provisional road, particularly near the flagged registration conflict. The imagery and LiDAR represent different acquisition dates. Some low-angle views expose blurred aerial detail and the terrain rectangle's outer edge. The infrastructure pass omits most buildings, fences, detailed barriers, signage and event equipment. Scenery models are visual only and carry no collision geometry or race-day survey validation.

## Measured performance

The final eight-second conventional chase run used the **Medium** preset in Brave at a 1,440 × 900 viewport with the telemetry HUD visible. ANGLE reported the RTX 3050 Ti Laptop GPU. The run reached the browser's observed 144 FPS cadence, with 7.2 ms p95 frame time, about 77 draw calls and 288,000 submitted triangles per frame. The final PPO checkpoint had been written before this run. An earlier Phase 2 pass reached 144 FPS while the PPO run was still writing checkpoints, before the final tree and material refinements. These short runs cover the Eau Rouge/Raidillon approach and climb.

Chromium reported about 46 MiB of page JavaScript heap after the final check. The aerial atlas occupies about 34 MiB at RGBA8 with mipmaps, and the 2,040 exported instance records take about 48 KiB. Direct VRAM residency was unavailable. The exporter processes one LiDAR corridor tile at a time. The verification export took about 14 seconds and peaked at 441 MiB working set. Local screenshots and check results are under `outputs/spa_viewer/`.
