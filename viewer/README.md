# FormulaRL Spa viewer

The viewer opens the provisional Spa simulation corridor and a recorded conventional lap. It reads exported geometry and trajectories in the browser. The simulation and model inference stay in Python.

## Install and launch

Use Node.js 22 (22.12 or later) or 24, npm, and a WebGL 2 browser. Run from the nested FormulaRL checkout, which contains `formularl`, `scripts`, and `outputs`. The existing Windows Python environment has NumPy, SciPy, and Rasterio. For a fresh environment, Python 3.11 or later and `python -m pip install -e ".[geo]"` install the Python export dependencies.

```powershell
& .\.venv\Scripts\python.exe -m scripts.export_spa_viewer
Set-Location viewer
npm.cmd ci --no-audit --no-fund
npm.cmd run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). npm needs registry access for the initial dependency install. The server and viewer use local dependencies and assets during normal use. To check and serve the production bundle, run `npm.cmd run build` and `npm.cmd run preview` from `viewer`, then open [http://127.0.0.1:4173](http://127.0.0.1:4173).

The exporter writes to the ignored `viewer/public/data` directory. Run it again after changing the default replay or geometry. `--no-terrain` exports the full road and replay without the raster dependency. `--dtm-dir` accepts a folder containing the existing `spw_dtm_*.tif` files.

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

## Load another replay

Click **Open replay CSV** and select a Spa validation trace such as `outputs/spa_simulation/validation/section-eau-rouge.csv`, or a Spa assessment trajectory named `seed_<seed>.csv`. The file is read locally. Match the banking toggle to the surface used by the episode. **Restore default** brings back the exported replay and its banking configuration.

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

The car is a stylized Formula vehicle. Terrain uses shaded elevation data. The available orthophotos cover separate local patches and are left out of the viewer, along with trackside models.
