# FormulaRL | Spa viewer | Milestone 12E–H

**Approved 18 December 2026.** User explicitly authorized complete 12E–H implementation and will personally handle restarts.

## Live handoff

- [x] Inspect current work, launch Vite, verify hardware Brave, capture initial reference set.
- [x] Approval recorded. User owns restarts.
- [x] Freeze working state, protected file hashes and expanded baseline.
- [x] 12E Architecture and reversible inspection
- [x] 12F Landscape
- [x] 12G Rendering
- [x] 12H Cameras and presentation
- [x] Final regression, asset and Git audit, handoff and stop retries.

**Complete on 19 December 2026.** No retries needed. Leave 13A for a separate interview. Typecheck, production build, preview, GPU Brave checks, Git audit and all 6,509 protected file hashes passed. No commits or pushes. Viewer changes were inseparable from pre-existing modified and untracked work. Preserve the working tree and ignored outputs/spa_viewer/m12 snapshots (original, 12e/source through 12h/source). The ignored local harness check.cjs runs the shared suite. run.cjs adds settings, angles, cuts, direct, capture and full checks. Use fresh labels, dev 5187 and preview 4187, existing portable Node and installed Brave only.

## Operating agreement

Deliver maximum achievable realism for a hybrid simulator and engineering viewer. Preserve FormulaRL graphite, carbon and electric lime with original liveries, sponsors and signage. Study real Spa photos, onboard views, maps and open datasets. Match recognizable landmarks closely, label approximations and keep evidence authoritative. Work depth first in order. Complete, inspect, correct and retest each milestone before advancing. Defer expensive optional experiments with reasons. Defer 13A, dashboard redesign, replay management and lap analysis to a separate interview.

- Work only on presentation and isolated visual asset preparation. Keep Python simulation, export science, training, models, physical vehicle, plans, checkpoints, data, original DTM, orthophotos, banking, geometry and replay clocks intact. No training, regenerated scientific outputs or invented telemetry. Preserve CSV gaps, missing projection behavior, minima labels, overlay controls, trajectory independence, attribution and default restoration.
- Start from the working tree, including 12E already under way. Preserve modified viewer README, main.ts, scene.ts, scenery.ts and untracked fixtures.ts, pit.ts, spa.ts, vehicle.ts. Leave existing imitation, demonstration, training, test, config and scientific documentation edits alone. Inspect fresh status including untracked files. Use command-local Git safe.directory if needed. Save pre-edit viewer copies and protected SHA-256 inventory under ignored outputs/spa_viewer. Check hashes and diffs after each milestone. No resets, cleanup of user files, blanket staging or pushes. Make local commits after validated milestones only, isolate prior edits and inspect staged diff. If inseparable or blocked, preserve work uncommitted and record why.
- Prefer Three.js, WebGL 2, TypeScript, Vite and existing controls. Share materials, geometry, camera controllers and tests. Refactor visual modules when justified. Avoid duplicate renderers, speculative frameworks, WebGPU migration and unnecessary files. Blender is optional offline tooling only. Prefer existing tools and scripted asset preparation.
- Check free space and caches first. Up to 15 GB additional downloads total as needed. Free, reusable assets only, prefer CC0/public domain, allow simple attribution such as existing Walloon data. No purchases, trials, paid APIs, account setup, negotiated permissions or restricted map extraction. Verify redistribution rights, record source, license, attribution and reproduction steps in viewer README. Keep screenshots, videos, source assets, datasets and caches ignored. Aim below 100 MB new committed assets. Preserve offline operation and useful fallbacks.
- Work independently until complete or genuinely blocked. Choose reversible defaults, profile, repair and retry. Avoid interactive installs and permissions where existing resources suffice. Respect enforced approvals. On denial use a permitted fallback, document missing capability and finish independent work in the milestone. Ask only if remaining required work truly cannot proceed. Never weaken protections or silently pass a failed gate.

## Preflight and repeatable validation

1. Use nested FormulaRL checkout. Verify viewer/public/data/manifest.json has 4,782 road rows and hash `10f78e990aa75228e463247f1d725f0ed3f9d4a8847b06a45c13a8fedd31ac16`. Confirm road binaries, original terrain, replay CSVs, racing plans and checkpoints against inventory. Reuse exports. Verify any existing server belongs to this tree or run `.\scripts\launch_spa_viewer.cmd --port 5187 --strictPort` on loopback. Portable Node is under outputs/spa_viewer/tools/node-v22.16.0-win-x64. Use its npm.cmd with `--prefix viewer run typecheck` and `--prefix viewer run build` at each gate. Smoke-test production preview too.
2. All browser inspection, reference browsing, screenshots, runtime and performance tests use existing outputs/spa_viewer/tools/node_modules/playwright-core with installed Brave at `C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe`. No Chrome DevTools MCP or other browser. Follow phase2-browser-check.mjs as a reference, avoid overwriting historic outputs. Use headless Brave, --enable-gpu, DPR 1. Check actual scene WebGL debug renderer for ANGLE NVIDIA RTX 3050 Ti Laptop D3D11 before accepting results. Reject software rendering. Capture errors, context loss and shader diagnostics. Use Playwright response instrumentation for renderer statistics only, no production debug hooks.
3. Initial evidence in `outputs/spa_viewer/overnight-before-1797624228155/` includes results.json and seven JPEGs. Use `outputs/training/milestone11b/ppo-plan-low-lr-20m/evaluation-final/seed_2103.csv` (132.43 s), not another seed match. At 1440×900, visible HUD, 1×, Chase 11 m, Medium pit 11.6 s and climb 34 s averaged 143.1 FPS, Cockpit 125.5 s averaged 143.0, High pit 143.6. Each p95 was 7.1 ms. Single eight-second samples after 0.9 s playback warm-up, one >33 ms Medium pit frame. Last window extends beyond replay end. Treat as refresh-limited references only.
4. Before edits capture matched PNGs and repeated runs at 1440×900 and 1920×1080 with current presets. Freeze camera transforms, time, banking, settings and seed in ignored test evidence. Load via #replay-file, seek via #seek input, select camera, wait for assets and settling. Include grid Cockpit 12.15 s, Chase 4.5, 11.6, 18.8, 34, 65.7, 81.1, 102.2 s, Cockpit 50, 94.2, 125.5 s and overview. Also freeze 12E free-flight views below. Verify locations visually. Capture outside timing windows.
5. On each milestone compare the same views and inspect actual screenshots. Measure three warmed 8 s runs per stress scene, starting playback early enough to measure from chosen time, use 120 s for moving forest window. Include pit, climb, forest and overview, HUD on/off, both resolutions, all available presets. Record each run and median FPS, p95/p99 animation frame intervals, frames over 33.3 ms, draw calls, triangles, JS heap and renderer resource counts. Check sustained High full lap and repeated laps, seek, pause, step, switch cameras, change weather/population and restore defaults. Require stable memory after warm-up, no persistent stutter, resource accumulation, visual corruption or console errors. Track GPU metrics when available. Verify both CSV families, banking modes, missing data and scientific controls.

| 1080p target | Mean FPS at least | p95 at most | Starting render scale |
|---|---:|---:|---:|
| Low | 120 | 10 ms | 75–85% |
| Medium | 90 | 13.9 ms | 100% |
| High, default | 60 | 20 ms | 100% |
| Ultra | 40 | 30 ms | 100–150% |

Use 1440×900 for regression comparison. Introduce Ultra by the 12F gate so all four can be validated there. Profile misses before reducing detail. No silent adaptive quality changes. Report failures and retest before passing.

## 12E | Architecture

- [x] Restore original displayed terrain in scientific mode, including reversing gradeApron. Toggle repeatedly with both banking modes and compare original vertex values and overlay alignment. No visual terrain adjustment reaches source data.
- [x] Rebuild pit entry through exit, fast and working lanes, boxes, pit wall and stations, booms, speed signs, signals, drainage, concrete seams and wear. Refine apron transitions, grid numbers, finish, gantry and lamps. No pit navigation, collisions or race logic.
- [x] Match rooflines, structure, glazing, terraces, stairs, services, railings and weathering. Furnish selected modular open garages with lighting, tools, monitors, tyres and equipment. Explore full interiors only if proportionate. Reconstruct visible buildings through distant settlements with decreasing detail.
- [x] Detail stands, aisles, seats, trusses, tunnels and fencing. Provide Empty, Testing and Race Weekend states with varied efficient crowds, flags, equipment and restrained animation. Keep signals illustrative. Defer extensive activity.
- [x] Cover appropriate barriers, catch fences, tyre walls, boards, marshal posts, signals, advertising and pedestrian bridges, race control, timing towers, cameras, service roads and gates, paddock, transporters, recovery vehicles, ambulances, parking, spectator facilities, campsites and utilities where justified. Coordinate distant coverage with 12F.
- [x] Inspect matched Chase, Cockpit and pedestrian views of garages, pit wall, entry/exit, both sides of main stand, elevated straight, rear paddock, La Source both directions, Eau Rouge, Raidillon and secondary buildings. Fix clipping, floating geometry, seams, obvious repetition and incorrect scale. Pass shared checks.

12E evidence under m12/{before,12e,final-e,stairs}. All 144 before and 144 after samples at both sizes passed. Worst 1080p median 141.26 FPS and p95 7.1 ms. Three 1080p High Race Weekend laps 143.0/142.8/134.8 FPS with p95 7.1/7.1/13.8 ms. Resources stable after warm-up. Typecheck, build, preview, gap, six reversible cycles, seek and visual comparison passed. Stairs refined after matrix and retested at 143.9 FPS High. Garages furnished selectively, static distant features approximate. See 12e/pairs.png, course.png, extras.png and stairs/rear.png.

## 12F | Landscape

- [x] Expand beyond existing 2,040 trees and 50 m evidence corridor using open terrain and canopy data. Preserve surveyed evidence separately. Target individual detail within 50 m, dense 3D woods to 250 m, clusters to 1 km, simplified Ardennes hills and silhouettes to roughly 5 km, then haze. Tune by preset.
- [x] Rebuild deterministic instanced late-summer forest with regional spruce, beech, oak, birch and varied ages, trunks, leaf transmission, undergrowth, saplings, ferns, moss, flowers, deadwood and litter. Use smooth detail transitions, impostors, exclusions, camera-relative grass, coordinated wind and subtle gusts.
- [x] Replace close photographic smears with layered grass, earth, stone, gravel, forest floor and pavement. Keep distant imagery and raw inspection. Improve reversible embankments, cuttings, drainage, retaining walls, rocks and transitions. Add asphalt repair, wear, cosmetic rubber, dirt and kerb detail without implying measured grip.
- [x] Complete fields, clearings, villages, roads, water where supported, utilities and event surroundings. Defer traffic, explorable villages and seasons. Validate dense natural boundaries, no obvious popping, vegetation intersections, terrain edges or low-poly foregrounds through a full lap and aerial views. Pass all four presets.

12F passed 192 samples. Worst 1080p median 143.25 FPS, highest median p95 7.3 ms. High laps 143.0/143.2/143.6 FPS, stable 122 geometries, 23 textures and 28 programs after warmup. Build, preview, inspection, seek, hashes passed. See m12/12f/course.png and medians.json. Foliage varieties, understory, weathering and northwest roofs are stylized. Some low angles retain blurred imagery. Far relief clamps outside survey coverage. No new mapped water or additional civil structures without sufficient evidence.

## 12G | Rendering

- [x] Cinematic natural daylight, restrained filmic grading, HDR skies and reflections first. Explore procedural atmosphere only if inexpensive. Independent Ardennes Daylight, Partly Cloudy (default), Overcast and Golden Hour. No dynamic weather or wet physics.
- [x] Benchmark local dynamic and distant approximate shadows, cascades on higher presets, stable filtering, contact shading and High/Ultra SSAO or GTAO. Share PBR asphalt, concrete, paint, metal, glass, carbon, rubber, foliage, gravel, grass and plastic. Use cached probes where useful. Test costlier reflections only on Ultra.
- [x] Add aerial perspective, height haze, suitable valley mist and soft distance contrast. Trial light shafts and cloud shadows within budget. Subtle bloom, adjustable sharpening, experimental AA comparisons including high-speed fences and cuts. Reject ghosting, halos and unstable shadows. Cinematic-only optional vignette, blur, focus and flare. Grain off, exclude chromatic aberration and lens dirt.
- [x] Persist collapsed controls for sun direction/elevation, clouds, haze, exposure, shadows, vegetation, distance, wind and scale with reset. Add deterministic benchmark reporting FPS, percentiles, stutter and demanding sections. Recommend a preset and require explicit application. Validate every weather and quality choice, overlay clarity and shared budgets.

12G passed all 192 samples. Worst 1080p median 127.25 FPS Ultra, p95 13.9 ms. High 143.5/139.8/141.8 FPS full laps, p95 7.1 ms, settled 133 geometries 28 textures 41 programs. GPU Brave settings persistence, reset, benchmark, smoke, repeated seek, inspection, build and hashes passed. Evidence in m12/12g and light3. Local procedural HDR probe, two shadow cascades, depth contact shading and spatial MSAA. Deferred extra reflection passes, temporal AA and lens effects to avoid latency, history trails and visual clutter.

## 12H | Cameras and presentation

- [x] Shared Orbit, Free Flight, Chase close/normal/far, Cockpit, T-Cam, Nose, Front Wing, Rear Wing, Wheel, Helmet, Trackside, Broadcast, Helicopter, Drone, predefined Rail, Top-down and Overview. Keyboard and mouse only. No user-saved cameras, keyframe editor, custom paths or gamepad.
- [x] Refine original open-wheel body, aero, suspension, brakes, tyres, halo, cockpit, reflections and steering without changing recorded pose or scientific dimensions. Adjustable eye, FOV, halo, padding, wheel and recorded dashboard channels only. Trial mirrors and animated gloves/arms. Signature, Arctic, Stealth, Velocity and Heritage liveries with editable primary, secondary, accent and racing number.
- [x] Aim for 25–40 surveyed-by-inspection camera positions covering the lap. Track, pan, zoom, lead and cut around occlusion. Prioritize Broadcast and Cinematic, then Onboard, Technical and Showcase. Configurable damping, horizon, look-ahead, pitch, acceleration, cornering, speed FOV and subtle vibration. Disable effects for technical viewing. Repeated seeks must reproduce shots.
- [x] Clean fullscreen shortcut, hide controls/cursor, optional concise broadcast overlays, immediate exit and optional skippable 15–30 s intro from hills through pits, car and Eau Rouge to replay. Preserve analytical startup.
- [x] PNG 1080p/1440p/4K, adjustable aspect, clean or overlay, restore state. Real-time 1080p/1440p recording and deterministic offline 30/60 FPS export of predefined sequences using free local tools. Verify output dimensions, duration, frame order, seek behavior and complete-lap coverage. Optional offline 4K. Defer editing and transparent export.
- [x] Validate every camera, cut, restart, pause, seek and rate, no major clipping or lost subjects. Pass shared checks. Only then consider optional procedural spatial engine, wind, tyre, ambience and Doppler audio with mute and explicit illustrative labeling.

12H passed 19 December. Evidence under outputs/spa_viewer/m12. See 12h/checks.log, medians.json, laps.json, course.png and pairs.png. All 192 samples passed. 1080p lowest scene median FPS and highest median p95 ms were Low 143.63/7.2, Medium 143.63/7.2, High 135.26/13.8 and Ultra 100.16/20.8. Three Race Weekend High laps averaged 132.7/142.5/141.9 FPS, p95 13.9/7.1/7.1 ms with 3/1/0 frames over 33.3 ms. Resources settled at 132 geometries, 26 textures and 41 programs. Measurements are browser frame intervals at viewport sizes, subject to refresh limits.

Camera evidence in car1, car4 and car5. 32 positions inspected. Bridge and start shots corrected. Repeated seeks, intro skip, fullscreen, tuning, liveries and controls exercised. video1 clips tested live 1080p/1440p (variable cadence), timed offline 30/60 FPS and PNG through 4K. full12h/full.webm was decoded in Brave at 1920 by 1080, 3973 frames over 132.433 s, with no observed timestamp reversals. See viewer/README.md. Visual estimates can show blurred imagery and transient occlusion. Glove geometry follows the wheel. Extra mirror views, articulated arms, 4K video and illustrative sound deferred to limit render cost, scope and invented cues.

## Recovery and completion

User manages restarts. Do not schedule, launch a second worker or change power settings.

On restart read this file, verify approval, worker ownership, working directory, status, inventory and last evidence. Preserve partial edits. Recheck the last interrupted test, continue the earliest unfinished box and update this plan. If evidence is missing, reproduce what is possible and identify missing originals. Never mark an unverified gate complete. End with measured results, remaining limitations, local commit IDs and evidence paths. Do not start 13A.
