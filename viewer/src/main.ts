import { NeutralToneMapping, PCFShadowMap, Vector3, WebGLRenderer } from 'three';
import { ViewerCameras, type CameraMode } from './cameras';
import { lowerSample, makeFrame, readReplay, sampleReplay, type Replay } from './replay';
import { loadScene } from './scene';
import { graphicsPresets, type GraphicsPreset } from './scenery';
import './style.css';

function get<T extends HTMLElement = HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing interface element #${id}.`);
  return element as T;
}

function timecode(seconds: number): string {
  const milliseconds = Math.max(0, Math.round(seconds * 1000));
  const minutes = Math.floor(milliseconds / 60000);
  const remainder = ((milliseconds % 60000) / 1000).toFixed(3).padStart(6, '0');
  return `${minutes}:${remainder}`;
}

function fixed(value: number | null, scale: number, precision: number, unit: string): string {
  return value == null ? '—' : `${(value * scale).toFixed(precision)}${unit}`;
}

const canvas = get<HTMLCanvasElement>('scene');
const sceneStatus = get('scene-status');
const replayError = get('replay-error');

function reportReplayError(message: string) {
  replayError.textContent = message;
  replayError.hidden = !message;
}

function makeMinimap(points: Vector3[]) {
  const map = get<HTMLCanvasElement>('minimap');
  const backdrop = document.createElement('canvas');
  backdrop.width = map.width * 2;
  backdrop.height = map.height * 2;
  map.width = backdrop.width;
  map.height = backdrop.height;
  const base = backdrop.getContext('2d')!;
  const output = map.getContext('2d')!;
  const x = points.map((point) => point.x);
  const z = points.map((point) => point.z);
  const xMid = (Math.min(...x) + Math.max(...x)) / 2;
  const zMid = (Math.min(...z) + Math.max(...z)) / 2;
  const scale = Math.min((map.width - 45) / (Math.max(...x) - Math.min(...x)),
    (map.height - 27) / (Math.max(...z) - Math.min(...z)));
  const mapX = (value: number) => map.width / 2 + (value - xMid) * scale;
  const mapY = (value: number) => map.height / 2 + (value - zMid) * scale;
  base.beginPath();
  for (const [index, point] of points.entries()) {
    if (index === 0) base.moveTo(mapX(point.x), mapY(point.z));
    else base.lineTo(mapX(point.x), mapY(point.z));
  }
  base.closePath();
  base.strokeStyle = '#718274';
  base.lineWidth = 5;
  base.lineJoin = 'round';
  base.stroke();
  base.fillStyle = '#f2f7ec';
  base.fillRect(mapX(points[0].x) - 4, mapY(points[0].z) - 4, 8, 8);
  return (position?: Vector3) => {
    output.clearRect(0, 0, map.width, map.height);
    output.drawImage(backdrop, 0, 0);
    if (!position) return;
    output.beginPath();
    output.arc(mapX(position.x), mapY(position.z), 7, 0, 2 * Math.PI);
    output.fillStyle = '#d3ef69';
    output.strokeStyle = '#182013';
    output.lineWidth = 3;
    output.fill();
    output.stroke();
  };
}

async function main() {
  let renderer: WebGLRenderer;
  try {
    renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  } catch {
    throw new Error('WebGL 2 is unavailable. Enable graphics acceleration in Brave and restart the browser.');
  }
  renderer.toneMapping = NeutralToneMapping;
  renderer.shadowMap.type = PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const world = await loadScene();
  const { manifest } = world;
  const play = get<HTMLButtonElement>('play');
  const seek = get<HTMLInputElement>('seek');
  const rate = get<HTMLSelectElement>('rate');
  const replayFile = get<HTMLInputElement>('replay-file');
  const restore = get<HTMLButtonElement>('restore-replay');
  const terrain = get<HTMLInputElement>('terrain');
  const banking = get<HTMLInputElement>('banked');
  const trajectory = get<HTMLInputElement>('trajectory');
  const provenance = get<HTMLInputElement>('provenance');
  const preset = get<HTMLSelectElement>('quality');
  const imagery = get<HTMLInputElement>('imagery');
  const vegetation = get<HTMLInputElement>('vegetation');
  const trackside = get<HTMLInputElement>('trackside');
  const shadows = get<HTMLInputElement>('shadows');
  const layerOptions = Object.fromEntries(
    ['paint', 'interpolated', 'nominal', 'history', 'elevation'].map((key) => [key, get<HTMLInputElement>(key)]),
  );
  const cameraButtons = [...document.querySelectorAll<HTMLButtonElement>('[data-camera]')];
  const hud = get('hud');
  const minimap = makeMinimap(world.centers);
  const frame = makeFrame();
  let replay: Replay | null = null;
  let fallback: Replay | null = null;
  let playing = false;
  let time = 0;
  let dirty = true;
  let loadId = 0;
  let quality: GraphicsPreset = 'medium';

  const cameras = new ViewerCameras(canvas, world.bounds, () => {
    const surface = world.roads[Number(banking.checked)].surface;
    return terrain.checked ? [surface, ...world.hills.children] : [surface];
  }, () => {
    get('flight-control').hidden = cameras.mode !== 'flight' || cameras.locked;
    get('locked-hint').hidden = !cameras.locked;
  }, (message) => reportReplayError(`Could not capture the mouse. ${message}`));

  function setCamera(mode: CameraMode) {
    if (!replay && (mode === 'chase' || mode === 'cockpit')) return;
    cameras.setMode(mode);
    updateCameraUI();
  }

  function updateCameraUI() {
    for (const button of cameraButtons) {
      button.setAttribute('aria-pressed', String(button.dataset.camera === cameras.mode));
      button.disabled = !replay && ['chase', 'cockpit'].includes(button.dataset.camera ?? '');
    }
    get('flight-control').hidden = cameras.mode !== 'flight' || cameras.locked;
    get('chase-control').hidden = cameras.mode !== 'chase';
    dirty = true;
  }

  function updateLayers() {
    world.hills.visible = terrain.checked;
    world.terrainLayer.setImagery(imagery.checked);
    world.canopy.group.visible = terrain.checked && vegetation.checked;
    world.trackside.visible = terrain.checked && trackside.checked;
    world.contactShadow.visible = shadows.checked;
    renderer.shadowMap.enabled = shadows.checked;
    renderer.shadowMap.needsUpdate = shadows.checked;
    for (const [index, road] of world.roads.entries()) {
      road.group.visible = index === Number(banking.checked);
      road.surface.material = provenance.checked && layerOptions.elevation.checked ? road.height : road.asphalt;
      if (road.kerbs) road.kerbs.visible = trackside.checked;
      for (const [key, layer] of road.layers.entries()) layer.visible = provenance.checked && layerOptions[key].checked;
    }
    world.trajectory.visible = trajectory.checked;
    get('elevation-key').hidden = !provenance.checked || !layerOptions.elevation.checked;
    for (const [key, option] of Object.entries(layerOptions)) {
      option.disabled = !provenance.checked || (key === 'history' && !manifest.historicalEvidence);
    }
    dirty = true;
  }

  function applyQuality() {
    quality = preset.value as GraphicsPreset;
    const settings = graphicsPresets[quality];
    renderer.setPixelRatio(settings.pixelRatio);
    const anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), settings.anisotropy);
    for (const texture of [world.photo, world.asphaltMap]) {
      if (!texture) continue;
      texture.anisotropy = anisotropy;
      texture.needsUpdate = true;
    }
    shadows.checked = settings.shadows;
    updateLayers();
  }

  function setPlaying(next: boolean) {
    playing = Boolean(next && replay && replay.duration > 0);
    play.innerHTML = playing ? 'Ⅱ <span>Pause</span>' : '▶ <span>Play</span>';
    play.setAttribute('aria-label', playing ? 'Pause' : 'Play');
  }

  function jump(next: number) {
    if (!replay) return;
    time = Math.max(0, Math.min(next, replay.duration));
    cameras.snapFollow();
    dirty = true;
  }

  function installReplay(next: Replay) {
    replay = next;
    setPlaying(false);
    jump(0);
    world.setReplay(next);
    seek.max = String(next.duration || 1);
    get('duration').textContent = timecode(next.duration);
    get('replay-name').textContent = next.name;
    get('replay-name').title = next.name;
    get('lap-result').textContent = next.lapTime != null
      ? `${next.lapTime.toFixed(6)} s lap` : next.detail || next.outcome.replaceAll('_', ' ');
    const outcome = get('outcome');
    outcome.textContent = next.outcome === 'lap_complete' ? 'Lap complete' : next.outcome.replaceAll('_', ' ');
    outcome.dataset.failed = String(!next.outcome.endsWith('_complete') && next.outcome !== 'unreported');
    outcome.title = next.detail;
    get('load-label').textContent = next.minimumLoads ? 'Min. normal load' : 'Normal load';
    for (const input of [play, seek, get<HTMLButtonElement>('restart'),
      get<HTMLButtonElement>('prev'), get<HTMLButtonElement>('next')]) {
      input.disabled = next.samples.length < 2;
    }
    restore.hidden = fallback === null || next === fallback;
    updateCameraUI();
    reportReplayError('');
  }

  function togglePlay() {
    if (!replay) return;
    if (!playing && time >= replay.duration) jump(0);
    setPlaying(!playing);
  }

  function step(direction: number) {
    if (!replay) return;
    setPlaying(false);
    const floor = lowerSample(replay, time);
    const exact = Math.abs(replay.samples[floor].time - time) < 1e-10;
    const index = direction > 0 ? floor + 1 : floor - Number(exact);
    jump(replay.samples[Math.max(0, Math.min(index, replay.samples.length - 1))].time);
  }

  function toggleHUD() {
    hud.hidden = !hud.hidden;
    document.body.classList.toggle('hud-hidden', hud.hidden);
    get('hud-toggle').setAttribute('aria-pressed', String(!hud.hidden));
    dirty = true;
  }

  function reset() {
    cameras.reset();
    updateCameraUI();
  }

  const controls = ['speed', 'elapsed', 'progress', 'throttle', 'brake', 'steering', 'frontUse',
    'rearUse', 'frontLoad', 'rearLoad', 'clearance', 'playhead'];
  const readings = Object.fromEntries(controls.map((key) => [key, get(key)]));
  const progressBar = get<HTMLProgressElement>('progress-bar');
  const throttleBar = get<HTMLProgressElement>('throttle-bar');
  const brakeBar = get<HTMLProgressElement>('brake-bar');

  function updateReplayFrame() {
    if (!replay) return;
    sampleReplay(replay, time, frame);
    world.updateCar(frame);
    renderer.shadowMap.needsUpdate = shadows.checked;
    world.finish.visible = replay.outcome !== 'unreported' && (trajectory.checked || time >= replay.duration);
    seek.value = String(time);
    seek.setAttribute('aria-valuetext', timecode(time));
    readings.playhead.textContent = timecode(time);
    if (hud.hidden) return;
    const values = frame.values;
    readings.speed.textContent = fixed(values.speed, 3.6, 1, '');
    readings.elapsed.textContent = timecode(time);
    const percent = values.progress == null ? null : values.progress / manifest.length * 100;
    readings.progress.textContent = fixed(percent, 1, 1, '%');
    readings.progress.title = fixed(values.progress, 1, 1, ' m');
    readings.throttle.textContent = fixed(values.throttle, 100, 0, '%');
    readings.brake.textContent = fixed(values.brake, 100, 0, '%');
    readings.steering.textContent = fixed(values.steering, 180 / Math.PI, 1, '°');
    readings.frontUse.textContent = fixed(values.frontUse, 100, 1, '%');
    readings.rearUse.textContent = fixed(values.rearUse, 100, 1, '%');
    readings.frontLoad.textContent = fixed(values.frontLoad, 0.001, 2, ' kN');
    readings.rearLoad.textContent = fixed(values.rearLoad, 0.001, 2, ' kN');
    readings.clearance.textContent = `L ${fixed(values.left, 1, 2, ' m')} / R ${fixed(values.right, 1, 2, ' m')}`;
    progressBar.value = percent ?? 0;
    throttleBar.value = values.throttle ?? 0;
    brakeBar.value = values.brake ?? 0;
    minimap(frame.hasPose ? frame.position : undefined);
  }

  for (const button of cameraButtons) button.onclick = () => setCamera(button.dataset.camera as CameraMode);
  get('reset-camera').onclick = reset;
  get('hud-toggle').onclick = toggleHUD;
  get('lock').onclick = () => { reportReplayError(''); void cameras.lock(); };
  const flight = get<HTMLInputElement>('flight-speed');
  flight.oninput = () => {
    cameras.flightSpeed = flight.valueAsNumber;
    get('flight-value').textContent = `${cameras.flightSpeed} m/s`;
  };
  const distance = get<HTMLInputElement>('chase-distance');
  distance.oninput = () => {
    cameras.chaseDistance = distance.valueAsNumber;
    get('chase-value').textContent = `${cameras.chaseDistance} m`;
  };
  for (const input of [banking, terrain, trajectory, provenance, imagery, vegetation, trackside, shadows,
    ...Object.values(layerOptions)]) input.onchange = updateLayers;
  preset.onchange = applyQuality;
  play.onclick = togglePlay;
  seek.oninput = () => { setPlaying(false); jump(seek.valueAsNumber); };
  get('restart').onclick = () => jump(0);
  get('prev').onclick = () => step(-1);
  get('next').onclick = () => step(1);
  restore.onclick = () => {
    loadId++;
    if (!fallback) return;
    banking.checked = manifest.replay.banked ?? false;
    installReplay(fallback);
    updateLayers();
  };
  replayFile.onchange = async () => {
    const file = replayFile.files?.[0];
    replayFile.value = '';
    if (!file) return;
    const request = ++loadId;
    try {
      if (file.size > 32 * 1024 * 1024) throw new Error('Replay files must be 32 MiB or smaller.');
      const csv = await file.text();
      if (request === loadId) installReplay(readReplay(csv, file.name, manifest.origin, world.elevation));
    } catch (error) {
      if (request === loadId) reportReplayError(`${file.name} · ${error instanceof Error ? error.message : String(error)}`);
    }
  };
  document.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey ||
      (!cameras.locked && (event.target as Element | null)?.closest('input, select, textarea, [contenteditable]'))) return;
    const modes: CameraMode[] = ['orbit', 'flight', 'chase', 'cockpit'];
    const mode = modes[Number(event.key) - 1];
    if (mode) setCamera(mode);
    if (event.key.toLowerCase() === 'r') reset();
    if (event.key.toLowerCase() === 'h') toggleHUD();
    if (event.key === '[') step(-1);
    if (event.key === ']') step(1);
    if (event.code === 'Space' && !(event.target as Element | null)?.closest('button, summary, a')) {
      event.preventDefault();
      togglePlay();
    }
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) setPlaying(false); });
  new ResizeObserver(() => {
    const { clientWidth, clientHeight } = canvas.parentElement!;
    if (clientWidth && clientHeight) {
      renderer.setSize(clientWidth, clientHeight, false);
      cameras.camera.aspect = clientWidth / clientHeight;
      cameras.camera.updateProjectionMatrix();
    }
  }).observe(canvas.parentElement!);

  if (world.csv instanceof Error) {
    get('replay-name').textContent = 'No replay loaded';
    reportReplayError(world.csv.message);
  } else {
    try {
      fallback = readReplay(world.csv, manifest.replay.name, manifest.origin, world.elevation, manifest.replay.lapTime);
      banking.checked = manifest.replay.banked ?? false;
      installReplay(fallback);
    } catch (error) {
      get('replay-name').textContent = 'No replay loaded';
      reportReplayError(error instanceof Error ? error.message : String(error));
    }
  }
  replayFile.disabled = false;
  terrain.disabled = !manifest.terrain.tiles.length;
  if (terrain.disabled) terrain.checked = false;
  imagery.disabled = !world.photo;
  vegetation.disabled = !world.canopy.count;
  trackside.disabled = !world.trackside.children.length && !world.roads.some((road) => road.kerbs);
  for (const input of [imagery, vegetation, trackside]) if (input.disabled) input.checked = false;
  get('track-length').textContent = `${(manifest.length / 1000).toFixed(3)} km`;
  get('elevation-key').textContent = `${(world.elevation[0] + manifest.origin[2]).toFixed(1)}–${(world.elevation[1] + manifest.origin[2]).toFixed(1)} m telemetry-local`;
  get('terrain-note').textContent = [manifest.terrain.status, ...world.sceneryWarnings].join(' · ');
  if (!terrain.disabled) {
    const attribution = document.createElement('a');
    attribution.href = 'https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html';
    attribution.textContent = 'Data © Service public de Wallonie · CC BY 4.0';
    attribution.target = '_blank';
    attribution.rel = 'noopener';
    get('terrain-note').append(' · ', attribution);
  }
  applyQuality();
  updateCameraUI();
  minimap();
  sceneStatus.hidden = true;

  let previous = performance.now();
  let windowStart = previous;
  let count = 0;
  renderer.setAnimationLoop((now) => {
    const elapsed = Math.max(0, (now - previous) / 1000);
    previous = now;
    if (playing && replay) {
      time = Math.min(replay.duration, time + elapsed * Number(rate.value));
      if (time >= replay.duration) setPlaying(false);
      dirty = true;
    }
    if (dirty) {
      updateReplayFrame();
      dirty = false;
    }
    cameras.update(Math.min(elapsed, 0.08), replay ? frame : null);
    world.sky.position.copy(cameras.camera.position);
    world.canopy.update(cameras.camera.position, quality);
    renderer.render(world.scene, cameras.camera);
    if (++count && now - windowStart >= 1000) {
      get('frames').textContent = `${((now - windowStart) / count).toFixed(1)} ms/frame`;
      windowStart = now;
      count = 0;
    }
  });
}

main().catch((error: unknown) => {
  sceneStatus.hidden = false;
  sceneStatus.textContent = error instanceof Error ? error.message : String(error);
  get('replay-name').textContent = 'Viewer unavailable';
});
