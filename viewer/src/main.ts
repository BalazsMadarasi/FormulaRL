import { video, liveVideo, download } from './capture';
import { lighting } from './lighting';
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
  const inspect = get<HTMLInputElement>('inspect');
  const trajectory = get<HTMLInputElement>('trajectory');
  const provenance = get<HTMLInputElement>('provenance');
  const preset = get<HTMLSelectElement>('quality');
  const imagery = get<HTMLInputElement>('imagery');
  const vegetation = get<HTMLInputElement>('vegetation');
  const trackside = get<HTMLInputElement>('trackside');
  const population = get<HTMLSelectElement>('population');
  const shadows = get<HTMLInputElement>('shadows');
  const layerOptions = Object.fromEntries(
    ['paint', 'interpolated', 'nominal', 'history', 'elevation'].map((key) => [key, get<HTMLInputElement>(key)]),
  );
  const panels = document.querySelectorAll<HTMLDetailsElement>('.popover');
  for (const panel of panels) panel.ontoggle = () => {
    if (panel.open) for (const other of panels) if(other!==panel) other.open=false;
  };
  const angle = get<HTMLSelectElement>('angle');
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

  const cameras = new ViewerCameras(canvas, world.bounds, world.centers, () => {
    const index = Number(banking.checked);
    const surface = world.roads[index].surface;
    const shoulder = world.terrainLayer.shoulders[index];
    return terrain.checked && shoulder ? [surface, shoulder, ...world.hills.children] : [surface];
  }, () => {
    get('flight-control').hidden = cameras.mode !== 'flight' || cameras.locked;
    get('locked-hint').hidden = !cameras.locked;
  }, (message) => reportReplayError(`Could not capture the mouse. ${message}`));

  function setCamera(mode: CameraMode) {
    if (!replay && mode !== 'orbit' && mode !== 'flight') { angle.value=cameras.mode; return; }
    cameras.setMode(mode);
    updateCameraUI();
  }

  function updateCameraUI() {
    angle.value = cameras.mode;
    for (const option of angle.options) option.disabled=!replay && !['orbit','flight'].includes(option.value);
    get<HTMLButtonElement>('intro').disabled=!replay;
    for (const button of cameraButtons) {
      button.setAttribute('aria-pressed', String(button.dataset.camera === cameras.mode));
      button.disabled = !replay && ['chase', 'cockpit'].includes(button.dataset.camera ?? '');
    }
    get('flight-control').hidden = cameras.mode !== 'flight' || cameras.locked;
    get('chase-control').hidden = cameras.mode !== 'chase';
    dirty = true;
  }

  function updateLayers() {
    world.terrainLayer.setVisible(terrain.checked);
    world.terrainLayer.setImagery(imagery.checked);
    const illustrated = trackside.checked && !inspect.checked;
    world.terrainLayer.setScenery(illustrated);
    trackside.disabled = inspect.checked || !hasScenery;
    vegetation.disabled = inspect.checked || !world.canopy.count;
    world.canopy.group.visible = terrain.checked && vegetation.checked && !inspect.checked;
    world.terrainLayer.setCanopyShade(world.canopy.group.visible);
    world.trackside.visible = terrain.checked && illustrated;
    population.disabled = !world.trackside.visible || !hasScenery;
    world.operations.visible = population.value !== 'empty';
    world.raceWeekend.visible = population.value === 'race';
    for (const rail of world.rails) rail.visible = illustrated;
    world.contactShadow.visible = shadows.checked;
    renderer.shadowMap.enabled = shadows.checked;
    renderer.shadowMap.needsUpdate = shadows.checked;
    for (const [index, road] of world.roads.entries()) {
      road.group.visible = index === Number(banking.checked);
      road.surface.material = provenance.checked && layerOptions.elevation.checked ? road.height : road.asphalt;
      if (road.kerbs) road.kerbs.visible = illustrated;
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

    const anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), settings.anisotropy);
    for (const texture of [world.photo, world.asphaltMap]) {
      if (!texture) continue;
      texture.anisotropy = anisotropy;
      texture.needsUpdate = true;
    }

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
    get<HTMLSelectElement>('gap').value = distance.value;
    get('chase-value').textContent = `${cameras.chaseDistance} m`;
  };
  for (const input of [banking, inspect, terrain, trajectory, provenance, imagery, vegetation, trackside, population, shadows,
    ...Object.values(layerOptions)]) input.onchange = updateLayers;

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
    if (cameras.mode==='intro') return;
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
    if (!capturing && clientWidth && clientHeight) {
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
  const hasScenery = world.trackside.children.some(child => child !== world.operations && child !== world.raceWeekend)
    || world.roads.some(road => road.kerbs);
  trackside.disabled = !hasScenery;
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
  const light = lighting(renderer, world, cameras.camera, applyQuality);
  updateLayers();
  updateCameraUI();
  minimap();
  sceneStatus.hidden = true;

  const benchmark = get<HTMLButtonElement>('benchmark');
  const results = get('results'), recommend = get<HTMLButtonElement>('recommend');
  let cancelTest = false, measuring = false;
  benchmark.onclick = async () => {
    if (measuring) { cancelTest = true; return; }
    if (!replay || replay.duration < 6) {
      results.textContent = 'Load a replay of at least six seconds.';
      return;
    }
    const original = { replay, time, playing, mode:cameras.mode, target:cameras.orbit.target.clone(),
      position:cameras.camera.position.clone(), rotation:cameras.camera.quaternion.clone() };
    const nextFrame = () => new Promise<number>(resolve => requestAnimationFrame(resolve));
    const scenes = ['Opening','Climb','Forest'];
    const intervals: number[][] = [[],[],[]];
    recommend.hidden = true;
    measuring = true;
    cancelTest = false;
    benchmark.textContent = 'Cancel test';
    setPlaying(false);
    try {
      for (let i=0;i<3;i++) {
        results.textContent = scenes[i] + ' · ' + (i+1) + '/3';
        setCamera(i===2 ? 'cockpit' : 'chase');
        const start = (original.replay.duration-4)*[.09,.265,.934][i];
        let last = await nextFrame();
        for (let sample=0;sample<240;sample++) {
          if (cancelTest || original.replay!==replay || document.hidden) {
            results.textContent = 'Test cancelled.';
            return;
          }
          jump(start+sample/60);
          const now = await nextFrame();
          if (sample>=30) intervals[i].push(now-last);
          last = now;
        }
      }
      const fps = (ds:number[])=>1000*ds.length/ds.reduce((sum,d)=>sum+d,0);
      const all = intervals.flat().sort((a,b)=>a-b);
      const slow = intervals.map(fps);
      const index = slow.indexOf(Math.min(...slow));
      const p95 = all[Math.floor(all.length*.95)];
      results.textContent = `${fps(all).toFixed(1)} FPS · p95 ${p95.toFixed(1)} ms · p99 ${all[Math.floor(all.length*.99)].toFixed(1)} ms · ${all.filter(n=>n>33.33).length} over 33 ms. Slowest section ${scenes[index]} at ${slow[index].toFixed(1)} FPS.`;
      const levels = ['low','medium','high','ultra'];
      const q = levels.indexOf(quality);
      const step = slow[index]<[120,90,60,40][q] || p95>[10,13.9,20,30][q] ? -1 :
        slow[index]>115 && p95<10 && q<2 ? 1 : 0;
      const choice = levels[Math.max(0,q+step)];
      recommend.hidden = false;
      recommend.textContent = 'Apply recommended ' + choice;
      recommend.onclick = () => {
        preset.value = choice;
        preset.dispatchEvent(new Event('change',{bubbles:true}));
        recommend.hidden = true;
      };
    } finally {
      if (original.replay===replay) {
        setCamera(original.mode);
        cameras.camera.position.copy(original.position);
        cameras.camera.quaternion.copy(original.rotation);
        cameras.orbit.target.copy(original.target);
        jump(original.time);
        setPlaying(original.playing && !document.hidden);
      }
      measuring = false;
      benchmark.textContent = 'Test performance';
    }
  };

  const overlay = get<HTMLInputElement>('lower-third');
  const card = get('broadcast-card');
  let introStart = -1;
  let previousMode:CameraMode = 'chase';
  let resume = false;
  function presentation(on:boolean) {
    document.body.classList.toggle('present',on);
    if (on) {
      document.querySelectorAll<HTMLDetailsElement>('.popover').forEach(el=>el.open=false);
      if (!document.fullscreenElement) void document.documentElement.requestFullscreen?.().catch(()=>{});
    } else if (document.fullscreenElement) void document.exitFullscreen().catch(()=>{});
  }
  function skipIntro() {
    if (introStart<0) return;
    introStart=-1;
    setCamera(previousMode);
    setPlaying(resume);
  }
  get('present').onclick = () => presentation(true);
  get('intro').onclick = () => {
    if (!replay) return;
    previousMode=cameras.mode; resume=playing;
    setPlaying(false); introStart=performance.now();
    setCamera('intro');
    presentation(true);
  };
  document.addEventListener('fullscreenchange',()=>{
    if (!document.fullscreenElement) { skipIntro(); presentation(false); }
  });
  document.addEventListener('keydown',event=>{
    if (event.key==='Escape') {
      skipIntro(); presentation(false);
      panels.forEach(panel=>panel.open=false);
    }
    if (event.key===' ' && introStart>=0) { event.preventDefault(); skipIntro(); }
    if (event.key.toLowerCase()==='f' && !event.repeat && !event.ctrlKey && !event.altKey && !event.metaKey
        && !(event.target as Element)?.closest('input,select,textarea')) {
      skipIntro(); presentation(!document.body.classList.contains('present'));
    }
  });
  angle.onchange = () => setCamera(angle.value as CameraMode);
  const gap = get<HTMLSelectElement>('gap');
  gap.onchange = () => {
    distance.value=gap.value;
    distance.dispatchEvent(new Event('input'));
    setCamera('chase');
  };
  const sliders = {
    eye:['Eye height · cm',-4,9], fov:['FOV · °',34,95], pitch:['Pitch',-100,100],
    horizon:['Level horizon',0,100], look:['Look ahead',0,14], damping:['Response',2,30],
    corner:['Cornering',0,100], acceleration:['Acceleration',0,100],
    speedFov:['Speed FOV',0,100], vibration:['Vibration',0,100],
  } as const;
  const settings = cameras.settings;
  get<HTMLInputElement>('motion').onchange = e=>settings.motion=(e.target as HTMLInputElement).checked;
  for (const key of Object.keys(sliders) as (keyof typeof sliders)[]) {
    const [label,min,max] = sliders[key];
    const row=document.createElement('label');
    row.innerHTML=label+'<input type="range"><output></output>';
    const input=row.querySelector('input')!;
    input.min=String(min); input.max=String(max); input.value=String(settings[key]);
    input.oninput=()=>{
      settings[key]=input.valueAsNumber;
      row.querySelector('output')!.textContent=input.value;
      cameras.snapFollow();
    };
    input.dispatchEvent(new Event('input'));
    get('rig').append(row);
  }
  const palettes = [
    ['#b7df29','#353e44','#ff6635'],['#e4f6ff','#225278','#29c8f2'],
    ['#262830','#52515b','#bbfb54'],['#ff4327','#262126','#ffe967'],['#115948','#dbe7db','#f2bf57'],
  ];
  const paints=['primary','secondary','accent'].map(id=>get<HTMLInputElement>(id));
  const digits=get<HTMLInputElement>('number');
  const paint=()=>world.car.paint(paints.map(e=>e.value),Math.min(99,Math.max(0,Math.round(Number(digits.value)))));
  for(const field of [...paints,digits]) field.oninput=paint;
  const livery=get<HTMLSelectElement>('livery');
  livery.onchange=()=>{
    paints.forEach((field,i)=>field.value=palettes[livery.selectedIndex][i]);
    paint();
  };
  for (const [id,obj] of Object.entries({halo:world.car.halo,padding:world.car.padding,'steering-wheel':world.car.controls})) {
    const toggle=get<HTMLInputElement>(id);
    toggle.onchange=()=>{ obj.visible=toggle.checked; renderer.shadowMap.needsUpdate=true; };
  }
  function caption() {
    const speed = frame.values.speed;
    const name=angle.selectedOptions[0]?.textContent ?? 'Spa';
    return 'FormulaRL   /   '+name+'   ·   '+timecode(time)+'   ·   '+(speed==null?'—':Math.round(speed*3.6))+' km/h';
  }

  let capturing = false, cancelled = false;
  const status=get('capture-status');
  const nextTick = ()=>new Promise(resolve=>requestAnimationFrame(resolve));
  async function capture(kind:string) {
    if (capturing || measuring || introStart>=0) return;
    if (!replay && kind!=='png') { status.textContent='Load a replay first.'; return; }
    const option=(id:string)=>Number(get<HTMLSelectElement>(id).value);
    const height=option('resolution'), fps=option('fps');
    if (height>1440 && kind!=='png') { status.textContent='Choose 1080p or 1440p for video.'; return; }
    const width=Math.round(height*option('aspect')/2)*2;
    const duration=Math.min(option('length')||Infinity,(replay?.duration??0)-time);
    if (kind!=='png' && duration<1/fps) { status.textContent='Seek before the replay end.'; return; }
    const out=document.createElement('canvas');
    out.width=width; out.height=height;
    const ctx=out.getContext('2d',{alpha:false})!;
    const original={time,playing,orbit:cameras.orbit.enabled,ratio:renderer.getPixelRatio(),aspect:cameras.camera.aspect,
      rotation:cameras.camera.quaternion.clone(),position:cameras.camera.position.clone()};
    const locked = [...document.querySelectorAll<HTMLElement>('.topbar,.transport,.scene-tools')];
    const restoreInert=locked.map(el=>el.inert);
    capturing=true; cancelled=false;
    cameras.orbit.enabled=false;
    setPlaying(false);
    locked.forEach(el=>el.inert=true);
    const draw=(offset:number)=>{
      if(cancelled || document.hidden) return false;
      if(kind!=='png') jump(original.time+offset);
      renderFrame(0);
      ctx.drawImage(canvas,0,0,width,height);
      if(overlay.checked && replay) {
        const unit=height/1080;
        ctx.save();ctx.scale(unit,unit);
        ctx.fillStyle='#101413ec';ctx.fillRect(22,976,550,60);
        ctx.fillStyle='#d3ef69';ctx.fillRect(22,976,6,60);
        ctx.font='bold 20px monospace';ctx.fillStyle='white';ctx.fillText(caption(),40,1013,512);
        ctx.restore();
      }
      return true;
    };
    try {
      renderer.setPixelRatio(1);
      renderer.setSize(width,height,false);
      cameras.camera.aspect=width/height;
      cameras.camera.updateProjectionMatrix();
      let blob:Blob;
      if(kind==='png'){
        draw(0);
        blob=await new Promise<Blob>((resolve,reject)=>out.toBlob(b=>b?resolve(b):reject(Error('PNG failed'))));
      }else if(kind==='live'){
        status.textContent='Recording · Esc stops';
        blob=await liveVideo(out,fps,duration,draw);
      }else{
        const frames=Math.ceil(duration*fps-1e-6);
        blob=await video(out,fps,frames,async i=>{
          if(i%3===0) await nextTick();
          if(!draw(i/fps)) throw Error('Export cancelled.');
          status.textContent='Encoding '+(i+1)+' / '+frames+' · Esc cancels';
        });
      }
      if(!blob.size) throw Error('No frames captured.');
      download(blob,'FormulaRL-'+cameras.mode+'-'+height+'p.'+(kind==='png'?'png':'webm'));
      status.textContent='Saved '+width+' × '+height+' · '+(blob.size/1e6).toFixed(2)+' MB';
    }catch(error){status.textContent=error instanceof Error?error.message:String(error);}
    finally{
      locked.forEach((el,i)=>el.inert=restoreInert[i]);
      renderer.setPixelRatio(original.ratio);
      const parent=canvas.parentElement!;
      renderer.setSize(parent.clientWidth,parent.clientHeight,false);
      cameras.camera.aspect=parent.clientWidth/parent.clientHeight||original.aspect;
      cameras.camera.position.copy(original.position);
      cameras.camera.quaternion.copy(original.rotation);
      cameras.camera.updateProjectionMatrix();
      jump(original.time);setPlaying(original.playing&&!document.hidden);
      cameras.orbit.enabled=original.orbit;
      capturing=false;
      previous=performance.now();
    }
  }
  for(const kind of ['png','live','offline']) get(kind).onclick=()=>void capture(kind);
  document.addEventListener('keydown',event=>{
    if(!capturing) return;
    if(event.key==='Escape') cancelled=true;
    event.stopImmediatePropagation();
  },true);

  function renderFrame(elapsed:number) {
    if (dirty) {
      updateReplayFrame();
      dirty = false;
    }
    if (introStart>=0) {
      cameras.intro=(performance.now()-introStart)/1000;
      if (cameras.intro>=20) skipIntro();
    }
    card.hidden=!overlay.checked || !replay || introStart>=0;
    if (!card.hidden) card.textContent=caption();
    cameras.update(Math.min(elapsed, 0.08), replay ? frame : null, time);
    world.activityTime.value = time;
    world.windTime.value = time * light.wind;
    world.updateGrass(cameras.camera.position, quality, world.trackside.visible && world.canopy.group.visible);
    if (world.trackside.visible) world.updateStands(cameras.camera.position);
    world.sky.position.copy(cameras.camera.position);
    world.canopy.update(cameras.camera.position, quality, light.range);
    light.render(quality, inspect.checked || (provenance.checked && Object.values(layerOptions).some(o=>o.checked)));
  }

  let previous = performance.now();
  let windowStart = previous;
  let count = 0;
  renderer.setAnimationLoop((now) => {
    if (capturing) return;
    const elapsed = Math.max(0, (now - previous) / 1000);
    previous = now;
    if (playing && replay) {
      time = Math.min(replay.duration, time + elapsed * Number(rate.value));
      if (time >= replay.duration) setPlaying(false);
      dirty = true;
    }
    renderFrame(elapsed);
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
