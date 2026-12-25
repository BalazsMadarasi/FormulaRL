import { WebGLRenderer } from 'three';
import { Cameras, views, type View } from './cameras';
import { liveOptions, startLive } from './live';
import { circuitMap } from './map';
import { pipeline } from './render';
import { makeFrame, readReplay, sampleReplay, timeAtProgress, type Replay } from './replay';
import { asset, loadScene } from './scene';
import { telemetryPanel } from './telemetry';
import './style.css';

const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = get<HTMLCanvasElement>('scene');
const curtain = get('curtain');
// Live laps are shown this much late, so that uneven arrivals do not show.
const liveDelay = 0.2;

function lapTime(seconds: number, digits = 1) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${(seconds - minutes * 60).toFixed(digits).padStart(3 + digits, '0')}`;
}
const option = (value: string, text: string) => new Option(text, value);

async function main() {
  const circuits: { id: string; name: string }[] = await (await asset('circuits.json')).json();
  if (!circuits.length) throw new Error('No circuit has been exported. Run python -m scripts.export_viewer from FormulaRL.');
  const address = new URLSearchParams(location.search);
  const circuit = circuits.find(item => item.id === address.get('circuit')) ?? circuits[0];
  document.title = `FormulaRL · ${circuit.name}`;
  curtain.textContent = `Loading ${circuit.name}…`;
  canvas.setAttribute('aria-label', `A Formula car driving a lap of ${circuit.name}`);

  let renderer: WebGLRenderer;
  try {
    renderer = new WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  } catch {
    throw new Error('This page needs WebGL 2. Turn on graphics acceleration in the browser and reload.');
  }
  const [world, live] = await Promise.all([loadScene(circuit.id), liveOptions()]);
  const { manifest } = world, { laps } = manifest;
  if (!laps.length) throw new Error(`No lap of ${circuit.name} has been exported.`);
  for (const credit of document.querySelectorAll<HTMLElement>('[data-circuit]')) credit.hidden = credit.dataset.circuit !== (circuit.id === 'spa' ? 'spa' : 'map');
  get('elevation').textContent = manifest.elevationSource;
  get('geometry').textContent = manifest.geometrySource;

  const loaded = new Map<string, Promise<Replay>>();
  const load = (id: string) => {
    const lap = laps.find(item => item.id === id)!;
    if (!loaded.has(id)) loaded.set(id, asset(`${circuit.id}/${lap.file}`).then(response => response.text())
      .then(csv => readReplay(csv, lap.driver, manifest.origin, world.elevation, lap.lapTime)));
    return loaded.get(id)!;
  };

  const cameras = new Cameras(world.centers, world.bridges);
  const film = pipeline(renderer, world, cameras.camera);
  const frame = makeFrame(), rivalFrame = makeFrame();
  let lap: Replay, rival: Replay | null = null;
  let time = 0, paused = false, fading = false, ghostShown = true;
  // Asked for a live lap, and receiving it. Preparing a driver can take minutes.
  let asked = false, running = false, stopLive = () => {};

  const scrub = get<HTMLInputElement>('scrub');
  const jump = (to: number) => {
    time = to;
    cameras.cut = true;
    fading = false;
    curtain.classList.add('open');
  };
  scrub.oninput = () => jump(scrub.valueAsNumber);

  // Readout
  const speed = get('speed'), clock = get('clock');
  const pedals = (['throttle', 'brake'] as const).map(name => {
    const row = get(name), percent = row.querySelector('.percent')!;
    return () => {
      const pressed = frame.values[name];
      row.style.setProperty('--pressed', String(pressed ?? 0));
      percent.textContent = pressed === null ? '–' : `${Math.round(pressed * 100)}%`;
    };
  });
  const drs = get('drs'), drsState = drs.querySelector('.state')!;
  const real = get('real'), realSpeed = real.querySelector('.speed')!, gap = real.querySelector('.gap')!;
  const rivalRow = get('rival'), rivalToggle = get<HTMLButtonElement>('ghost');
  const signed = (value: number) => `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(2)} s`;
  const moveMap = circuitMap(get('map'), world.centers, manifest.startRow, world.corners);
  const panel = get('telemetry'), panelToggle = get<HTMLButtonElement>('charts');
  const charts = telemetryPanel(panel, manifest.length, progress => {
    const then = timeAtProgress(lap, progress);
    if (then !== null && !running) jump(then);
  });

  function show(replay: Replay, against: Replay | null) {
    lap = replay;
    rival = against;
    drs.hidden = !running && lap.samples.every(sample => sample.values.drs === null);
    const noReal = lap.samples.every(sample => sample.values.realDelta === null);
    for (const row of real.querySelectorAll<HTMLElement>('.measured')) row.hidden = noReal;
    rivalRow.hidden = rivalToggle.hidden = !rival;
    real.hidden = noReal && !rival;
    if (rival) rivalRow.querySelector('dt')!.textContent = 'Gap to ghost car';
    else world.updateGhost(rivalFrame, false);
    // Stop short of the closing fade.
    scrub.max = String(Math.max(0, lap.duration - 0.4));
    scrub.hidden = running;
    if (!running) world.layRubber(lap);
    if (!panel.hidden) charts.draw(lap, rival);
  }
  function toggleGhost() {
    ghostShown = !ghostShown;
    rivalToggle.setAttribute('aria-pressed', String(ghostShown));
  }
  rivalToggle.onclick = toggleGhost;
  function toggleCharts() {
    panel.hidden = !panel.hidden;
    panelToggle.setAttribute('aria-pressed', String(!panel.hidden));
    if (!panel.hidden) charts.draw(lap, rival);
  }
  panelToggle.onclick = toggleCharts;

  // Choices
  const circuitMenu = get<HTMLSelectElement>('circuit'), driverMenu = get<HTMLSelectElement>('driver');
  const againstMenu = get<HTMLSelectElement>('against'), gripMenu = get<HTMLSelectElement>('grip');
  const modes = [...document.querySelectorAll<HTMLButtonElement>('[data-mode]')], go = get<HTMLButtonElement>('go');
  const status = get('status');
  circuitMenu.replaceChildren(...circuits.map(item => option(item.id, item.name)));
  circuitMenu.value = circuit.id;
  circuitMenu.onchange = () => { location.search = String(new URLSearchParams({ circuit: circuitMenu.value })); };
  const named = (item: typeof laps[number]) => `${item.driver}${item.lapTime ? ` · ${lapTime(item.lapTime, 3)}` : ''}`;
  let mode: 'replay' | 'live' = 'replay';
  const liveDrivers = live?.circuits[circuit.id] ?? [], canLive = liveDrivers.length > 0;
  function fillMenus() {
    driverMenu.replaceChildren(...(mode === 'live' ? liveDrivers.map(item => option(item.id, item.name)) : laps.map(item => option(item.id, named(item)))));
    againstMenu.replaceChildren(option('', 'Nothing'), ...laps.map(item => option(item.id, named(item))));
  }
  const compared = async () => againstMenu.value ? load(againstMenu.value) : null;
  async function showReplay() {
    const chosen = driverMenu.value, other = againstMenu.value;
    const [replay, against] = await Promise.all([load(chosen), other === chosen ? null : compared()]);
    if (mode !== 'replay' || driverMenu.value !== chosen || againstMenu.value !== other) return;
    const fresh = lap !== replay;
    show(replay, against);
    if (fresh) jump(0);
  }
  function halt() {
    stopLive();
    stopLive = () => {};
    asked = running = false;
    document.body.classList.remove('running');
    go.textContent = 'Start';
    driverMenu.disabled = gripMenu.disabled = false;
  }
  async function setMode(next: typeof mode) {
    halt();
    mode = next;
    for (const button of modes) button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
    get('live-options').hidden = mode !== 'live';
    fillMenus();
    status.textContent = 'Recorded lap';
    if (mode === 'replay') {
      driverMenu.value = laps.some(item => item.id === address.get('lap')) ? address.get('lap')! : laps[0].id;
      againstMenu.value = laps.find(item => item.id !== driverMenu.value)?.id ?? '';
      await showReplay();
    } else {
      status.textContent = 'Choose a driver and start the simulation. Until then the page shows a recorded lap.';
    }
  }
  for (const button of modes) {
    button.hidden = !canLive;
    button.onclick = () => void setMode(button.dataset.mode as typeof mode);
  }
  gripMenu.replaceChildren(...(live?.grips ?? []).map(grip => option(String(grip), grip === 1 ? 'Dry, as planned' : `${Math.round((1 - grip) * 100)}% less grip`)));
  driverMenu.onchange = againstMenu.onchange = () => {
    if (mode === 'replay') showReplay().catch((error: Error) => { status.textContent = error.message; });
    else if (running) void compared().then(other => show(lap, other));
  };
  go.onclick = async () => {
    if (asked) {
      status.textContent = running ? 'Stopped. This is the simulated part.' : 'Stopped before the lap began.';
      halt();
      show(lap, rival);
      return;
    }
    const driver = `${driverMenu.selectedOptions[0].text}, live`;
    status.textContent = 'Preparing the driver. The first time on a circuit can take minutes.';
    go.textContent = 'Stop';
    asked = driverMenu.disabled = gripMenu.disabled = true;
    stopLive = startLive({ circuit: circuit.id, driver: driverMenu.value, grip: gripMenu.value }, driver, manifest.origin, world.elevation, {
      start(replay) {
        status.textContent = 'Live: simulating now';
        running = true;
        document.body.classList.add('running');
        paused = false;
        show(replay, null);
        jump(0);
        void compared().then(other => { if (lap === replay) show(lap, other); });
      },
      end(outcome) {
        halt();
        status.textContent = outcome === 'lap_complete' ? `Live lap completed in ${lapTime(lap.duration, 2)}.` : `The live lap ended: ${outcome.replaceAll('_', ' ')}.`;
        show(lap, rival);
      },
      fail(message) {
        halt();
        status.textContent = message;
        show(lap, rival);
      },
    });
  };
  addEventListener('pagehide', () => stopLive());
  await setMode('replay');

  const buttons = [...document.querySelectorAll<HTMLButtonElement>('[data-view]')];
  function look(view: View) {
    cameras.set(view);
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.view === view));
  }
  for (const button of buttons) button.onclick = () => look(button.dataset.view as View);
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.repeat || event.target instanceof HTMLSelectElement) return;
    const view = views[Number(event.key) - 1];
    if (view) look(view);
    else if (event.key.toLowerCase() === 'c') look(views[(views.indexOf(cameras.view) + 1) % views.length]);
    else if (event.key.toLowerCase() === 'g') toggleGhost();
    else if (event.key.toLowerCase() === 't') toggleCharts();
    else if (event.code === 'Space' && !(event.target instanceof HTMLButtonElement)) { event.preventDefault(); paused = !paused; }
  });

  // Controls step aside while nobody is using them.
  let idle = 0;
  const wake = () => {
    document.body.classList.remove('idle');
    clearTimeout(idle);
    idle = window.setTimeout(() => document.body.classList.add('idle'), 3500);
  };
  for (const type of ['pointermove', 'pointerdown', 'keydown', 'focusin']) document.addEventListener(type, wake);
  wake();

  // Resolution follows the graphics card, in place of a settings menu.
  let scale = Math.min(devicePixelRatio, 1.5);
  function resize() {
    const { clientWidth, clientHeight } = document.documentElement;
    renderer.setPixelRatio(scale);
    renderer.setSize(clientWidth, clientHeight, false);
    cameras.camera.aspect = clientWidth / clientHeight;
    film.resize();
    cameras.cut = true;
  }
  addEventListener('resize', resize);
  resize();

  // Development builds can place the camera freely to check the models.
  let inspect: ((camera: typeof cameras.camera) => void) | undefined;
  let drawnTo = 0;
  function draw(elapsed: number) {
    sampleReplay(lap, time, frame);
    world.updateCar(frame);
    const ghost = rival !== null && ghostShown;
    if (rival) {
      sampleReplay(rival, Math.min(time, rival.duration), rivalFrame);
      world.updateGhost(rivalFrame, ghostShown);
      const then = timeAtProgress(rival, frame.values.progress ?? 0);
      if (then !== null) rivalRow.querySelector('dd')!.textContent = signed(time - then);
    }
    moveMap(frame.position, ghost ? rivalFrame.position : null);
    if (!panel.hidden) {
      if (running && lap.duration > drawnTo + 0.5 || lap.duration < drawnTo) {
        drawnTo = lap.duration;
        charts.draw(lap, rival);
      }
      charts.follow(frame.values.progress ?? 0);
    }
    cameras.update(elapsed, frame, time);
    inspect?.(cameras.camera);
    world.windTime.value = time;
    world.sky.position.copy(cameras.camera.position);
    world.updateGrass(cameras.camera.position);
    world.updateStands(cameras.camera.position);
    film.render(elapsed, cameras.cut);
    cameras.cut = false;
    speed.textContent = String(Math.round((frame.values.speed ?? 0) * 3.6));
    clock.textContent = lapTime(time);
    scrub.value = String(time);
    scrub.setAttribute('aria-valuetext', lapTime(time));
    for (const update of pedals) update();
    const open = (frame.values.drs ?? 0) > 0.5;
    drs.classList.toggle('open', open);
    drsState.textContent = open ? 'Open' : 'Closed';
    const { realSpeed: pace, realDelta: delta } = frame.values;
    if (pace !== null && delta !== null) {
      realSpeed.textContent = `${Math.round(pace * 3.6)} km/h`;
      gap.textContent = signed(delta);
    }
  }

  let previous = 0, slow = 0, frames = 0;
  if (import.meta.env.DEV) Object.assign(window, { viewer: {
    renderer, world, show: look, stats: () => ({ ms: slow, ...renderer.info.render, scale }),
    seek(fraction: number) { jump(lap.duration * fraction); },
    pause(on: boolean) { paused = on; },
    inspect(place: typeof inspect) { inspect = place; cameras.cut = true; },
  } });
  draw(0);
  curtain.classList.add('open');
  renderer.setAnimationLoop(now => {
    const elapsed = previous ? Math.min(0.1, (now - previous) / 1000) : 0;
    previous = now;
    slow += (elapsed * 1000 - slow) * 0.05;
    if (++frames > 150 && slow > 21 && scale > 0.6 && !document.hidden) {
      scale = Math.max(0.6, scale * 0.85);
      frames = 0;
      resize();
    }
    if (running) {
      // Follow the simulation, catching up gently after a pause or a delay.
      const target = Math.max(0, lap.duration - liveDelay);
      if (!paused) time = Math.abs(target - time) > 1 ? target : Math.min(lap.duration, time + elapsed + (target - time) * 0.04);
    } else {
      if (!paused && !scrub.matches(':active')) time += elapsed;
      if (time > lap.duration - 0.35 && !fading && mode === 'replay') {
        fading = true;
        curtain.classList.remove('open');
      }
      if (mode === 'live') time = Math.min(time, lap.duration);
      else if (time >= lap.duration + 0.15) jump(0);
    }
    draw(paused ? 0 : elapsed);
  });
}

main().catch((error: unknown) => {
  curtain.classList.remove('open');
  curtain.textContent = error instanceof Error ? error.message : String(error);
});
