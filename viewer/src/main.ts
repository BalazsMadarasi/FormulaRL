import { WebGLRenderer } from 'three';
import { Cameras, views, type View } from './cameras';
import { pipeline } from './render';
import { makeFrame, readReplay, sampleReplay, timeAtProgress } from './replay';
import { loadScene } from './scene';
import './style.css';

const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = get<HTMLCanvasElement>('scene');
const curtain = get('curtain');

function lapTime(seconds: number) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${(seconds - minutes * 60).toFixed(1).padStart(4, '0')}`;
}

async function main() {
  let renderer: WebGLRenderer;
  try {
    renderer = new WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  } catch {
    throw new Error('This page needs WebGL 2. Turn on graphics acceleration in the browser and reload.');
  }
  const world = await loadScene();
  const { manifest } = world;
  const lap = readReplay(world.csv, manifest.replay.name, manifest.origin, world.elevation, manifest.replay.lapTime);
  world.setReplay(lap);
  const cameras = new Cameras(world.centers);
  const film = pipeline(renderer, world, cameras.camera);
  const frame = makeFrame();
  const rival = world.ghostCsv && manifest.ghost
    ? readReplay(world.ghostCsv, manifest.ghost.name, manifest.origin, world.elevation, manifest.ghost.lapTime) : null;
  const rivalFrame = makeFrame(), rivalRow = get('rival'), rivalToggle = get<HTMLButtonElement>('ghost');
  let ghostShown = rival !== null;
  rivalRow.hidden = rivalToggle.hidden = !rival;
  if (rival) rivalRow.querySelector('dt')!.textContent = `Gap to ${rival.name.toLowerCase()}`;
  const toggleGhost = () => {
    ghostShown = rival !== null && !ghostShown;
    rivalToggle.setAttribute('aria-pressed', String(ghostShown));
  };
  rivalToggle.onclick = toggleGhost;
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
  drs.hidden = lap.samples.every(sample => sample.values.drs === null);
  const real = get('real'), realSpeed = real.querySelector('.speed')!, gap = real.querySelector('.gap')!;
  const noReal = lap.samples.every(sample => sample.values.realDelta === null);
  for (const row of real.querySelectorAll<HTMLElement>('.measured')) row.hidden = noReal;
  real.hidden = noReal && !rival;
  const signed = (gap: number) => `${gap < 0 ? '−' : '+'}${Math.abs(gap).toFixed(2)} s`;
  const buttons = [...document.querySelectorAll<HTMLButtonElement>('[data-view]')];

  function show(view: View) {
    cameras.set(view);
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.view === view));
  }
  for (const button of buttons) button.onclick = () => show(button.dataset.view as View);

  let time = 0, paused = false, fading = false;
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.repeat) return;
    const view = views[Number(event.key) - 1];
    if (view) show(view);
    else if (event.key.toLowerCase() === 'c') show(views[(views.indexOf(cameras.view) + 1) % views.length]);
    else if (event.key.toLowerCase() === 'g') toggleGhost();
    else if (event.code === 'Space') { event.preventDefault(); paused = !paused; }
  });

  const scrub = get<HTMLInputElement>('scrub');
  // Stop short of the closing fade.
  scrub.max = String(lap.duration - 0.4);
  scrub.oninput = () => {
    time = scrub.valueAsNumber;
    cameras.cut = true;
    fading = false;
    curtain.classList.add('open');
  };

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
  function draw(elapsed: number) {
    sampleReplay(lap, time, frame);
    world.updateCar(frame);
    if (rival) {
      sampleReplay(rival, Math.min(time, rival.duration), rivalFrame);
      world.updateGhost(rivalFrame, ghostShown);
      const then = timeAtProgress(rival, frame.values.progress ?? 0);
      if (then !== null) rivalRow.querySelector('dd')!.textContent = signed(time - then);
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
    renderer, world, show, stats: () => ({ ms: slow, ...renderer.info.render, scale }),
    seek(fraction: number) { time = lap.duration * fraction; cameras.cut = true; },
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
    if (!paused && !scrub.matches(':active')) time += elapsed;
    if (time > lap.duration - 0.35 && !fading) {
      fading = true;
      curtain.classList.remove('open');
    }
    if (time >= lap.duration + 0.15) {
      time = 0;
      cameras.cut = true;
      fading = false;
      curtain.classList.add('open');
    }
    draw(paused ? 0 : elapsed);
  });
}

main().catch((error: unknown) => {
  curtain.classList.remove('open');
  curtain.textContent = error instanceof Error ? error.message : String(error);
});
