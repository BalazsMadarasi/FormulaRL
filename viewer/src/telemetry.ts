import type { Replay } from './replay';
import { timeAtProgress } from './replay';

const width = 440, speedHeight = 128, gapHeight = 62, left = 40, right = 10;

interface Trace { progress: number[]; speed: number[]; time: number[] }

function trace(replay: Replay): Trace {
  const out: Trace = { progress: [], speed: [], time: [] };
  for (const { values, time } of replay.samples) {
    if (values.progress === null || values.speed === null) continue;
    out.progress.push(values.progress);
    out.speed.push(values.speed * 3.6);
    out.time.push(time);
  }
  return out;
}

function at(x: number, xs: number[], ys: number[]) {
  let low = 0, high = xs.length - 1;
  if (high < 0 || x > xs[high] + 5) return null;
  while (low + 1 < high) {
    const middle = (low + high) >> 1;
    if (xs[middle] <= x) low = middle; else high = middle;
  }
  const f = xs[high] > xs[low] ? Math.min(1, Math.max(0, (x - xs[low]) / (xs[high] - xs[low]))) : 0;
  return ys[low] + (ys[high] - ys[low]) * f;
}

const signed = (value: number) => `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(2)} s`;

/** Speed of both laps and the time between them, over the distance driven. */
export function telemetryPanel(host: HTMLElement, length: number, seek: (progress: number) => void) {
  host.innerHTML = `
    <div class="legend"><span class="key lap"></span><span class="lap-name"></span>
      <span class="rival-part"><span class="key other"></span><span class="rival-name"></span></span></div>
    <svg viewBox="0 0 ${width} ${speedHeight + gapHeight + 40}" role="img">
      <g class="grid"></g><g class="traces"></g><line class="cursor" y1="6" y2="${speedHeight + gapHeight + 22}"/>
      <line class="hover" y1="6" y2="${speedHeight + gapHeight + 22}" visibility="hidden"/>
    </svg><div class="tip" hidden></div>`;
  const get = <T extends Element>(name: string) => host.querySelector<T>(name)!;
  const chart = get<SVGSVGElement>('svg'), traces = get('.traces'), grid = get('.grid');
  const cursor = get('.cursor'), hover = get('.hover'), tip = get<HTMLElement>('.tip');
  const x = (progress: number) => left + (width - left - right) * progress / length;
  const y = (speed: number) => 6 + speedHeight * (1 - speed / 350);
  let own: Trace, other: Trace | null = null, gaps: number[] = [], reach = 1;
  const middle = speedHeight + 20 + gapHeight / 2;
  const z = (gap: number) => middle - gapHeight / 2 * Math.max(-1, Math.min(1, gap / reach));

  function draw(replay: Replay, rival: Replay | null) {
    own = trace(replay);
    other = rival && trace(rival);
    gaps = own.progress.map((p, i) => {
      const then = rival && timeAtProgress(rival, p);
      return then === null || then === undefined ? NaN : own.time[i] - then;
    });
    const largest = Math.max(0, ...gaps.filter(Number.isFinite).map(Math.abs));
    reach = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 60].find(step => step >= largest) ?? 120;
    const path = (xs: number[], ys: number[], scale: (v: number) => number) => {
      let d = '', pen = 'M';
      for (let i = 0; i < xs.length; i += 2) {
        if (!Number.isFinite(ys[i])) { pen = 'M'; continue; }
        d += `${pen}${x(xs[i]).toFixed(1)} ${scale(ys[i]).toFixed(1)}`;
        pen = 'L';
      }
      return d;
    };
    grid.innerHTML = [0, 100, 200, 300].map(v =>
      `<line x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}"/><text x="${left - 6}" y="${y(v) + 3.5}" text-anchor="end">${v}</text>`).join('')
      + (other ? [-reach, 0, reach].map(v =>
        `<line x1="${left}" x2="${width - right}" y1="${z(v)}" y2="${z(v)}"/><text x="${left - 6}" y="${z(v) + 3.5}" text-anchor="end">${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v)}</text>`).join('') : '')
      + Array.from({ length: Math.floor(length / 1000) + 1 }, (_, i) =>
        `<text x="${x(i * 1000)}" y="${speedHeight + gapHeight + 36}" text-anchor="middle">${i}${i ? '' : ' km'}</text>`).join('')
      + `<text class="title" x="${left + 4}" y="15">Speed, km/h</text>`
      + (other ? `<text class="title" x="${left + 4}" y="${middle - gapHeight / 2 + 10}">Time behind the other lap, s</text>` : '');
    traces.innerHTML = (other ? `<path class="other" d="${path(other.progress, other.speed, y)}"/><path class="gap" d="${path(own.progress, gaps, z)}"/>` : '')
      + `<path class="lap" d="${path(own.progress, own.speed, y)}"/>`;
    get('.lap-name').textContent = replay.name;
    get('.rival-name').textContent = rival?.name ?? '';
    get<HTMLElement>('.rival-part').hidden = !rival;
    chart.setAttribute('aria-label', rival ? `Speed of ${replay.name} and ${rival.name} over the lap, with the time between them`
      : `Speed of ${replay.name} over the lap`);
  }

  const place = (event: PointerEvent) => {
    const box = chart.getBoundingClientRect();
    return Math.max(0, Math.min(length, ((event.clientX - box.left) / box.width * width - left) / (width - left - right) * length));
  };
  chart.addEventListener('pointermove', event => {
    const progress = place(event), a = at(progress, own.progress, own.speed), b = other && at(progress, other.progress, other.speed);
    hover.setAttribute('x1', String(x(progress)));
    hover.setAttribute('x2', String(x(progress)));
    hover.setAttribute('visibility', 'visible');
    const gap = at(progress, own.progress, gaps);
    tip.hidden = false;
    tip.textContent = [`${(progress / 1000).toFixed(2)} km`, a !== null && `${Math.round(a)} km/h`,
      b !== null && `other ${Math.round(b)} km/h`, gap !== null && Number.isFinite(gap) && signed(gap)].filter(Boolean).join('  ·  ');
  });
  chart.addEventListener('pointerleave', () => { tip.hidden = true; hover.setAttribute('visibility', 'hidden'); });
  chart.addEventListener('click', event => seek(place(event)));
  return {
    draw,
    follow(progress: number) {
      cursor.setAttribute('x1', String(x(progress)));
      cursor.setAttribute('x2', String(x(progress)));
    },
  };
}
