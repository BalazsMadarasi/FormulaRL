import type { Vector3 } from 'three';

const svg = <K extends keyof SVGElementTagNameMap>(name: K, attributes: Record<string, string | number> = {}) => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  return node;
};

/** Plan view of the circuit, north up, with the cars on it. */
export function circuitMap(host: HTMLElement, centers: Vector3[], start: number, corners: { name: string; row: number }[]) {
  const xs = centers.map(p => p.x), zs = centers.map(p => p.z);
  const left = Math.min(...xs), top = Math.min(...zs), wide = Math.max(...xs) - left, high = Math.max(...zs) - top;
  const unit = Math.max(wide, high) / 200, pad = 9 * unit;
  const root = svg('svg', { viewBox: `${left - pad} ${top - pad} ${wide + 2 * pad} ${high + 2 * pad}`, 'aria-hidden': 'true' });
  const line = `M${centers.filter((_, i) => i % 4 === 0).map(p => `${p.x.toFixed(1)} ${p.z.toFixed(1)}`).join('L')}Z`;
  root.append(svg('path', { d: line, class: 'edge', 'stroke-width': 5.4 * unit }), svg('path', { d: line, class: 'road', 'stroke-width': 2.8 * unit }));
  const a = centers[start], b = centers[(start + 2) % centers.length], length = Math.hypot(b.x - a.x, b.z - a.z);
  const nx = -(b.z - a.z) / length * 6 * unit, nz = (b.x - a.x) / length * 6 * unit;
  root.append(svg('line', { x1: a.x - nx, y1: a.z - nz, x2: a.x + nx, y2: a.z + nz, class: 'start', 'stroke-width': 1.8 * unit }));
  const rival = svg('circle', { r: 4.2 * unit, class: 'rival', 'stroke-width': 1.4 * unit });
  const car = svg('circle', { r: 5 * unit, class: 'car', 'stroke-width': 1.6 * unit });
  root.append(rival, car);
  const label = document.createElement('p');
  host.replaceChildren(root, label);
  const ordered = [...corners].sort((p, q) => p.row - q.row);
  const n = centers.length;
  let row = 0;
  return (position: Vector3, ghost: Vector3 | null) => {
    car.setAttribute('cx', String(position.x));
    car.setAttribute('cy', String(position.z));
    rival.style.display = ghost ? '' : 'none';
    if (ghost) {
      rival.setAttribute('cx', String(ghost.x));
      rival.setAttribute('cy', String(ghost.z));
    }
    // Walk from the last place, and search everywhere after a jump.
    if (centers[row].distanceToSquared(position) > 2500) row = centers.reduce((best, p, i) =>
      p.distanceToSquared(position) < centers[best].distanceToSquared(position) ? i : best, 0);
    while (centers[(row + 1) % n].distanceToSquared(position) < centers[row].distanceToSquared(position)) row = (row + 1) % n;
    const near = ordered.find(corner => Math.min((corner.row - row + n) % n, (row - corner.row + n) % n) < 110);
    label.textContent = near?.name ?? '';
  };
}
