import * as T from 'three';
import { fixtures, tracksideMaterials } from './fixtures';

// Scenery that the export placed from OpenStreetMap, for circuits without a survey.
export interface House { ring: [number, number][]; base: number; height: number; house: boolean }
export interface Barrier { kind: 'fence' | 'rail'; points: [number, number, number][] }

const lanes = 7;

export function houses(items: House[]) {
  const positions: number[] = [], colors: number[] = [];
  const walls = ['#b9b4a8', '#8f9698', '#c9c6bd', '#7c8487', '#a59f93'], bricks = ['#8a5f4c', '#9a7358', '#b8a88f'];
  const roofs = ['#6f7577', '#8b8f8e', '#5c6264'], tiles = ['#5d4038', '#4c4a4a', '#6d4a3c'];
  const tint = new T.Color();
  function face(points: number[][], color: string, shade = 1) {
    tint.set(color).multiplyScalar(shade);
    for (let i = 1; i < points.length - 1; i++) for (const p of [points[0], points[i], points[i + 1]]) {
      positions.push(p[0], p[1], p[2]);
      colors.push(tint.r, tint.g, tint.b);
    }
  }
  for (const [index, { ring, base, height, house }] of items.entries()) {
    const contour = ring.map(([x, z]) => new T.Vector2(x, z));
    // Clockwise in x and z faces outwards.
    if (T.ShapeUtils.area(contour) > 0) contour.reverse();
    const n = contour.length, top = base + height, low = base - 1;
    const wall = (house ? bricks : walls)[index % (house ? 3 : 5)], roof = (house ? tiles : roofs)[index % 3];
    for (const [i, a] of contour.entries()) {
      const b = contour[(i + 1) % n];
      face([[a.x, low, a.y], [a.x, top, a.y], [b.x, top, b.y], [b.x, low, b.y]], wall);
      // A band of windows for each storey of the larger buildings.
      const d = b.clone().sub(a), length = d.length();
      if (house || height < 5 || length < 9) continue;
      const out = new T.Vector2(d.y, -d.x).multiplyScalar(0.05 / length);
      const p = a.clone().addScaledVector(d, 1 / length).add(out), q = b.clone().addScaledVector(d, -1 / length).add(out);
      for (let y = base + 1.4; y + 1.3 < top; y += 3.4) {
        face([[p.x, y, p.y], [p.x, y + 1.25, p.y], [q.x, y + 1.25, q.y], [q.x, y, q.y]], '#1d2830');
      }
    }
    if (house && n === 4) {
      const long = contour[0].distanceTo(contour[1]) > contour[1].distanceTo(contour[2]) ? 0 : 1;
      const [a, b, c, d] = [0, 1, 2, 3].map(i => contour[(i + long) % 4]);
      const ridge = top + 0.38 * b.distanceTo(c);
      const p = d.clone().add(a).multiplyScalar(0.5), q = b.clone().add(c).multiplyScalar(0.5);
      face([[a.x, top, a.y], [p.x, ridge, p.y], [q.x, ridge, q.y], [b.x, top, b.y]], roof);
      face([[c.x, top, c.y], [q.x, ridge, q.y], [p.x, ridge, p.y], [d.x, top, d.y]], roof, 0.9);
      face([[b.x, top, b.y], [q.x, ridge, q.y], [c.x, top, c.y]], wall);
      face([[d.x, top, d.y], [p.x, ridge, p.y], [a.x, top, a.y]], wall);
    } else {
      for (const [a, b, c] of T.ShapeUtils.triangulateShape(contour, [])) {
        face([a, b, c].map(i => [contour[i].x, top, contour[i].y]), roof);
      }
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  const material = new T.MeshStandardMaterial({ vertexColors: true, side: T.DoubleSide });
  const mesh = new T.Mesh(geometry, material);
  mesh.name = 'Mapped buildings';
  return mesh;
}

export function barriers(items: Barrier[], centers: T.Vector3[],
                         rail: (run: T.Vector3[], inward: number) => void) {
  const details = fixtures(tracksideMaterials());
  const along = new T.Vector3(), towards = new T.Vector3();
  for (const { kind, points } of items) {
    const run = points.map(p => new T.Vector3(...p));
    if (kind === 'fence') {
      details.fence(run);
      continue;
    }
    const middle = run[run.length >> 1];
    let nearest = centers[0];
    for (const center of centers) if (center.distanceToSquared(middle) < nearest.distanceToSquared(middle)) nearest = center;
    along.subVectors(run[(run.length >> 1) + 1] ?? middle, run[(run.length >> 1) - 1]);
    towards.subVectors(nearest, middle);
    rail(run, -along.z * towards.x + along.x * towards.z > 0 ? 1 : -1);
  }
  return details.finish();
}

/** The start line and twenty grid boxes behind it. Their places are illustrative. */
export function startMarks(road: Float32Array, rows: number, start: number) {
  const positions: number[] = [], normals: number[] = [];
  const count = rows - 1, wrap = (row: number) => ((row % count) + count) % count;
  const at = (row: number, lane: number) => new T.Vector3().fromArray(road, (wrap(row) * lanes + lane) * 6);
  // Metres along from a row and to the right of the centre line.
  function bar(row: number, from: number, to: number, x0: number, x1: number) {
    const center = at(row, 3), ahead = at(row + 1, 3).sub(center).normalize();
    const right = at(row, 6).sub(at(row, 0)).normalize(), up = new T.Vector3().crossVectors(right, ahead);
    const point = (y: number, x: number) => center.clone().addScaledVector(ahead, y).addScaledVector(right, x).addScaledVector(up, 0.022);
    const [a, b, c, d] = [point(from, x0), point(to, x0), point(from, x1), point(to, x1)];
    for (const p of [a, c, b, b, c, d]) {
      positions.push(p.x, p.y, p.z);
      normals.push(up.x, up.y, up.z);
    }
  }
  const left = -at(start, 0).distanceTo(at(start, 3)), right = at(start, 6).distanceTo(at(start, 3));
  bar(start, 0, 0.5, left, right);
  const spacing = at(start, 3).distanceTo(at(start + 1, 3)), side = Math.min(-left, right) * 0.48;
  for (let slot = 0; slot < 20; slot++) {
    const row = start - Math.round((8 + 8 * slot) / spacing), x = slot % 2 ? side : -side;
    bar(row, 0, 0.2, x - 1.25, x + 1.25);
    for (const edge of [-1.25, 1.13]) bar(row, -1.1, 0, x + edge, x + edge + 0.12);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new T.Float32BufferAttribute(normals, 3));
  const mesh = new T.Mesh(geometry, new T.MeshStandardMaterial({ color: '#d6d5cd', side: T.DoubleSide }));
  mesh.receiveShadow = true;
  return mesh;
}
