import * as T from 'three';
import { vehicle } from './vehicle';
import { canopyMask, outerTerrain, vergesideGrass, woodland } from './landscape';
import type { Replay, ReplayFrame } from './replay';
import {
  asphaltTexture, buildings, forest, horizon, terrainMaterials,
  type Imagery, type Structure, type Vegetation,
} from './scenery';

import { matchesSpa, runoffWeights, spaKerbs } from './spa';
import { circuitPosts, fixtures, tracksideMaterials } from './fixtures';
import { gradeApron, gridNumbers, gridPaint, hairpinBarrier, paddock, pitCoordinates, pitPavement, pitStraight } from './pit';

interface Kerb {
  width?: number;
  first: number;
  last: number;
  side: 'left' | 'right';
}

export interface Manifest {
  version: number;
  origin: number[];
  length: number;
  geometrySha256: string;
  roadRows: number;
  historicalEvidence: boolean;
  terrain: {
    tiles: { offset: number; vertices: number; indices: number }[];
    status: string;
    imagery?: Imagery | null;
    vegetation?: Vegetation | null;
    structures?: Structure[];
    kerbs?: Kerb[];
  };
  replay: { name: string; lapTime: number | null; banked: boolean | null };
}

export const boundaryColors = ['#e5ac5c', '#43dec5', '#80a9fc', '#e5ac5c'];
export const historicalColor = '#e49df5';
const lanes = 7;
const centerLane = 3;
const lowElevation = new T.Color('#5861dd');
const highElevation = new T.Color('#ffb55b');

async function asset(name: string): Promise<Response> {
  const response = await fetch(`${import.meta.env.BASE_URL}data/${name}`);
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error(`Missing viewer asset ${name}. Run python -m scripts.export_spa_viewer from FormulaRL.`);
  }
  return response;
}

function stripIndices(rows: number, stride: number, columns: number[]): number[] {
  const indices: number[] = [];
  for (let row = 0; row < rows - 1; row++) {
    for (const column of columns) {
      const a = row * stride + column;
      const b = a + 1;
      const c = a + stride;
      indices.push(a, b, c, b, c + 1, c);
    }
  }
  return indices;
}

function roadGeometry(data: Float32Array, rows: number): T.BufferGeometry {
  const geometry = new T.BufferGeometry();
  const shared = new T.InterleavedBuffer(data, 6);
  geometry.setAttribute('position', new T.InterleavedBufferAttribute(shared, 3, 0));
  geometry.setAttribute('normal', new T.InterleavedBufferAttribute(shared, 3, 3));
  const uv = new Float32Array(rows * lanes * 2);
  const wear = new Float32Array(rows * lanes);
  for (let i = 0; i < rows * lanes; i++) {
    uv[i * 2] = data[i * 6] / 5;
    uv[i * 2 + 1] = data[i * 6 + 2] / 5;
    const x = data[i * 6], z = data[i * 6 + 2];
    const patch = Math.sin(x * 0.19 + z * 0.07) * Math.sin(z * 0.31 - x * 0.11);
    wear[i] = [1.12, 1.09, 1.06, 0.94, 1.06, 1.09, 1.12][i % lanes] + 0.05 * patch;
  }
  geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
  geometry.setAttribute('wear', new T.BufferAttribute(wear, 1));
  geometry.setIndex(stripIndices(rows, lanes, [0, 1, 2, 3, 4, 5]));
  return geometry;
}

function roadPaint(data: Float32Array, rows: number): T.Mesh {
  const positions = new Float32Array(rows * 4 * 3);
  const normals = new Float32Array(positions.length);
  const colors = new Float32Array(positions.length);
  const color = new T.Color();
  for (let row = 0; row < rows; row++) {
    for (const [stripe, column] of [1, 2, 4, 5].entries()) {
      const start = (row * lanes + column) * 6;
      const dest = (row * 4 + stripe) * 3;
      for (let i = 0; i < 3; i++) {
        normals[dest + i] = data[start + 3 + i];
        positions[dest + i] = data[start + i] + normals[dest + i] * 0.018;
      }
      const wear = 0.84 + 0.16 * (0.5 + 0.5 * Math.sin(row * 2.71 + stripe * 3.13));
      color.set('#e5e3d8').multiplyScalar(wear).toArray(colors, dest);
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new T.BufferAttribute(normals, 3));
  geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
  geometry.setIndex(stripIndices(rows, 4, [0, 2]));
  const mesh = new T.Mesh(geometry, new T.MeshLambertMaterial({ vertexColors: true }));
  mesh.receiveShadow = true;
  return mesh;
}

function kerbs(data: Float32Array, ranges: Kerb[]) {
  const position: number[] = [];
  const colors: number[] = [];
  const red = new T.Color('#b83c30'), yellow = new T.Color('#e3b844');
  const edge = new T.Vector3(), outward = new T.Vector3();
  // Same crossfall and first metre as verges(). Extend the feet below it.
  function crossSection(row: number, column: number, width: number, taper: number) {
    edge.fromArray(data, (row * lanes + column) * 6);
    outward.fromArray(data, (row * lanes + centerLane) * 6).sub(edge).normalize().negate();
    return [[0, -0.035], [0, 0.009], [0.12, 0.035], [0.84, 0.059], [1, 0.012], [1, -0.045]]
      .map(([x, y]) => {
        const point = edge.clone().addScaledVector(outward, width * x * (0.65 + 0.35 * taper));
        point.y += y > 0 ? 0.006 + (y - 0.006) * taper : y;
        return point;
      });
  }
  function cap(section: T.Vector3[], color: T.Color) {
    for (let i = 1; i < section.length - 1; i++) {
      for (const point of [section[0], section[i], section[i + 1]]) {
        position.push(point.x, point.y, point.z);
        colors.push(color.r, color.g, color.b);
      }
    }
  }
  for (const { first, last, side, width = 0.58 } of ranges) {
    const column = side === 'left' ? 0 : lanes - 1;
    let before = crossSection(first, column, width, 0);
    cap(before, yellow);
    let run = 0;
    const bandLength = 2.15;
    for (let row = first; row < last; row++) {
      const taper = T.MathUtils.smoothstep(Math.min(row + 1 - first, last - row - 1), 0, 3);
      const after = crossSection(row + 1, column, width, taper);
      const span = before[0].distanceTo(after[0]);
      let offset = 0;
      while (offset < span - 0.0001) {
        const band = Math.floor((run + offset + 1e-6) / bandLength);
        const end = Math.min(span, (band + 1) * bandLength - run);
        const color = band % 2 ? red : yellow;
        const a = before.map((point, i) => point.clone().lerp(after[i], offset / span));
        const b = before.map((point, i) => point.clone().lerp(after[i], end / span));
        for (let index = 0; index < a.length - 1; index++) {
          const wear = 0.94 + 0.045 * Math.sin(band * 8.73 + first) - (index === 1 ? 0.13 : 0);
          for (const point of [a[index], a[index + 1], b[index], a[index + 1], b[index + 1], b[index]]) {
            position.push(point.x, point.y, point.z);
            colors.push(color.r * wear, color.g * wear, color.b * wear);
          }
        }
        offset = end;
      }
      run += span;
      before = after;
    }
    cap(before, Math.floor((run - 1e-6) / bandLength) % 2 ? red : yellow);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(position, 3));
  geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  const mesh = new T.Mesh(geometry, new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide }));
  mesh.receiveShadow = true;
  return mesh;
}

function evidenceLines(data: Float32Array, codes: Uint8Array, category: string): T.LineSegments {
  const positions: number[] = [];
  const colors: number[] = [];
  const rows = codes.length / 3;
  const color = new T.Color();
  for (let row = 0; row < rows; row++) {
    const [boundary, conflict, historical] = codes.subarray(row * 3, row * 3 + 3);
    const active = category === 'paint' ? boundary === 1 : category === 'interpolated' ? boundary === 2
      : category === 'nominal' ? boundary === 0 || boundary === 3 : historical === 1;
    if (!active) continue;
    const historicalLayer = category === 'history';
    color.set(historicalLayer ? historicalColor : conflict ? '#ff725e' : boundaryColors[boundary]);
    for (const column of historicalLayer ? [centerLane] : [0, lanes - 1]) {
      for (const offset of [0, 1]) {
        const index = ((row + offset) * lanes + column) * 6;
        positions.push(data[index], data[index + 1] + 0.15, data[index + 2]);
        colors.push(color.r, color.g, color.b);
      }
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
  return new T.LineSegments(geometry, new T.LineBasicMaterial({ vertexColors: true }));
}

function roadGroup(data: Float32Array, rows: number, codes: Uint8Array, elevation: [number, number],
                   asphalt: T.MeshStandardMaterial, kerbRanges: Kerb[]) {
  const group = new T.Group();
  const geometry = roadGeometry(data, rows);
  const colors = new Float32Array(rows * lanes * 3);
  const color = new T.Color();
  for (let i = 0; i < rows * lanes; i++) {
    const normalized = (data[i * 6 + 1] - elevation[0]) / (elevation[1] - elevation[0]);
    color.copy(lowElevation).lerp(highElevation, T.MathUtils.clamp(normalized, 0, 1)).toArray(colors, i * 3);
  }
  geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
  const height = new T.MeshLambertMaterial({ vertexColors: true });
  const surface = new T.Mesh<T.BufferGeometry, T.MeshStandardMaterial | T.MeshLambertMaterial>(geometry, asphalt);
  surface.receiveShadow = true;
  const curbMeshes = kerbRanges.length ? kerbs(data, kerbRanges) : null;
  const layers = new Map(
    ['paint', 'interpolated', 'nominal', 'history'].map((key) => [key, evidenceLines(data, codes, key)]),
  );
  group.add(surface, roadPaint(data, rows), ...layers.values());
  if (curbMeshes) group.add(curbMeshes);
  return { data, group, surface, layers, asphalt, height, kerbs: curbMeshes };
}

// Index the actual exported faces once. Tile borders and missing cells make
// sampling by grid offset unreliable. This index is discarded after loading.
function terrainSampler(buffer: ArrayBuffer, tiles: Manifest['terrain']['tiles']) {
  const values = new Float32Array(buffer);
  const cells = new Map<number, number[]>();
  const cell = (x: number) => Math.floor(x / 10);
  const key = (x: number, z: number) => x * 65536 + z;
  for (const tile of tiles) {
    const base = tile.offset / 4;
    const faces = new Uint32Array(buffer, tile.offset + tile.vertices * 24, tile.indices);
    for (let i = 0; i < faces.length; i += 3) {
      const a = base + faces[i] * 6, b = base + faces[i + 1] * 6, c = base + faces[i + 2] * 6;
      const x0 = cell(Math.min(values[a], values[b], values[c]));
      const x1 = cell(Math.max(values[a], values[b], values[c]));
      const z0 = cell(Math.min(values[a + 2], values[b + 2], values[c + 2]));
      const z1 = cell(Math.max(values[a + 2], values[b + 2], values[c + 2]));
      for (let x = x0; x <= x1; x++) {
        for (let z = z0; z <= z1; z++) {
          const id = key(x, z);
          let bucket = cells.get(id);
          if (!bucket) cells.set(id, bucket = []);
          bucket.push(a, b, c);
        }
      }
    }
  }
  return (x: number, z: number) => {
    const faces = cells.get(key(cell(x), cell(z)));
    if (!faces) return;
    for (let i = 0; i < faces.length; i += 3) {
      const a = faces[i], b = faces[i + 1], c = faces[i + 2];
      const dx = x - values[a], dz = z - values[a + 2];
      const bx = values[b] - values[a], bz = values[b + 2] - values[a + 2];
      const cx = values[c] - values[a], cz = values[c + 2] - values[a + 2];
      const det = bx * cz - bz * cx;
      const u = (dx * cz - dz * cx) / det, v = (dz * bx - dx * bz) / det;
      if (u >= -1e-6 && v >= -1e-6 && u + v <= 1.000001) {
        return values[a + 1] * (1 - u - v) + values[b + 1] * u + values[c + 1] * v;
      }
    }
  };
}

const vergeWidths = [0, 1, 2, 4, 6, 8, 10];

// Anchor to the rendered six-metre verge line in each banking mode.
function guardrails(verge: T.BufferGeometry, rows: number, trees: Float32Array | null, structures: Structure[],
                    road: Float32Array, materials?: ReturnType<typeof tracksideMaterials>) {
  const details = materials && fixtures(materials);
  details?.boards(road, verge, rows, vergeWidths.length, vergeWidths.indexOf(4));
  const pos = verge.getAttribute('position');
  const stands = structures.filter(s => s.kind === 'grandstand').flatMap(s => s.sections);
  const positions: number[] = [], colors: number[] = [];
  const steel = new T.Color('#a2acaf'), post = new T.Color('#505956');
  const profile = [[0, 0.19], [0.09, 0.28], [0.02, 0.39], [0.09, 0.48],
    [0.02, 0.59], [0.09, 0.69], [0, 0.79], [-0.06, 0.79]];
  const stride = vergeWidths.length, offset = vergeWidths.indexOf(6);
  function quad(a: T.Vector3, b: T.Vector3, c: T.Vector3, d: T.Vector3, tint: T.Color) {
    for (const p of [a, b, c, b, d, c]) {
      positions.push(p.x, p.y, p.z);
      colors.push(tint.r, tint.g, tint.b);
    }
  }
  for (const side of [0, 1]) {
    const run: T.Vector3[] = [];
    let spectator = false;
    function flush() {
      if (run.length >= 12) {
        if (spectator || run.length >= 38) details?.fence(run);
        if (run.length >= 24 && !spectator) details?.cushion(run, side);
        let previous: T.Vector3[] | undefined;
        for (const [i, p] of run.entries()) {
          const along = run[Math.min(i + 1, run.length - 1)].clone().sub(run[Math.max(0, i - 1)]);
          along.y = 0;
          along.normalize();
          const inward = new T.Vector3(-along.z, 0, along.x).multiplyScalar(side ? -1 : 1);
          const end = Math.min(i, run.length - 1 - i);
          const section = profile.map(([x, y]) => {
            const v = p.clone().addScaledVector(inward, x);
            v.y += y - Math.max(0, 2 - end) * 0.47;
            return v;
          });
          if (previous) {
            for (let j = 1; j < section.length; j++) {
              quad(previous[j - 1], previous[j], section[j - 1], section[j], steel);
            }
          }
          if (end >= 2) {
            const foot = p.clone().addScaledVector(inward, -0.05);
            foot.y -= 0.45;
            const a = foot.clone().addScaledVector(along, -0.075), b = foot.clone().addScaledVector(along, 0.075);
            const up = new T.Vector3(0, 1.21, 0);
            quad(a, b, a.clone().add(up), b.clone().add(up), post);
          }
          previous = section;
        }
      }
      run.length = 0;
      spectator = false;
    }
    for (let row = 0; row < rows; row += 2) {
      const index = (side * rows + row) * stride;
      const p = new T.Vector3().fromBufferAttribute(pos, index + offset);
      const dx = p.x - pos.getX(index), dz = p.z - pos.getZ(index);
      function nearby(x: number, z: number, radius: number) {
        const a = x - p.x, b = z - p.z;
        return a * dx + b * dz > 0 && a * a + b * b < radius * radius;
      }
      const atStand = stands.some(([x, , z]) => nearby(x, z, details ? 58 : 45));
      // Fill the gaps between forest batches along the straights. Leave
      // breaks near pit access, escape roads and the open runoff areas.
      const straight = (row >= 465 && row < 681) || (row >= 968 && row < 1530)
        || (row >= 2250 && row < 2490) || (row >= 2888 && row < 3030)
        || (row >= 3630 && row < 4090) || (row >= 4240 && row < 4520);
      let supported = atStand || Boolean(details && straight);
      if (trees && !supported) {
        let neighbors = 0;
        for (let i = 0; i < trees.length; i += 6) {
          if (nearby(trees[i], trees[i + 2], details ? 30 : 25) && ++neighbors >= 3) {
            supported = true;
            break;
          }
        }
      }
      if (!supported) flush();
      else if (!run.length || p.distanceToSquared(run.at(-1)!) > 1) {
        spectator ||= atStand;
        run.push(p);
      }
    }
    flush();
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  const mesh = new T.Mesh(geometry, new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide }));
  mesh.name = 'Illustrative guardrails';
  if (details) mesh.add(details.finish());
  return mesh;
}

function verges(data: Float32Array, rows: number, sample: ReturnType<typeof terrainSampler>,
                matrix?: Imagery['viewToUv'], weights?: Uint8Array) {
  const widths = vergeWidths;
  const stride = widths.length;
  const count = 2 * rows * stride;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const uv = new Float32Array(count * 2);
  const distances = new Float32Array(count);
  const runoff = new Uint8Array(count * 4);
  const indices: number[] = [];
  const edge = new T.Vector3(), outward = new T.Vector3(), point = new T.Vector3();
  const grass = new T.Color('#596d43');
  for (const [side, column] of [0, lanes - 1].entries()) {
    for (let row = 0; row < rows; row++) {
      edge.fromArray(data, (row * lanes + column) * 6);
      outward.fromArray(data, (row * lanes + centerLane) * 6).sub(edge).normalize().negate();
      const start = (side * rows + row) * stride;
      for (const [j, width] of widths.entries()) {
        const i = start + j;
        point.copy(edge).addScaledVector(outward, width);
        // Keep the first metre on the road's crossfall, then bury the toe
        // below the DTM so adjacent triangles intersect even on steep slopes.
        if (width > 1) {
          const ground = sample(point.x, point.z) ?? edge.y - 1;
          const blend = T.MathUtils.smoothstep(width, 1, 10);
          point.y = T.MathUtils.lerp(point.y, ground, blend) + 0.05 - 0.3 * Math.max(0, width - 8);
        }
        point.toArray(positions, i * 3);
        grass.toArray(colors, i * 3);
        distances[i] = width;
        if (weights) {
          const source = (side * rows + row) * 4;
          for (let k = 0; k < 4; k++) runoff[i * 4 + k] = weights[source + k];
        }
        if (matrix) {
          for (const [axis, [a, b, c]] of matrix.entries()) uv[i * 2 + axis] = a * point.x + b * point.z + c;
        }
        if (row && j) {
          const a = i - stride - 1, b = i - stride, c = i - 1;
          if (side) indices.push(a, b, c, b, i, c);
          else indices.push(a, c, b, b, c, i);
        }
      }
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
  geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
  geometry.setAttribute('edgeDistance', new T.BufferAttribute(distances, 1));
  geometry.setAttribute('runoff', new T.BufferAttribute(runoff, 4, true));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function terrainGroup(buffer: ArrayBuffer | null, manifest: Manifest, photo: T.Texture | null,
                      roads: ReturnType<typeof roadGroup>[], trees: Float32Array | null,
                      relief: ArrayBuffer | null, pits?: Structure) {
  const group = new T.Group();
  const { ground, photographic, scenery, shade } = terrainMaterials(photo, pits ? pitPavement(pits) : undefined);
  const shoulders: T.Mesh[] = [];
  const switchSurface: ((illustrated: boolean) => void)[] = [];
  const result = {
    group, trees, canopyTexture: null as T.Texture | null,
    setCanopyShade(enabled: boolean) {
      shade.value = enabled ? result.canopyTexture : null;
    },
    setScenery(illustrated: boolean) {
      if (scenery.value === illustrated) return;
      for (const apply of switchSurface) apply(illustrated);
      scenery.value = illustrated;
    },
    setImagery(enabled: boolean) {
      const material = enabled && photographic ? photographic : ground;
      for (const mesh of group.children as T.Mesh[]) mesh.material = material;
      for (const mesh of shoulders) mesh.material = material;
    },
    shoulders, scenery, barriers: new T.Group(), operations: new T.Group(), raceWeekend: new T.Group(),
    setVisible(visible: boolean) {
      group.visible = visible;
      for (const mesh of shoulders) mesh.visible = visible;
    },
  };
  if (!buffer) return result;
  const valley = new T.Color('#4c623b');
  const ridge = new T.Color('#69794b');
  const slope = new T.Color('#4b5c42');
  const color = new T.Color();
  const matrix = manifest.terrain.imagery?.viewToUv;
  const weights = matchesSpa(manifest.geometrySha256, manifest.roadRows) ? runoffWeights(manifest.roadRows) : undefined;
  // The spatial index uses XZ only. Sample the untouched heights before grading
  // the visual apron, then reuse the index for the matching illustrated verges.
  const sample = terrainSampler(buffer, manifest.terrain.tiles);
  const originals = new Map<number, Float32Array>();
  const rawShoulders = pits ? roads.map(road => verges(road.data, manifest.roadRows, sample, matrix)) : [];
  if (pits) {
    for (const tile of manifest.terrain.tiles) {
      const vertices = new Float32Array(buffer, tile.offset, tile.vertices * 6);
      const raw = vertices.slice();
      gradeApron(vertices, pits);
      if (vertices.some((v, i) => v !== raw[i])) originals.set(tile.offset, raw);
    }
  }
  if (pits) {
    result.barriers.add(hairpinBarrier(sample));
    paddock(sample, result.barriers, result.operations, result.raceWeekend);
    circuitPosts(result.barriers, roads[0].data, sample);
    const imagery = manifest.terrain.imagery;
    if (trees && photo && imagery) {
      result.trees = woodland(photo, imagery, sample, roads[0].data, trees, result.barriers,
        manifest.terrain.structures ?? []);
      result.canopyTexture = canopyMask(result.trees, imagery);
    }
    if (relief && imagery?.bounds && relief.byteLength === 524296) {
      result.barriers.add(outerTerrain(relief, imagery, sample, manifest.origin[2] + 0.954));
    }
  }
  for (const [i, road] of roads.entries()) {
    const graded = verges(road.data, manifest.roadRows, sample, matrix, weights);
    const mesh = new T.Mesh(graded, ground);
    if (rawShoulders[i]) switchSurface.push(on => { mesh.geometry = on ? graded : rawShoulders[i]; });
    mesh.receiveShadow = true;
    shoulders.push(mesh);
    road.group.add(mesh);
  }
  for (const tile of manifest.terrain.tiles) {
    const data = new Float32Array(buffer, tile.offset, tile.vertices * 6);
    const index = new Uint32Array(buffer, tile.offset + data.byteLength, tile.indices);
    const shared = new T.InterleavedBuffer(data, 6);
    const geometry = new T.BufferGeometry();
    const raw = originals.get(tile.offset);
    if (raw) {
      const graded = data.slice();
      switchSurface.push(on => {
        data.set(on ? graded : raw);
        shared.needsUpdate = true;
        geometry.computeBoundingSphere();
      });
    }
    geometry.setAttribute('position', new T.InterleavedBufferAttribute(shared, 3, 0));
    geometry.setAttribute('normal', new T.InterleavedBufferAttribute(shared, 3, 3));
    geometry.setIndex(new T.BufferAttribute(index, 1));
    const colors = new Float32Array(tile.vertices * 3);
    const uv = matrix ? new Float32Array(tile.vertices * 2) : null;
    for (let i = 0; i < tile.vertices; i++) {
      const x = data[i * 6], z = data[i * 6 + 2];
      const height = (raw ?? data)[i * 6 + 1] + manifest.origin[2];
      const steepness = 1 - (raw ?? data)[i * 6 + 4];
      const patch = Math.sin(x * 0.038 + Math.sin(z * 0.032)) * Math.cos(z * 0.071) * 0.11;
      const grain = Math.sin(x * 0.24 + z * 0.17) * 0.032;
      color.copy(valley).lerp(ridge, T.MathUtils.clamp((height - 350) / 160, 0, 1));
      color.lerp(slope, T.MathUtils.clamp(steepness * 1.5, 0, 0.75))
        .multiplyScalar(1 + patch + grain).toArray(colors, i * 3);
      if (uv && matrix) {
        for (const [row, [a, b, c]] of matrix.entries()) uv[i * 2 + row] = a * x + b * z + c;
      }
    }
    if (uv) geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
    geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
    geometry.setAttribute('edgeDistance', new T.BufferAttribute(new Float32Array(tile.vertices).fill(20), 1));
    geometry.setAttribute('runoff', new T.BufferAttribute(new Uint8Array(tile.vertices * 4), 4, true));
    geometry.computeBoundingSphere();
    const tileMesh = new T.Mesh(geometry, ground);
    // Keep the 12D shadow cost on distant hills. This sphere encloses the
    // local pavement atlas including the pit entry and La Source.
    const bounds = geometry.boundingSphere!;
    tileMesh.receiveShadow = !!pits &&
      bounds.center.distanceToSquared(new T.Vector3(-65, 15, -125)) < (bounds.radius + 380) ** 2;
    group.add(tileMesh);
  }
  return result;
}


export async function loadScene() {
  const manifest: Manifest = await (await asset('manifest.json')).json();
  if (manifest.version !== 1) throw new Error('Unsupported viewer export version. Regenerate the viewer assets.');
  const buffer = async (name: string) => (await asset(name)).arrayBuffer();
  const sceneryWarnings: string[] = [];
  const imagery = manifest.terrain.imagery;
  const vegetation = manifest.terrain.vegetation;
  const [road, banked, evidence, terrain, csv, photo, trees, relief] = await Promise.all([
    buffer('road.bin'), buffer('road-banked.bin'), buffer('evidence.bin'),
    manifest.terrain.tiles.length ? buffer('terrain.bin') : null,
    asset('replay.csv').then((response) => response.text()).catch((error: Error) => error),
    imagery ? new T.TextureLoader().loadAsync(`${import.meta.env.BASE_URL}data/${imagery.file}`).catch(() => {
      sceneryWarnings.push('Aerial imagery unavailable');
      return null;
    }) : null,
    vegetation?.count ? buffer(vegetation.file).catch(() => {
      sceneryWarnings.push('Vegetation asset unavailable');
      return null;
    }) : null,
    imagery?.bounds && matchesSpa(manifest.geometrySha256, manifest.roadRows)
      ? fetch(new URL('../spa-relief.bin', import.meta.url)).then(r => r.ok ? r.arrayBuffer() : null)
        .catch(() => null) : null,
  ]);
  if (photo) photo.colorSpace = T.SRGBColorSpace;
  if (road.byteLength !== manifest.roadRows * lanes * 6 * 4 ||
      banked.byteLength !== road.byteLength || evidence.byteLength !== (manifest.roadRows - 1) * 3) {
    throw new Error('Viewer assets are incomplete. Regenerate the viewer export.');
  }
  const data = new Float32Array(road);
  const codes = new Uint8Array(evidence);
  const centers: T.Vector3[] = [];
  const bounds = new T.Box3();
  for (let row = 0; row < manifest.roadRows; row++) {
    const offset = (row * lanes + centerLane) * 6;
    const point = new T.Vector3().fromArray(data, offset);
    centers.push(point);
    bounds.expandByPoint(point);
  }
  const elevation: [number, number] = [bounds.min.y, bounds.max.y];
  const pits = terrain && matchesSpa(manifest.geometrySha256, manifest.roadRows)
    ? manifest.terrain.structures?.find(s => s.kind === 'pits') : undefined;
  const asphaltMap = asphaltTexture();
  const gridLabels = pits ? gridNumbers() : null;
  const asphalt = new T.MeshStandardMaterial({ color: '#b7b6b3', map: asphaltMap, roughness: 0.86 });
  asphalt.onBeforeCompile = (shader) => {
    shader.uniforms.showGrid = terrainLayer.scenery;
    if (gridLabels) shader.uniforms.gridLabels = { value: gridLabels };
    shader.vertexShader = 'attribute float wear; varying float vWear; varying vec2 straight;\n' + shader.vertexShader
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vWear = wear;
        straight = ${pitCoordinates} * position.xz;`);
    shader.fragmentShader = 'uniform sampler2D gridLabels; uniform bool showGrid; varying vec2 straight; varying float vWear;\n' + shader.fragmentShader
      .replace('#include <roughnessmap_fragment>', `
        #include <roughnessmap_fragment>
        diffuseColor.rgb *= vWear;
        if (showGrid) {
          float grit = sampledDiffuseColor.a - .5;
          vec2 block = straight / vec2(9.3,36.7) + .1;
          float seed = fract(dot(floor(block),vec2(.3247,.8351)));
          vec2 patchUv = fract(block) + vec2(.15,-.29)*(seed-.5);
          vec2 edge = abs(patchUv - .5) - vec2(.108,.083);
          float seam = max(edge.x,edge.y*3.94) + grit*.011 + step(.27,seed);
          float rubber = 1.0 - smoothstep(.947,.977,vWear + grit*.042);
          diffuseColor.rgb *= 1.0 - .086*(1.0-smoothstep(-.003,.003,seam))
            - .17*(1.0-smoothstep(0.,.006,abs(seam))) - .135*rubber;
          roughnessFactor -= .09*rubber;
        }
        ${pits ? gridPaint : ''}
        roughnessFactor += (vWear - 1.0) * 0.35 + (sampledDiffuseColor.a - 0.5) * 0.12;
      `);
  };
  const ranges = matchesSpa(manifest.geometrySha256, manifest.roadRows) ? spaKerbs : manifest.terrain.kerbs ?? [];
  const roads = [roadGroup(data, manifest.roadRows, codes, elevation, asphalt, ranges),
    roadGroup(new Float32Array(banked), manifest.roadRows, codes, elevation, asphalt, ranges)];
  let treeData: Float32Array | null = null;
  if (trees && vegetation) {
    if (trees.byteLength === vegetation.count * 6 * 4) treeData = new Float32Array(trees);
    else sceneryWarnings.push('Vegetation asset incomplete');
  }
  const terrainLayer = terrainGroup(terrain, manifest, photo, roads, treeData, relief, pits);
  const materials = matchesSpa(manifest.geometrySha256, manifest.roadRows) && terrain ? tracksideMaterials() : undefined;
  const rails = terrainLayer.shoulders.map((shoulder, i) => {
    const mesh = guardrails(shoulder.geometry, manifest.roadRows, treeData, manifest.terrain.structures ?? [],
      roads[i].data, materials);
    shoulder.add(mesh);
    return mesh;
  });
  const { operations, raceWeekend } = terrainLayer;
  const activityTime = { value: 0 };
  const windTime = { value: 0 };
  const updateGrass = vergesideGrass(pits ? terrainLayer.shoulders : [], manifest.roadRows, windTime);
  const canopy = forest(terrainLayer.trees, windTime);
  const { group: trackside, updateStands } = buildings(manifest.terrain.structures ?? [], operations, raceWeekend, activityTime);
  trackside.add(operations, raceWeekend);
  if (pits && materials) trackside.add(pitStraight(data, materials, operations), terrainLayer.barriers);
  const car = vehicle();
  car.root.visible = false;
  const scene = new T.Scene();
  const haze = new T.Color('#becdd1');
  scene.background = haze;
  scene.fog = new T.FogExp2(haze, 0.00028);
  const ambient = new T.HemisphereLight('#e1eeff', '#a0987e', 1.32);
  scene.add(ambient);
  const sun = new T.DirectionalLight('#fff1dd', 2.42);
  const sunDirection = new T.Vector3(-0.67, 0.79, 0.35).normalize();
  const sky = horizon(haze, sunDirection);
  for (const root of [trackside, canopy.group]) root.traverse(node => {
    if (!(node instanceof T.Mesh) || node.material.transparent) return;
    if (node instanceof T.InstancedMesh && node.count < 4000) node.castShadow = true;
    if (!node.material.alphaTest) node.receiveShadow = true;
  });
  sun.position.copy(sunDirection).multiplyScalar(160);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -68, right: 68, top: 68, bottom: -68, near: 1, far: 320 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.00012;
  sun.shadow.normalBias = 0.049;
  const trajectory = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({color: '#ffe56a'}));
  const finish = new T.Mesh(new T.RingGeometry(0.75, 1.05, 24),
    new T.MeshBasicMaterial({ color: '#ff795e', side: T.DoubleSide }));
  finish.visible = false;
  scene.add(sun, sun.target, sky, terrainLayer.group, canopy.group, trackside,
    ...roads.map((item) => item.group), car.root, trajectory, finish);

  function setReplay(replay: Replay) {
    const points: number[] = [];
    for (let index = 1; index < replay.samples.length; index++) {
      const a = replay.samples[index - 1].pose?.position;
      const b = replay.samples[index].pose?.position;
      if (a && b) points.push(a.x, a.y + 0.20, a.z, b.x, b.y + 0.20, b.z);
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(points, 3));
    trajectory.geometry.dispose();
    trajectory.geometry = geometry;
    const last = replay.samples.findLast((sample) => sample.pose)?.pose;
    if (last) {
      finish.position.copy(last.position).add(new T.Vector3(0, 0.15, 0));
      finish.quaternion.copy(last.rotation).multiply(new T.Quaternion().setFromAxisAngle(
        new T.Vector3(1, 0, 0), -Math.PI / 2,
      ));
    }
    finish.material.color.set(replay.outcome.endsWith('_complete') ? '#cdeb55' : '#ff795e');
  }

  function updateCar(frame: ReplayFrame) {
    car.root.visible = frame.hasPose;
    car.root.position.copy(frame.position);
    car.root.quaternion.copy(frame.rotation);
    // Illustrative steering ratio for the cockpit control only.
    car.dash(frame.values.speed);
    car.controls.rotation.z = (frame.values.steering ?? 0) * 9;
    for (const { pivot, roll, front } of car.wheels) {
      if (front) pivot.rotation.y = frame.values.steering ?? 0;
      roll.rotation.x = (-frame.distance / 0.35) % (2 * Math.PI);
    }
    sun.target.position.copy(frame.position);
    sun.position.copy(frame.position).addScaledVector(sunDirection, 160);
  }

  return {
    scene, car, ambient, sun, sunDirection, manifest, csv, centers, bounds, elevation, roads, hills: terrainLayer.group, terrainLayer,
    canopy, trackside, operations, raceWeekend, rails, trajectory, finish, sky, photo, asphaltMap, sceneryWarnings, setReplay, updateCar,
    contactShadow: car.contact, activityTime, windTime, updateStands, updateGrass,
  };
}
