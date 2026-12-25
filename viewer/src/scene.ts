import * as T from 'three';
import { buildings, type Imagery, type Structure, type Vegetation } from './buildings';
import { circuitPosts, fixtures, spaFurniture, tracksideMaterials, type Furniture } from './fixtures';
import { forest } from './forest';
import { groundMaterial, trackMaterial } from './ground';
import { canopyMask, outerTerrain, vergesideGrass, woodland } from './landscape';
import { barriers, houses, startMarks, type Barrier, type House } from './mapped';
import { skyDome, sunDirection, texturesReady } from './materials';
import { gradeApron, gridNumbers, gridPaint, hairpinBarrier, paddock, pitPavement, pitStraight } from './pit';
import type { Replay, ReplayFrame } from './replay';
import { matchesSpa, runoffWeights, spaKerbs } from './spa';
import { vehicle, wheelRadius } from './vehicle';

interface Kerb {
  width?: number;
  rise?: number[] | null;
  first: number;
  last: number;
  side: 'left' | 'right';
}

export interface Lap { id: string; file: string; driver: string; lapTime: number | null; banked: boolean | null }

export interface Manifest {
  version: number;
  id: string;
  name: string;
  startRow: number;
  elevationSource: string;
  laps: Lap[];
  origin: number[];
  length: number;
  geometrySha256: string;
  roadRows: number;
  geometrySource: string;
  historicalEvidence: boolean;
  terrain: {
    tiles: { offset: number; vertices: number; indices: number }[];
    status: string;
    imagery?: Imagery | null;
    vegetation?: Vegetation | null;
    structures?: Structure[];
    kerbs?: Kerb[];
    houses?: House[];
    barriers?: Barrier[];
    corners?: { name: string; row: number }[];
    relief?: { file: string; datum: number; inner: number[] };
  };
}

// The Walloon survey of Spa, for terrain exported without its own overview.
const spaRelief = [762870, 625125, 1545, 2480];
const spaCorners = [['La Source', 251], ['Eau Rouge', 735], ['Raidillon', 850], ['Les Combes', 1650], ['Bruxelles', 2040],
  ['Pouhon', 2640], ['Fagnes', 3120], ['Stavelot', 3400], ['Blanchimont', 4300], ['Bus Stop', 4600]] as const;

const lanes = 7;
const centerLane = 3;
export async function asset(name: string): Promise<Response> {
  const response = await fetch(`${import.meta.env.BASE_URL}data/${name}`);
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error(`Missing viewer asset ${name}. Run python -m scripts.export_viewer from FormulaRL.`);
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
  const lateral = new Float32Array(rows * lanes);
  const point = new T.Vector3(), center = new T.Vector3();
  for (let i = 0; i < rows * lanes; i++) {
    const row = Math.floor(i / lanes), lane = i % lanes;
    center.fromArray(data, (row * lanes + centerLane) * 6);
    lateral[i] = Math.sign(lane - centerLane) * point.fromArray(data, i * 6).distanceTo(center);
  }
  geometry.setAttribute('lateral', new T.BufferAttribute(lateral, 1));
  geometry.setAttribute('line', new T.BufferAttribute(new Float32Array(rows * lanes), 1));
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
      color.set('#d6d5cd').multiplyScalar(wear).toArray(colors, dest);
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new T.BufferAttribute(normals, 3));
  geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
  geometry.setIndex(stripIndices(rows, 4, [0, 2]));
  const mesh = new T.Mesh(geometry, new T.MeshStandardMaterial({ vertexColors: true }));
  mesh.receiveShadow = true;
  return mesh;
}

function kerbs(data: Float32Array, ranges: Kerb[], second = '#e3b844') {
  const position: number[] = [];
  const colors: number[] = [];
  const red = new T.Color('#b83c30'), yellow = new T.Color(second);
  const edge = new T.Vector3(), outward = new T.Vector3();
  // Same crossfall and first metre as verges(). Extend the feet below it.
  function crossSection(row: number, column: number, width: number, taper: number, rise?: number[] | null) {
    edge.fromArray(data, (row * lanes + column) * 6);
    outward.fromArray(data, (row * lanes + centerLane) * 6).sub(edge).normalize().negate();
    // Measured heights above the extended road, every 0.25 m from its edge.
    const height = (x: number) => {
      const at = Math.min(width * x / 0.25, rise!.length - 1.001), i = Math.floor(at);
      return Math.max(0.009, rise![i] + (rise![i + 1] - rise![i]) * (at - i) + 0.009);
    };
    const profile = rise
      ? [[0, -0.035], ...[0, 0.25, 0.5, 0.75, 1].map(x => [x, height(x)]), [1, -0.045]]
      : [[0, -0.035], [0, 0.009], [0.12, 0.035], [0.84, 0.059], [1, 0.012], [1, -0.045]];
    return profile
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
  for (const { first, last, side, width = 0.58, rise } of ranges) {
    const column = side === 'left' ? 0 : lanes - 1;
    let before = crossSection(first, column, width, 0, rise);
    cap(before, yellow);
    let run = 0;
    const bandLength = 2.15;
    for (let row = first; row < last; row++) {
      const taper = T.MathUtils.smoothstep(Math.min(row + 1 - first, last - row - 1), 0, 3);
      const after = crossSection(row + 1, column, width, taper, rise);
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
  const mesh = new T.Mesh(geometry, new T.MeshStandardMaterial({ vertexColors: true, side: T.DoubleSide }));
  mesh.receiveShadow = true;
  return mesh;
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

// Steel rail with posts along runs of points. ``inward`` is the side facing the road.
function steelRails() {
  const positions: number[] = [], colors: number[] = [];
  const steel = new T.Color('#a2acaf'), post = new T.Color('#505956');
  const profile = [[0, 0.19], [0.09, 0.28], [0.02, 0.39], [0.09, 0.48],
    [0.02, 0.59], [0.09, 0.69], [0, 0.79], [-0.06, 0.79]];
  function quad(a: T.Vector3, b: T.Vector3, c: T.Vector3, d: T.Vector3, tint: T.Color) {
    for (const p of [a, b, c, b, d, c]) {
      positions.push(p.x, p.y, p.z);
      colors.push(tint.r, tint.g, tint.b);
    }
  }
  function add(run: T.Vector3[], inwards: number) {
    let previous: T.Vector3[] | undefined;
    for (const [i, p] of run.entries()) {
      const along = run[Math.min(i + 1, run.length - 1)].clone().sub(run[Math.max(0, i - 1)]);
      along.y = 0;
      along.normalize();
      const inward = new T.Vector3(-along.z, 0, along.x).multiplyScalar(inwards);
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
  function finish() {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    geometry.computeVertexNormals();
    return new T.Mesh(geometry, new T.MeshStandardMaterial({ vertexColors: true, side: T.DoubleSide }));
  }
  return { add, finish };
}

// Anchor to the rendered six-metre verge line.
function guardrails(verge: T.BufferGeometry, rows: number, trees: Float32Array | null, structures: Structure[],
                    road: Float32Array, materials?: ReturnType<typeof tracksideMaterials>) {
  const details = materials && fixtures(materials);
  details?.boards(road, verge, rows, vergeWidths.length, vergeWidths.indexOf(4));
  const pos = verge.getAttribute('position');
  const stands = structures.filter(s => s.kind === 'grandstand').flatMap(s => s.sections);
  const rails = steelRails();
  const stride = vergeWidths.length, offset = vergeWidths.indexOf(6);
  for (const side of [0, 1]) {
    const run: T.Vector3[] = [];
    let spectator = false;
    function flush() {
      if (run.length >= 12) {
        if (spectator || run.length >= 38) details?.fence(run);
        if (run.length >= 24 && !spectator) details?.cushion(run, side);
        rails.add(run, side ? -1 : 1);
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
  const mesh = rails.finish();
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
  const uv = new Float32Array(count * 2);
  const distances = new Float32Array(count);
  const runoff = new Uint8Array(count * 4);
  const indices: number[] = [];
  const edge = new T.Vector3(), outward = new T.Vector3(), point = new T.Vector3();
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
  geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
  geometry.setAttribute('edgeDistance', new T.BufferAttribute(distances, 1));
  geometry.setAttribute('runoff', new T.BufferAttribute(runoff, 4, true));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function terrain(buffer: ArrayBuffer, manifest: Manifest, photo: T.Texture | null, road: Float32Array,
                 trees: Float32Array | null, relief: ArrayBuffer | null, furniture: Furniture, pits?: Structure) {
  const group = new T.Group(), props = new T.Group(), operations = new T.Group(), raceWeekend = new T.Group();
  const imagery = manifest.terrain.imagery, matrix = imagery?.viewToUv;
  const weights = matchesSpa(manifest.geometrySha256, manifest.roadRows) ? runoffWeights(manifest.roadRows) : undefined;
  // The spatial index uses XZ only, so it stays valid while the apron is graded.
  const sample = terrainSampler(buffer, manifest.terrain.tiles);
  let planted = trees, distant: Float32Array | null = null, canopy: T.Texture | null = null;
  const { cover } = imagery ?? {};
  if (cover && imagery && trees) canopy = canopyMask(trees, imagery);
  if (relief && imagery?.bounds && relief.byteLength === 524296 && (pits || cover)) {
    const { datum = manifest.origin[2] + 0.954, inner = spaRelief } = manifest.terrain.relief ?? {};
    const outer = outerTerrain(relief, imagery, sample, datum, inner, Boolean(pits));
    group.add(outer.mesh);
    distant = outer.trees;
  }
  if (cover) circuitPosts(props, road, sample, furniture);
  if (pits) {
    for (const tile of manifest.terrain.tiles) gradeApron(new Float32Array(buffer, tile.offset, tile.vertices * 6), pits);
    props.add(hairpinBarrier(sample));
    paddock(sample, props, operations, raceWeekend);
    circuitPosts(props, road, sample);
    if (trees && photo && imagery) {
      planted = woodland(photo, imagery, sample, road, trees, props, manifest.terrain.structures ?? []);
      canopy = canopyMask(planted, imagery);
    }
  }
  const material = groundMaterial(photo, canopy, pits ? pitPavement(pits) : undefined, cover);
  const shoulder = new T.Mesh(verges(road, manifest.roadRows, sample, matrix, weights), material);
  shoulder.receiveShadow = true;
  for (const tile of manifest.terrain.tiles) {
    const data = new Float32Array(buffer, tile.offset, tile.vertices * 6);
    const shared = new T.InterleavedBuffer(data, 6);
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.InterleavedBufferAttribute(shared, 3, 0));
    geometry.setAttribute('normal', new T.InterleavedBufferAttribute(shared, 3, 3));
    geometry.setIndex(new T.BufferAttribute(new Uint32Array(buffer, tile.offset + data.byteLength, tile.indices), 1));
    const uv = new Float32Array(tile.vertices * 2);
    if (matrix) for (let i = 0; i < tile.vertices; i++) {
      for (const [row, [a, b, c]] of matrix.entries()) uv[i * 2 + row] = a * data[i * 6] + b * data[i * 6 + 2] + c;
    }
    geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
    geometry.setAttribute('edgeDistance', new T.BufferAttribute(new Float32Array(tile.vertices).fill(20), 1));
    geometry.setAttribute('runoff', new T.BufferAttribute(new Uint8Array(tile.vertices * 4), 4, true));
    const mesh = new T.Mesh(geometry, material);
    mesh.receiveShadow = true;
    group.add(mesh);
  }
  return { group, props, operations, raceWeekend, shoulder, planted, distant };
}

// Ground cover under a point, read once from the exported map.
function coverReader(photo: T.Texture, imagery: Imagery) {
  const { width, height } = photo.image as HTMLImageElement;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  context.drawImage(photo.image as HTMLImageElement, 0, 0);
  const { data } = context.getImageData(0, 0, width, height);
  const [[a, b, c], [d, e, f]] = imagery.viewToUv;
  /** Whether anything but turf or fields covers the ground here. */
  return (x: number, z: number) => {
    const i = Math.floor((a * x + b * z + c) * width), j = Math.floor((1 - d * x - e * z - f) * height);
    if (i < 0 || j < 0 || i >= width || j >= height) return true;
    const k = (j * width + i) * 4;
    return data[k] > 90 || data[k + 1] > 90 || data[k + 3] < 200;
  };
}

export async function loadScene(id: string) {
  const own = (name: string) => asset(`${id}/${name}`);
  const manifest: Manifest = await (await own('manifest.json')).json();
  if (manifest.version !== 2) throw new Error('Unsupported viewer export version. Regenerate the viewer assets.');
  const buffer = async (name: string) => (await own(name)).arrayBuffer();
  const { imagery, vegetation, structures = [] } = manifest.terrain;
  const isSpa = matchesSpa(manifest.geometrySha256, manifest.roadRows);
  const [road, ground, photo, trees, relief] = await Promise.all([
    buffer(manifest.laps[0]?.banked ? 'road-banked.bin' : 'road.bin'),
    manifest.terrain.tiles.length ? buffer('terrain.bin') : null,
    imagery ? new T.TextureLoader().loadAsync(`${import.meta.env.BASE_URL}data/${id}/${imagery.file}`) : null,
    vegetation?.count ? buffer(vegetation.file) : null,
    manifest.terrain.relief ? buffer(manifest.terrain.relief.file) : imagery?.bounds && isSpa ? fetch(new URL('../spa-relief.bin', import.meta.url)).then(r => r.arrayBuffer()) : null,
  ]);
  if (photo) {
    photo.anisotropy = 8;
    if (imagery?.cover) photo.premultiplyAlpha = false;
    else photo.colorSpace = T.SRGBColorSpace;
  }
  if (road.byteLength !== manifest.roadRows * lanes * 6 * 4) {
    throw new Error('Viewer assets are incomplete. Regenerate the viewer export.');
  }
  const data = new Float32Array(road);
  const centers: T.Vector3[] = [];
  const bounds = new T.Box3();
  for (let row = 0; row < manifest.roadRows; row++) {
    const point = new T.Vector3().fromArray(data, (row * lanes + centerLane) * 6);
    centers.push(point);
    bounds.expandByPoint(point);
  }
  const elevation: [number, number] = [bounds.min.y, bounds.max.y];
  const pits = ground && isSpa ? structures.find(s => s.kind === 'pits') : undefined;
  const corners = isSpa ? spaCorners.map(([name, row]) => ({ name, row })) : manifest.terrain.corners ?? [];
  const covered = photo && imagery?.cover ? coverReader(photo, imagery) : null;
  const spacing = manifest.length / (manifest.roadRows - 1);
  const furniture: Furniture = isSpa ? spaFurniture : {
    bridges: [manifest.startRow],
    posts: Array.from({ length: Math.floor(manifest.length / 260) }, (_, i) => Math.round((i + 0.5) * 260 / spacing)),
    title: manifest.name.toUpperCase(),
  };
  const windTime = { value: 0 };
  const scene = new T.Scene();
  const haze = new T.Color(0.47, 0.53, 0.6);
  scene.fog = new T.FogExp2(haze, 0.00017);

  const surface = new T.Mesh(roadGeometry(data, manifest.roadRows),
    trackMaterial(pits ? gridPaint : '', pits ? gridNumbers() : null));
  surface.receiveShadow = true;
  scene.add(surface, roadPaint(data, manifest.roadRows));
  if (!pits) scene.add(startMarks(data, manifest.roadRows, manifest.startRow));
  // Kerbs with a width were measured. Earlier tracks use illustrative ones.
  const measured = manifest.terrain.kerbs?.filter(kerb => kerb.width) ?? [];
  const ranges = measured.length ? measured : isSpa ? spaKerbs : manifest.terrain.kerbs ?? [];
  if (ranges.length) scene.add(kerbs(data, ranges, isSpa ? undefined : '#dcdbd4'));

  let updateGrass = (_: T.Vector3) => {}, updateStands = (_: T.Vector3) => {};
  if (ground) {
    const treeData = trees ? new Float32Array(trees) : null;
    const land = terrain(ground, manifest, photo, data, treeData, relief, furniture, pits);
    if (!covered) land.shoulder.add(guardrails(land.shoulder.geometry, manifest.roadRows, treeData, structures, data,
      pits ? tracksideMaterials() : undefined));
    const trackside = buildings(structures, land.operations, land.raceWeekend, windTime, manifest.name,
      isSpa ? ['La Source', 'Raidillon', 'Blanchimont'] : corners.slice(0, 3).map(corner => corner.name));
    if (manifest.terrain.houses?.length) trackside.group.add(houses(manifest.terrain.houses));
    if (manifest.terrain.barriers?.length) {
      const rails = steelRails();
      trackside.group.add(barriers(manifest.terrain.barriers, centers, rails.add), rails.finish());
    }
    trackside.group.add(land.operations, land.raceWeekend, land.props);
    if (pits) {
      trackside.group.add(pitStraight(data, tracksideMaterials(), land.operations));
      updateGrass = vergesideGrass(land.shoulder, manifest.roadRows, windTime,
        row => row < 440 || row > manifest.roadRows - 240);
    } else if (covered) {
      updateGrass = vergesideGrass(land.shoulder, manifest.roadRows, windTime, (_, x, z) => covered(x, z));
    }
    updateStands = trackside.updateStands;
    trackside.group.traverse(node => {
      if (!(node instanceof T.Mesh) || node.material.transparent) return;
      node.castShadow = !(node instanceof T.InstancedMesh) || node.count < 4000;
      node.receiveShadow = true;
    });
    land.shoulder.traverse(node => {
      if (node instanceof T.Mesh && !node.material.transparent) node.receiveShadow = true;
    });
    scene.add(land.group, land.shoulder, trackside.group);
    if (land.planted) scene.add(forest(land.planted, 156, windTime));
    if (land.distant) scene.add(forest(land.distant, 420, windTime));
  }
  const car = vehicle();
  const sky = skyDome();
  sky.frustumCulled = false;
  sky.renderOrder = -10;
  scene.add(car.root, sky);
  const ghost = vehicle();
  const veil = new T.MeshStandardMaterial({ color: '#7fd0ff', emissive: '#1f6f9f', transparent: true, roughness: 0.4 });
  ghost.root.traverse(node => {
    if (!(node instanceof T.Mesh)) return;
    // Hide its contact shadow. A ghost has none.
    if (node.material.transparent) node.visible = false;
    node.material = veil;
    node.castShadow = node.receiveShadow = false;
  });
  ghost.root.visible = false;
  scene.add(ghost.root);
  await texturesReady();

  // Lay rubber where the car actually drives.
  function layRubber(replay: Replay) {
    const line = surface.geometry.getAttribute('line') as T.BufferAttribute;
    const offsets = new Float32Array(centers.length);
    const right = new T.Vector3(), delta = new T.Vector3(), n = centers.length;
    const poses = replay.samples.flatMap(sample => sample.pose ? [sample.pose.position] : []);
    let row = centers.reduce((best, p, i) => p.distanceToSquared(poses[0]) < centers[best].distanceToSquared(poses[0]) ? i : best, 0);
    for (const position of poses) {
      while (centers[(row + 1) % n].distanceToSquared(position) < centers[row].distanceToSquared(position)) row = (row + 1) % n;
      right.fromArray(data, (row * lanes + 6) * 6).sub(delta.fromArray(data, row * lanes * 6)).normalize();
      offsets[row] = delta.subVectors(position, centers[row]).dot(right);
    }
    for (let i = 1; i < 2 * n; i++) offsets[i % n] ||= offsets[(i - 1) % n];
    for (let i = 0; i < n; i++) {
      let mean = 0;
      for (let j = -6; j <= 6; j++) mean += offsets[(i + j + n) % n] / 13;
      for (let lane = 0; lane < lanes; lane++) line.setX(i * lanes + lane, mean);
    }
    line.needsUpdate = true;
  }

  function pose(car: ReturnType<typeof vehicle>, frame: ReplayFrame) {
    car.root.position.copy(frame.position);
    car.root.quaternion.copy(frame.rotation);
    // Illustrative steering ratio for the cockpit control only.
    car.dash(frame.values.speed);
    car.controls.rotation.z = (frame.values.steering ?? 0) * 9;
    car.drs.rotation.x = 0.6 * (frame.values.drs ?? 0);
    for (const { pivot, roll, front } of car.wheels) {
      if (front) pivot.rotation.y = frame.values.steering ?? 0;
      roll.rotation.x = (-frame.distance / wheelRadius) % (2 * Math.PI);
    }
  }

  const updateCar = (frame: ReplayFrame) => pose(car, frame);
  function updateGhost(frame: ReplayFrame, shown: boolean) {
    // Two cars in the same place would flicker, so it appears once they part.
    veil.opacity = 0.5 * T.MathUtils.smoothstep(frame.position.distanceTo(car.root.position), 2.5, 7);
    ghost.root.visible = shown && veil.opacity > 0.01;
    if (ghost.root.visible) pose(ghost, frame);
  }

  return { scene, car, sky, sunDirection, manifest, corners, centers, elevation, windTime, bridges: furniture.bridges, layRubber, updateCar, updateGhost, updateGrass, updateStands };
}
