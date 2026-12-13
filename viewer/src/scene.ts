import * as T from 'three';
import type { Replay, ReplayFrame } from './replay';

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
  geometry.setIndex(stripIndices(rows, lanes, [0, 1, 2, 3, 4, 5]));
  return geometry;
}

function roadPaint(data: Float32Array, rows: number): T.Mesh {
  const positions = new Float32Array(rows * 4 * 3);
  for (let row = 0; row < rows; row++) {
    for (const [stripe, column] of [1, 2, 4, 5].entries()) {
      const start = (row * lanes + column) * 6;
      const dest = (row * 4 + stripe) * 3;
      for (let i = 0; i < 3; i++) positions[dest + i] = data[start + i] + data[start + 3 + i] * 0.02;
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.BufferAttribute(positions, 3));
  geometry.setIndex(stripIndices(rows, 4, [0, 2]));
  return new T.Mesh(geometry, new T.MeshBasicMaterial({ color: '#edf2e8' }));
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

function roadGroup(data: Float32Array, rows: number, codes: Uint8Array, elevation: [number, number]) {
  const group = new T.Group();
  const geometry = roadGeometry(data, rows);
  const colors = new Float32Array(rows * lanes * 3);
  const color = new T.Color();
  for (let i = 0; i < rows * lanes; i++) {
    const normalized = (data[i * 6 + 1] - elevation[0]) / (elevation[1] - elevation[0]);
    color.copy(lowElevation).lerp(highElevation, T.MathUtils.clamp(normalized, 0, 1)).toArray(colors, i * 3);
  }
  geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
  const asphalt = new T.MeshLambertMaterial({ color: '#303439' });
  const height = new T.MeshLambertMaterial({ vertexColors: true });
  const surface = new T.Mesh(geometry, asphalt);
  const layers = new Map(
    ['paint', 'interpolated', 'nominal', 'history'].map((key) => [key, evidenceLines(data, codes, key)]),
  );
  group.add(surface, roadPaint(data, rows), ...layers.values());
  return { group, surface, layers, asphalt, height };
}

function terrainGroup(buffer: ArrayBuffer | null, manifest: Manifest): T.Group {
  const group = new T.Group();
  if (!buffer) return group;
  const material = new T.MeshLambertMaterial({ vertexColors: true });
  const valley = new T.Color('#425a3d');
  const ridge = new T.Color('#839063');
  const slope = new T.Color('#61725a');
  const color = new T.Color();
  for (const tile of manifest.terrain.tiles) {
    const data = new Float32Array(buffer, tile.offset, tile.vertices * 6);
    const index = new Uint32Array(buffer, tile.offset + data.byteLength, tile.indices);
    const shared = new T.InterleavedBuffer(data, 6);
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.InterleavedBufferAttribute(shared, 3, 0));
    geometry.setAttribute('normal', new T.InterleavedBufferAttribute(shared, 3, 3));
    geometry.setIndex(new T.BufferAttribute(index, 1));
    const colors = new Float32Array(tile.vertices * 3);
    for (let i = 0; i < tile.vertices; i++) {
      const height = data[i * 6 + 1] + manifest.origin[2];
      const steepness = 1 - data[i * 6 + 4];
      color.copy(valley).lerp(ridge, T.MathUtils.clamp((height - 350) / 160, 0, 1));
      color.lerp(slope, T.MathUtils.clamp(steepness * 1.5, 0, 0.75)).toArray(colors, i * 3);
    }
    geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
    geometry.computeBoundingSphere();
    group.add(new T.Mesh(geometry, material));
  }
  return group;
}

function vehicle() {
  const root = new T.Group();
  const shell = new T.Group();
  root.add(shell);
  const green = new T.MeshLambertMaterial({ color: '#cdeb55' });
  const dark = new T.MeshLambertMaterial({ color: '#131b21' });
  const rubber = new T.MeshLambertMaterial({ color: '#1d2022' });
  const alloy = new T.MeshLambertMaterial({ color: '#798589' });
  const red = new T.MeshBasicMaterial({ color: '#f94445' });
  const cube = new T.BoxGeometry(1, 1, 1);
  const oval = new T.SphereGeometry(1, 16, 8);
  const axle = new T.CylinderGeometry(0.35, 0.35, 0.29, 20);
  axle.rotateZ(Math.PI / 2);
  const hub = new T.CylinderGeometry(0.18, 0.18, 0.31, 12);
  hub.rotateZ(Math.PI / 2);
  function part(geometry: T.BufferGeometry, material: T.Material, x: number, y: number, z: number,
                width: number, height: number, length: number) {
    const mesh = new T.Mesh(geometry, material);
    mesh.position.set(x, y, z);
    mesh.scale.set(width, height, length);
    shell.add(mesh);
    return mesh;
  }
  part(cube, dark, 0, 0.13, 0.1, 1.48, 0.12, 3.35);
  part(oval, green, 0, 0.34, -0.75, 0.29, 0.19, 1.78);
  part(oval, green, 0, 0.42, 0.95, 0.32, 0.33, 1.13);
  part(oval, dark, 0, 0.57, -0.14, 0.29, 0.13, 0.46);
  part(oval, alloy, 0, 0.64, -0.04, 0.15, 0.13, 0.17);
  const halo = new T.TorusGeometry(0.27, 0.027, 8, 24);
  halo.rotateX(Math.PI / 2);
  part(halo, dark, 0, 0.81, -0.23, 1, 1, 1.6);
  part(cube, dark, 0, 0.68, -0.64, 0.045, 0.27, 0.06);
  for (const side of [-1, 1]) {
    part(oval, green, side * 0.48, 0.31, 0.48, 0.26, 0.19, 0.83);
    part(cube, green, side * 0.9, 0.22, -2.32, 0.065, 0.24, 0.46);
    part(cube, dark, side * 0.62, 0.86, 2.0, 0.07, 0.44, 0.49);
    const arm = part(cube, dark, side * 0.45, 0.36, -1.60, 0.7, 0.05, 0.10);
    arm.rotation.y = side * 0.16;
    part(cube, dark, side * 0.45, 0.34, 1.53, 0.7, 0.06, 0.12);
  }
  part(cube, dark, 0, 0.15, -2.34, 1.84, 0.075, 0.45);
  part(cube, green, 0, 0.23, -2.23, 1.53, 0.065, 0.18);
  part(cube, dark, 0, 0.71, 1.94, 0.14, 0.62, 0.13);
  part(cube, green, 0, 0.96, 2.0, 1.27, 0.09, 0.42);
  part(cube, red, 0, 0.33, 2.015, 0.12, 0.08, 0.055);
  const front: T.Group[] = [];
  for (const x of [-0.83, 0.83]) {
    for (const z of [-1.61, 1.53]) {
      const wheel = new T.Group();
      wheel.add(new T.Mesh(axle, rubber), new T.Mesh(hub, alloy));
      wheel.position.set(x, 0.35, z);
      shell.add(wheel);
      if (z < 0) front.push(wheel);
    }
  }
  const footprint = new T.CircleGeometry(1, 20);
  footprint.rotateX(-Math.PI / 2);
  part(footprint, new T.MeshBasicMaterial({ color: '#111519', transparent: true, opacity: 0.35,
    depthWrite: false }), 0, 0.035, 0, 1.11, 1, 2.2);
  return { root, shell, front };
}

export async function loadScene() {
  const manifest: Manifest = await (await asset('manifest.json')).json();
  if (manifest.version !== 1) throw new Error('Unsupported viewer export version. Regenerate the viewer assets.');
  const buffer = async (name: string) => (await asset(name)).arrayBuffer();
  const [road, banked, evidence, terrain, csv] = await Promise.all([
    buffer('road.bin'), buffer('road-banked.bin'), buffer('evidence.bin'),
    manifest.terrain.tiles.length ? buffer('terrain.bin') : null,
    asset('replay.csv').then((response) => response.text()).catch((error: Error) => error),
  ]);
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
  const roads = [roadGroup(data, manifest.roadRows, codes, elevation),
    roadGroup(new Float32Array(banked), manifest.roadRows, codes, elevation)];
  const hills = terrainGroup(terrain, manifest);
  const car = vehicle();
  car.root.visible = false;
  const scene = new T.Scene();
  scene.background = new T.Color('#a9bac0');
  scene.fog = new T.Fog('#a9bac0', 1200, 6200);
  scene.add(new T.HemisphereLight('#edf7ff', '#73785e', 2.0));
  const sun = new T.DirectionalLight('#fff0d6', 2.1);
  sun.position.set(-700, 900, -450);
  const trajectory = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({color: '#ffe56a'}));
  const finish = new T.Mesh(new T.RingGeometry(0.75, 1.05, 24),
    new T.MeshBasicMaterial({ color: '#ff795e', side: T.DoubleSide }));
  finish.visible = false;
  scene.add(sun, hills, ...roads.map((item) => item.group), car.root, trajectory, finish);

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

  function updateCar(frame: ReplayFrame, cockpit: boolean) {
    car.root.visible = frame.hasPose;
    car.root.position.copy(frame.position);
    car.root.quaternion.copy(frame.rotation);
    for (const wheel of car.front) wheel.rotation.y = frame.values.steering ?? 0;
    car.shell.visible = !cockpit;
  }

  return { scene, manifest, csv, centers, bounds, elevation, roads, hills, trajectory, finish, setReplay, updateCar };
}
