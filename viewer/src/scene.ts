import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { Replay, ReplayFrame } from './replay';
import {
  asphaltTexture, buildings, forest, horizon, terrainMaterials,
  type Imagery, type Structure, type Vegetation,
} from './scenery';

interface Kerb {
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
  for (let i = 0; i < rows * lanes; i++) {
    uv[i * 2] = data[i * 6] / 5;
    uv[i * 2 + 1] = data[i * 6 + 2] / 5;
  }
  geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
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
  const red = new T.Color('#b62d23');
  const yellow = new T.Color('#e3ab27');
  const inner = new T.Vector3(), outer = new T.Vector3(), normal = new T.Vector3();
  const direction = new T.Vector3();
  function crossSection(row: number, column: number) {
    const index = (row * lanes + column) * 6;
    inner.fromArray(data, index);
    normal.fromArray(data, index + 3);
    const adjacent = column === 0 ? 1 : lanes - 2;
    direction.copy(inner).sub(outer.fromArray(data, (row * lanes + adjacent) * 6)).normalize();
    inner.addScaledVector(normal, 0.024);
    outer.copy(inner).addScaledVector(direction, 0.58);
    return [inner.clone(), outer.clone(), outer.clone().addScaledVector(normal, -0.22)];
  }
  for (const { first, last, side } of ranges) {
    const column = side === 'left' ? 0 : lanes - 1;
    let before = crossSection(first, column);
    let run = 0;
    for (let row = first; row < last; row++) {
      const after = crossSection(row + 1, column);
      const span = before[0].distanceTo(after[0]);
      let offset = 0;
      while (offset < span - 0.0001) {
        const band = Math.floor((run + offset + 1e-6) / 2.4);
        const end = Math.min(span, (band + 1) * 2.4 - run);
        const color = band % 2 ? red : yellow;
        const a = before.map((point, i) => point.clone().lerp(after[i], offset / span));
        const b = before.map((point, i) => point.clone().lerp(after[i], end / span));
        for (const index of [0, 1]) {
          for (const point of [a[index], a[index + 1], b[index], a[index + 1], b[index + 1], b[index]]) {
            position.push(point.x, point.y, point.z);
            colors.push(color.r, color.g, color.b);
          }
        }
        offset = end;
      }
      run += span;
      before = after;
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(position, 3));
  geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  return new T.Mesh(geometry, new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide }));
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
  return { group, surface, layers, asphalt, height, kerbs: curbMeshes };
}

function terrainGroup(buffer: ArrayBuffer | null, manifest: Manifest, photo: T.Texture | null) {
  const group = new T.Group();
  const { ground, photographic } = terrainMaterials(photo);
  const result = {
    group,
    setImagery(enabled: boolean) {
      for (const mesh of group.children as T.Mesh[]) mesh.material = enabled && photographic ? photographic : ground;
    },
  };
  if (!buffer) return result;
  const valley = new T.Color('#4c623b');
  const ridge = new T.Color('#69794b');
  const slope = new T.Color('#4b5c42');
  const color = new T.Color();
  const matrix = manifest.terrain.imagery?.viewToUv;
  for (const tile of manifest.terrain.tiles) {
    const data = new Float32Array(buffer, tile.offset, tile.vertices * 6);
    const index = new Uint32Array(buffer, tile.offset + data.byteLength, tile.indices);
    const shared = new T.InterleavedBuffer(data, 6);
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.InterleavedBufferAttribute(shared, 3, 0));
    geometry.setAttribute('normal', new T.InterleavedBufferAttribute(shared, 3, 3));
    geometry.setIndex(new T.BufferAttribute(index, 1));
    const colors = new Float32Array(tile.vertices * 3);
    const uv = matrix ? new Float32Array(tile.vertices * 2) : null;
    for (let i = 0; i < tile.vertices; i++) {
      const x = data[i * 6], z = data[i * 6 + 2];
      const height = data[i * 6 + 1] + manifest.origin[2];
      const steepness = 1 - data[i * 6 + 4];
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
    geometry.computeBoundingSphere();
    group.add(new T.Mesh(geometry, ground));
  }
  return result;
}

function vehicle() {
  const root = new T.Group();
  const shell = new T.Group();
  root.add(shell);
  const green = new T.MeshStandardMaterial({ color: '#c3e343', roughness: 0.35, metalness: 0.12 });
  const dark = new T.MeshStandardMaterial({ color: '#192127', roughness: 0.62, metalness: 0.16 });
  const rubber = new T.MeshStandardMaterial({ color: '#222426', roughness: 0.92 });
  const alloy = new T.MeshStandardMaterial({ color: '#6f7a82', roughness: 0.43, metalness: 0.28 });
  const red = new T.MeshBasicMaterial({ color: '#f94445' });
  const cube = new T.BoxGeometry(1, 1, 1);
  const oval = new T.SphereGeometry(1, 16, 8);
  const axle = new T.LatheGeometry([
    new T.Vector2(0.17, -0.15), new T.Vector2(0.29, -0.15),
    new T.Vector2(0.335, -0.13), new T.Vector2(0.35, -0.09),
    new T.Vector2(0.35, 0.09), new T.Vector2(0.335, 0.13),
    new T.Vector2(0.29, 0.15), new T.Vector2(0.17, 0.15),
  ], 20);
  axle.rotateZ(Math.PI / 2);
  const hub = new T.CylinderGeometry(0.12, 0.12, 0.29, 12);
  hub.rotateZ(Math.PI / 2);
  const hubParts: T.BufferGeometry[] = [hub];
  for (const x of [-0.151, 0.151]) {
    for (let spoke = 0; spoke < 5; spoke++) {
      hubParts.push(new T.BoxGeometry(0.013, 0.09, 0.022)
        .translate(0, 0.13, 0).rotateX(spoke * Math.PI * 0.4).translate(x, 0, 0));
    }
  }
  const rim = mergeGeometries(hubParts);
  const staticParts = new Map<T.Material, T.Mesh[]>();
  function part(geometry: T.BufferGeometry, material: T.Material, x: number, y: number, z: number,
                width: number, height: number, length: number) {
    const mesh = new T.Mesh(geometry, material);
    mesh.position.set(x, y, z);
    mesh.scale.set(width, height, length);
    const parts = staticParts.get(material) ?? [];
    parts.push(mesh);
    staticParts.set(material, parts);
    return mesh;
  }
  part(cube, dark, 0, 0.13, 0.1, 1.48, 0.12, 3.35);
  part(oval, green, 0, 0.36, -0.70, 0.30, 0.205, 1.72);
  part(oval, green, 0, 0.44, 0.95, 0.35, 0.33, 1.15);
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
    part(cube, dark, side * 0.64, 0.29, -2.30, 0.40, 0.042, 0.28).rotation.x = -0.13;
    part(cube, alloy, side * 0.41, 0.69, -0.58, 0.16, 0.055, 0.075);
    const arm = part(cube, dark, side * 0.45, 0.36, -1.60, 0.7, 0.05, 0.10);
    arm.rotation.y = side * 0.16;
    part(cube, dark, side * 0.45, 0.34, 1.53, 0.7, 0.06, 0.12);
  }
  part(cube, dark, 0, 0.15, -2.34, 1.84, 0.075, 0.45);
  part(cube, green, 0, 0.23, -2.23, 1.53, 0.065, 0.18);
  part(cube, dark, 0, 0.71, 1.94, 0.14, 0.62, 0.13);
  part(cube, green, 0, 0.96, 2.0, 1.27, 0.09, 0.42);
  part(cube, dark, 0, 0.86, 2.09, 1.20, 0.065, 0.29);
  part(cube, red, 0, 0.33, 2.015, 0.12, 0.08, 0.055);
  for (const [material, parts] of staticParts) {
    const geometry = mergeGeometries(parts.map((part) => {
      part.updateMatrix();
      return part.geometry.clone().applyMatrix4(part.matrix);
    }));
    const mesh = new T.Mesh(geometry, material);
    mesh.castShadow = true;
    shell.add(mesh);
  }
  const wheels: { pivot: T.Group; roll: T.Group; front: boolean }[] = [];
  for (const x of [-0.83, 0.83]) {
    for (const z of [-1.61, 1.53]) {
      const pivot = new T.Group();
      const roll = new T.Group();
      const tyre = new T.Mesh(axle, rubber);
      tyre.castShadow = true;
      roll.add(tyre, new T.Mesh(rim, alloy));
      pivot.add(roll);
      pivot.position.set(x, 0.35, z);
      shell.add(pivot);
      wheels.push({ pivot, roll, front: z < 0 });
    }
  }
  const alpha = new Uint8Array(64 * 64 * 4);
  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < 64; x++) {
      const radius = Math.hypot(x / 31.5 - 1, y / 31.5 - 1);
      alpha[(y * 64 + x) * 4 + 1] = Math.round(255 * (1 - T.MathUtils.smoothstep(radius, 0.34, 1)));
    }
  }
  const opacity = new T.DataTexture(alpha, 64, 64);
  opacity.minFilter = opacity.magFilter = T.LinearFilter;
  opacity.needsUpdate = true;
  const contact = new T.Mesh(new T.PlaneGeometry(3, 5.5).rotateX(-Math.PI / 2),
    new T.MeshBasicMaterial({ color: '#222126', alphaMap: opacity, transparent: true, opacity: 0.33, depthWrite: false }));
  contact.position.y = 0.024;
  root.add(contact);
  return { root, wheels, contact };
}

export async function loadScene() {
  const manifest: Manifest = await (await asset('manifest.json')).json();
  if (manifest.version !== 1) throw new Error('Unsupported viewer export version. Regenerate the viewer assets.');
  const buffer = async (name: string) => (await asset(name)).arrayBuffer();
  const sceneryWarnings: string[] = [];
  const imagery = manifest.terrain.imagery;
  const vegetation = manifest.terrain.vegetation;
  const [road, banked, evidence, terrain, csv, photo, trees] = await Promise.all([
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
  const asphaltMap = asphaltTexture();
  const asphalt = new T.MeshStandardMaterial({ color: '#b0b0b0', map: asphaltMap, roughness: 0.94 });
  const ranges = manifest.terrain.kerbs ?? [];
  const roads = [roadGroup(data, manifest.roadRows, codes, elevation, asphalt, ranges),
    roadGroup(new Float32Array(banked), manifest.roadRows, codes, elevation, asphalt, ranges)];
  const terrainLayer = terrainGroup(terrain, manifest, photo);
  let treeData: Float32Array | null = null;
  if (trees && vegetation) {
    if (trees.byteLength === vegetation.count * 6 * 4) treeData = new Float32Array(trees);
    else sceneryWarnings.push('Vegetation asset incomplete');
  }
  const canopy = forest(treeData);
  const trackside = buildings(manifest.terrain.structures ?? []);
  const car = vehicle();
  car.root.visible = false;
  const scene = new T.Scene();
  const haze = new T.Color('#becdd1');
  scene.background = haze;
  scene.fog = new T.FogExp2(haze, 0.00024);
  scene.add(new T.HemisphereLight('#e1eeff', '#9c916f', 1.5));
  const sun = new T.DirectionalLight('#fff0d9', 2.20);
  const sunDirection = new T.Vector3(-0.67, 0.79, 0.35).normalize();
  const sky = horizon(haze, sunDirection);
  sun.position.copy(sunDirection).multiplyScalar(23);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 0.5, far: 46 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.bias = -0.00012;
  sun.shadow.normalBias = 0.02;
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
    for (const { pivot, roll, front } of car.wheels) {
      if (front) pivot.rotation.y = frame.values.steering ?? 0;
      roll.rotation.x = (-frame.distance / 0.35) % (2 * Math.PI);
    }
    sun.target.position.copy(frame.position);
    sun.position.copy(frame.position).addScaledVector(sunDirection, 23);
  }

  return {
    scene, manifest, csv, centers, bounds, elevation, roads, hills: terrainLayer.group, terrainLayer,
    canopy, trackside, trajectory, finish, sky, photo, asphaltMap, sceneryWarnings, setReplay, updateCar,
    contactShadow: car.contact,
  };
}
