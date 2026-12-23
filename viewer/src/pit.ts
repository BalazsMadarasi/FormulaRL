import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { instanceBatch, fixtures, type tracksideMaterials } from './fixtures';
import type { Structure } from './buildings';
import { glazing, weathered } from './materials';
import { ownColours, parkedCar, transporter } from './traffic';

// Local metres along the photographed pit roof. The lane centre and the
// hairpin are traced visually, with clearance for the reconstructed edge.
const heading = 0.5398649538;
const cos = Math.cos(heading), sin = Math.sin(heading);
export const pitCoordinates = `mat2(${cos}, ${sin}, ${-sin}, ${cos})`;

export function pitPavement(pits: Structure) {
  // A single mipmapped overlay follows both the verge and the DTM triangles.
  // Alpha outside the traced image features leaves the original atlas alone.
  const canvas = document.createElement('canvas');
  canvas.width = 1536;
  canvas.height = 4096;
  const ctx = canvas.getContext('2d')!;
  ctx.scale(6, 6);
  ctx.translate(112, 480);
  const road = '#56595a', concrete = '#979692', white = '#e6e5d9', red = '#ad3a32';
  function fill(path: string, color: string) {
    ctx.fillStyle = color;
    ctx.fill(new Path2D(path));
  }
  function line(path: string, color: string, width: number) {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke(new Path2D(path));
  }
  // Service hardstanding, spectator forecourt and garage apron.
  fill('M-25 -392 L25 -391 L61 -325 L43 -309 L29 -310 L29 -40 L-3 -38 L-19 -72Z', '#747578');
  line('M-2 -307 H26 V-334 L9 -362 H-4 V-333', '#c4c3b9', 0.21);
  for (let x = -2; x < 23; x += 3.5) {
    line(`M${x} -307 v-6 M${x} -65 v7`, '#c4c3b9', 0.16);
  }
  line('M-2 -58 H26 V-69', '#c4c3b9', 0.2);
  fill('M22 -301 H45 L46 -269 L65 -245 L87 -223 L111 -183 L115 -94 L84 -88 L62 -99 L46 -62 H22Z', '#676967');
  line('M46 -278 L52 -204 L53 -106 L44 -62', '#d2cdbd', 0.21);
  line('M46 -198 L75 -198 L84 -168 V-104 L53 -106', '#b8b8b0', 0.17);
  line('M48 -271 L55 -205 L56 -113', '#515253', 3.8);
  for (let z = -194; z < -108; z += 5) line(`M87 ${z} h12`, '#a4a393', 0.16);
  line('M39 -298 L41 -65', '#bab9ac', 0.16);
  for (let z = -294; z < -68; z += 4.5) line(`M25 ${z} h12`, '#a4a393', 0.12);
  fill('M-75 -271 L-50 -289 L-42 -244 L-41 -141 L-30 -122 L-30 -34 L-44 35 L-73 47Z', '#777975');
  line('M-62 -268 L-61 -147', '#555957', 6.2);
  for (let z = -264; z < -145; z += 3) line(`M-55 ${z} h6`, '#bab9ac', 0.13);
  fill('M-43 -148 L-34 -126 L-26 -21 L-36 32 L-43 56Z', '#52693b');
  fill('M-27 -310 L1 -310 L2 -57 L-8 -15 L-25 -22Z', road);
  // Outside La Source: cover the displaced arc of paint with an escape
  // road and the bordering gravel. Mask the photographed barrier beneath
  // its mesh, with a narrow strip of service pavement on the far side.
  fill('M-49 -379 L-44 -480 L-18 -477 L11 -459 L111 -312 L82 -294 L-6 -399Z', road);
  fill('M-24 -470 Q-1 -466 14 -448 L105 -317 L86 -299 L11 -403 Q1 -419 -20 -431Z', '#c8b59b');
  line('M-29 -478 Q3 -470 16 -452 L108 -318', '#76736b', 8);
  line('M-47 -391 L-44 -445', '#656859', 10);
  line('M-40 -467 V-430 Q-40 -425 -36 -423 L-30 -420', '#d2d2c4', 0.22);
  fill('M-25 -378 L-22 -407 Q-11 -421 8 -398 L37 -358 L22 -337 L-21 -345Z', '#737374');
  fill('M-13 -376 L6 -389 L17 -375 L17 -370 Q4 -386 -13 -369Z', '#297862');
  // The pit bypass wraps around the final chicane and then the inside of
  // La Source. The tarmac is deliberately wider than the marked fast lane.
  fill('M-82 149 Q-41 168 -10 133 L-2 111 L-4 167 L-34 180Z', '#34775e');
  fill('M-82 103 L-31 63 L-28 140 L-62 132Z', '#c8b59b');
  const path = 'M-112 204 Q-90 141 -58 160 C-24 182 -3 185 -3 132 L-3 72 Q-3 28 -11 -21 L-12 -287 Q-12 -312 -16 -339 C-21 -382 3 -389 22 -360 Q75 -290 119 -213';
  line(path, '#45494a', 13);
  line(path, '#757777', 10.1);
  line(path, white, 6.05);
  line(path, road, 5.57);
  ctx.setLineDash([2.4, 3.2]);
  line('M-11 -25 L-12 -290', '#bcbcb1', 0.13);
  ctx.setLineDash([]);
  fill('M-8.1 -304 L1 -304 L1 -66 L-7.2 -66Z', concrete);
  line('M-8.4 -304 L-7.5 -66', red, 1.17);
  line('M-8.4 -304 L-7.5 -66', white, 0.16);
  // Grated channel, joints and low-contrast traffic wear. All marks are
  // drawn in the visual texture, never added to a reference trajectory.
  line('M-0.8 -301 V-70', '#555859', 0.32);
  ctx.setLineDash([0.17, 0.24]);
  line('M-0.8 -301 V-70', '#989994', 0.31);
  ctx.setLineDash([]);
  for (const x of [-12.9, -11.1]) {
    line(`M${x} -290 L${x + 1} -26`, 'rgba(25,26,28,0.15)', 0.49);
  }
  for (const [x, , z, , length] of pits.sections) {
    const center = sin * x + cos * z;
    for (let i = -1; i <= 1; i++) {
      const y = center + i * length / 3;
      line(`M-7 ${y - 2.92} H-1.1 V${y + 2.92} H-7`, '#dad8ca', 0.16);
      line(`M-6.5 ${y - 1.5} h2.4 m-1.2 0 v1.3`, '#d8b558', 0.2);
      line(`M-7.2 ${y + length / 6} H1`, '#737472', 0.095);
      for (const k of [-1, 1]) {
        line(`M-11 ${y + 11} Q-6 ${y + 4} ${-5.3 + k * 0.88} ${y + 1.2} v-2.6`,
          'rgba(35,34,32,0.12)', 0.34);
      }
    }
  }
  // Baked contact shading beneath the canopy and the pit-wall base.
  const shade = ctx.createLinearGradient(-4, 0, 0, 0);
  shade.addColorStop(0, 'rgba(25,30,35,0)');
  shade.addColorStop(1, 'rgba(25,30,35,0.68)');
  ctx.fillStyle = shade;
  ctx.fillRect(-4, -301, 4, 230);
  line('M-19.35 -301 L-15.35 -53', '#34393e', 0.85);
  for (const [x, z, angle] of [[-3, 92, 0], [-9.9, -15, -0.1], [-13, -307, -0.15], [28, -352, 0.64]]) {
    ctx.save();
    ctx.translate(x, z);
    ctx.rotate(angle);
    fill('M-0.18 2 L-0.18 -0.45 L-0.95 -0.45 L0 -2.35 L0.95 -0.45 L0.18 -0.45 L0.18 2Z', white);
    ctx.restore();
  }
  line('M-13.6 -31 L-8 -31 M-16 -311 L-10.4 -312', white, 0.38);
  // Feather the perimeter only. Keep the markings inside the mask crisp.
  const mask = document.createElement('canvas');
  mask.width = canvas.width / 4;
  mask.height = canvas.height / 4;
  const alpha = mask.getContext('2d')!;
  alpha.drawImage(canvas, 0, 0, mask.width, mask.height);
  ctx.resetTransform();
  ctx.globalCompositeOperation = 'destination-in';
  ctx.filter = 'blur(10px)';
  ctx.drawImage(mask, 0, 0, canvas.width, canvas.height);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

// Paint directly on the asphalt so both banking meshes retain their exact
// elevation. Grid locations follow the visible straight, not replay time zero.
export function gridNumbers() {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  ctx.font = 'bold 84px Arial';
  ctx.textAlign = 'center';
  for (let i = 0; i < 20; i++) {
    ctx.fillText(String(i + 1), (i % 10 + 0.5) * 102.4, i < 10 ? 94 : 222, 90);
  }
  const texture = new T.CanvasTexture(canvas);
  texture.anisotropy = 4;
  return texture;
}

export const gridPaint = `
  if (showGrid && straight.y > -159.0 && straight.y < 6.0 && abs(straight.x + 23.0) < 16.0) {
    float x = straight.x + 19.35 - 0.045 * straight.y;
    float s = straight.y + 148.0 - (x > 0.0 ? 8.0 : 0.0);
    float lane = abs(abs(x) - 2.12);
    float row = mod(s + 1.0, 16.0) - 1.0;
    float grid = max(abs(row) - 0.086, lane - 1.24);
    grid = min(grid, max(abs(row - 0.49) - 0.53, abs(lane - 1.16) - 0.075));
    float line = min(abs(straight.y + 155.0) - 0.16, abs(straight.y + 32.0) - 0.14);
    float dist = min(line, s > -0.5 ? grid : 10.0);
    float aa = clamp(fwidth(straight.y) * 0.5, 0.012, 0.24);
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.69, 0.68, 0.61), 1.0 - smoothstep(-aa, aa, dist));
    float index = 2.0 * floor((s + 1.0) / 16.0) + step(0.0, x);
    vec2 cell = vec2((x - sign(x) * 2.12) / 1.05, (1.94 - row) / 1.48) + 0.5;
    vec2 uv = (vec2(mod(index, 10.0), 1.0 - floor(index / 10.0)) + clamp(cell, 0.0, 1.0)) / vec2(10.0, 2.0);
    float paint = texture2D(gridLabels, uv).a;
    if (index >= 0.0 && index < 20.0 && all(lessThan(abs(cell - 0.5), vec2(0.5)))) {
      diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.67, 0.66, 0.57), paint);
    }
  }
`;

// Grade only the render buffer at the apron, prior to sampling the verges.
export function gradeApron(vertices: Float32Array, pits: Structure) {
  const bays = pits.sections.map(([x, y, z]) => ({ z: sin * x + cos * z, y }));
  for (let i = 0; i < vertices.length; i += 6) {
    const x = cos * vertices[i] - sin * vertices[i + 2];
    const z = sin * vertices[i] + cos * vertices[i + 2];
    // Blend the working lane into the garage floor, and flatten the strip
    // beneath the parked trailers without extending it onto the circuit.
    const weight = T.MathUtils.smoothstep(Math.min(x + 16, 47 - x, z + 316), 0, 9)
      * (1 - T.MathUtils.smoothstep(z, -78, -8));
    if (!weight) continue;
    const j = T.MathUtils.clamp((z - bays[0].z) / pits.sections[0][4], 0, bays.length - 1);
    const a = Math.min(Math.floor(j), bays.length - 2);
    const level = T.MathUtils.lerp(bays[a].y, bays[a + 1].y, j - a) - 0.045
      - 0.28 * T.MathUtils.smoothstep(x, 6, 25);
    vertices[i + 1] = T.MathUtils.lerp(vertices[i + 1], level, weight);
    vertices[i + 3] *= 1 - weight;
    vertices[i + 4] = T.MathUtils.lerp(vertices[i + 4], 1, weight);
    vertices[i + 5] *= 1 - weight;
  }
}

export function hairpinBarrier(sample: (x: number, z: number) => number | undefined) {
  const group = new T.Group();
  const batch = instanceBatch(group, 'La Source outer barrier');
  const curve = new T.CatmullRomCurve3([[-26, -476], [-11, -470], [5, -460], [20, -440], [60, -380], [103, -320]]
    .map(([x, z]) => new T.Vector3(x, 0, z).applyAxisAngle(new T.Vector3(0, 1, 0), heading)));
  const points = curve.getSpacedPoints(72);
  for (const p of points) p.y = sample(p.x, p.z) ?? NaN;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i];
    if (!Number.isFinite(a.y + b.y)) continue;
    const d = b.clone().sub(a);
    const axis = new T.Matrix4().makeRotationY(Math.atan2(d.x, d.z)).setPosition(a.clone().lerp(b, 0.5));
    batch.add(axis, Math.floor(i / 4) % 2 ? '#ad392a' : '#dbab47', 0, 0.26, 0, 1.15, 1.93,
      d.length() + 0.09, -Math.atan2(d.y, Math.hypot(d.x, d.z)));
  }
  batch.finish();
  return group;
}

// Metres in the same frame as the pavement atlas. The clustered roofs and
// parking rows follow the September imagery. Their function and height are
// illustrative. Discard the terrain sampler as soon as the batches are built.
export function paddock(sample: (x: number, z: number) => number | undefined,
                        permanent: T.Group, operations: T.Group, race: T.Group) {
  const structures = instanceBatch(permanent, 'Paddock and support buildings');
  const panes = instanceBatch(permanent, 'Paddock windows');
  const service = instanceBatch(operations, 'Support vehicles');
  const lorries = instanceBatch(operations, 'Transporters', transporter());
  const cars = instanceBatch(race, 'Parked cars', parkedCar());
  const events = instanceBatch(race, 'Paddock hospitality and parking');
  const wheels = instanceBatch(operations, 'Support vehicle wheels', new T.CylinderGeometry(0.5, 0.5, 1, 12));
  const steel = '#3b4044', glass = '#1b2329', ivory = '#d8d7ce', rubber = '#202226';
  const coats = ['#d4d7d1', '#5c6670', '#7f2620', '#e7e5df', '#16191d', '#8f9598', '#1c2c48', '#2a2d30'];
  function site(x: number, z: number, angle = 0) {
    const wx = cos * x + sin * z, wz = cos * z - sin * x;
    const y = sample(wx, wz);
    if (y === undefined) return;
    return new T.Matrix4().makeRotationY(heading + angle).setPosition(wx, y, wz);
  }
  // The pit lane is illustrative. Neither the speed sign nor the static
  // signal lenses define a limit, status or event in a loaded replay.
  const sign = document.createElement('canvas');
  sign.width = sign.height = 128;
  const ctx = sign.getContext('2d')!;
  ctx.fillStyle = '#edece5';
  ctx.fillRect(0, 0, 128, 128);
  ctx.lineWidth = 12;
  ctx.strokeStyle = '#c73228';
  ctx.beginPath();
  ctx.arc(64, 64, 56, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = '#202326';
  ctx.font = 'bold 61px Arial';
  ctx.textAlign = 'center';
  ctx.fillText('80', 64, 86);
  const limit = new T.CanvasTexture(sign);
  limit.colorSpace = T.SRGBColorSpace;
  for (const [x, z, angle] of [[-5.8, -31, 0.05], [-8.7, -311, 0.12]]) {
    const base = site(x, z, angle);
    if (!base) continue;
    structures.add(base, steel, 0, 1.41, 0, 0.12, 4.12, 0.12);
    structures.add(base, rubber, 0, 2.98, 0, 0.47, 1.07, 0.33);
    for (const [i, lens] of ['#264439', '#5a4123', '#5e2821'].entries())
      structures.add(base, lens, 0, 2.66 + 0.32 * i, 0.18, 0.25, 0.25, 0.05);
    if (z > -100) {
      const disk = new T.Mesh(new T.CircleGeometry(0.39, 32), new T.MeshStandardMaterial({ map: limit }));
      disk.position.set(0, 1.9, 0.1);
      disk.applyMatrix4(base);
      permanent.add(disk);
    }
  }
  for (const [x, z] of [[47, -272], [51, -107], [-62, -146]]) {
    const base = site(x, z);
    if (!base) continue;
    for (const side of [-1, 1]) {
      structures.add(base, steel, side * 3.8, 0.67, 0, 0.32, 2.18, 0.33);
      structures.add(base, ivory, side * 3.8, 1.79, 0, 0.36, 0.13, 0.36);
    }
    for (let j = 0; j < 20; j++) structures.add(base, j % 2 ? ivory : '#b33630',
      (j - 9.5) * 0.38, 1.19, 0, 0.38, 0.16, 0.11);
    structures.add(base, '#64717b', -5.3, 0.83, 0, 2.26, 3.77, 2.45);
    structures.add(base, glass, -5.3, 1.82, 0, 2.28, 1.09, 2.49);
    structures.add(base, steel, -5.3, 2.74, 0, 2.8, 0.22, 3.05);
  }
  // The secondary pit frontage descends with the road. Split it into short
  // sections so the stepped plinths can follow the terrain.
  for (const [x, z, angle, width, length, height] of [
    [-55, -451, 0.06, 13, 24, 6], [60, -215, -0.07, 12, 31, 7],
    [109, -134, 0.22, 10, 23, 6], [54, -13, -0.1, 11, 22, 5],
    [145, 153, 0.5, 17, 26, 7], [217, 281, -0.07, 15, 23, 7],
    [64, -151, 0, 16, 17, 12], [300, -24, 2.03, 12, 93, 6],
    [-1030, 1143, 0.91, 13, 23, 5], [-1012, 1134, 0.91, 12, 16, 6],
    [-386, 1742, 1.52, 12, 26, 5], [-285, 1745, 1.56, 13, 29, 6],
    ...Array.from({ length: 10 }, (_, i) => [181 + i * 4.1, -177 + i * 10.1, 0.385, 23, 10.91, 6]),
  ]) {
    const base = site(x, z, angle);
    if (!base) continue;
    structures.add(base, '#979997', 0, height / 2 - 2, 0, width, height + 4, length);
    panes.add(base, '#ffffff', 0, height - 1.65, 0, width + 0.22, 2.19, length + 0.04);
    structures.add(base, steel, 0, height - 2.79, 0, width + 0.34, 0.12, length + 0.16);
    structures.add(base, steel, 0, height - 0.38, 0, width + 0.78, 0.42, length + 0.3);
    structures.add(base, '#adb1ad', 0, height, 0, width + 1.1, 0.36, length + 0.35);
    for (const side of [-1, 1]) {
      for (let i = 0; i < length; i += 3.5) {
        structures.add(base, steel, side * (width / 2 + 0.12), height - 1.65, i - length / 2, 0.18, 2.45, 0.14);
      }
      // Roller doors with frames, and downpipes at the corners.
      for (let i = -Math.floor(length / 12); i <= Math.floor(length / 12); i++) {
        structures.add(base, steel, side * (width / 2 + 0.03), 1.45, i * 5.6, 0.1, 3.1, 3.5);
        structures.add(base, '#8f9391', side * (width / 2 + 0.07), 1.4, i * 5.6, 0.08, 2.9, 3.2);
      }
      for (const end of [-1, 1]) structures.add(base, '#8b8f90', side * (width / 2 + 0.1), height / 2, end * (length / 2 - 0.25), 0.1, height, 0.1);
    }
    for (let i = 0; i < length / 14; i++) {
      structures.add(base, '#9a9d9b', width * (i % 2 ? 0.2 : -0.18), height + 0.62, (i + 0.5) * 13 - length / 2, 2.2, 0.95, 1.5);
      structures.add(base, steel, width * (i % 2 ? 0.2 : -0.18), height + 1.12, (i + 0.5) * 13 - length / 2, 1.1, 0.08, 1.1);
    }
    if (height > 9) {
      structures.add(base, steel, 0, height + 3, 0, 0.22, 6, 0.22);
      for (const k of [-1, 1]) structures.add(base, ivory, k * 0.5, height + 5, 0, 0.25, 1.6, 0.42);
    }
  }

  for (let i = 0; i < 50; i++) {
    if (i % 7 === 0 || i % 11 === 0) continue;
    const base = site(32.4, -292 + i * 4.5);
    if (!base) continue;
    lorries.add(base, coats[[0, 3, 4, 0, 6, 3, 5, 1][Math.floor(i / 3) % 8]], 0, 0, 0, 1, 1, 1);
  }

  for (const [x, z, emergency] of [[4, -318, true], [13, -320, true], [19, -47, false]] as const) {
    const base = site(x, z);
    if (!base) continue;
    service.add(base, ivory, 0, 1.38, 0, 2.1, 1.92, 5.38);
    service.add(base, glass, 0, 1.67, 1.95, 2.13, 0.79, 1.54);
    service.add(base, emergency ? '#dd5636' : '#ced448', 0, 1.12, 0, 2.14, 0.28, 5.42);
    service.add(base, emergency ? '#285ba5' : '#df9821', 0, 2.44, 1.42, 1.58, 0.21, 0.41);
    for (const side of [-1, 1]) for (const end of [-1, 1])
      wheels.add(base, rubber, side, 0.39, end * 1.72, 0.87, 0.27, 0.87, 0, Math.PI / 2);
  }

  for (const [x, z, count, angle] of [[-52,-262,40,0],[-111,-387,35,0],[-124,-398,35,0],[451,-78,22,-0.56],[470,-91,22,-0.56]]) {
    for (let i = 0; i < count; i++) {
      if (i % 9 === 4) continue;
      const base = site(x + Math.sin(angle) * i * 2.86, z + Math.cos(angle) * i * 2.86, angle);
      if (!base) continue;
      // Stand each car on the slope, and leave out banks nobody would park on.
      const origin = new T.Vector3().setFromMatrixPosition(base);
      const right = new T.Vector3().setFromMatrixColumn(base, 0), ahead = new T.Vector3().setFromMatrixColumn(base, 2);
      const height = (axis: T.Vector3, d: number) => sample(origin.x + axis.x * d, origin.z + axis.z * d) ?? NaN;
      right.y = (height(right, 1.35) - height(right, -1.35)) / 2.7;
      ahead.y = (height(ahead, 0.8) - height(ahead, -0.8)) / 1.6;
      if (!(Math.hypot(right.y, ahead.y) < 0.2)) continue;
      const up = ahead.clone().cross(right).normalize();
      right.normalize();
      base.makeBasis(right, up, right.clone().cross(up)).setPosition(origin);
      cars.add(base, coats[(i * 13 + count + i * i) % coats.length], 0, 0, 0, i % 2 ? 1 : -1, 1, i % 2 ? 1 : -1);
    }
  }
  for (const [x, z] of [[-22,-503],[-10,-500],[27,-471],[39,-464],[67,52],[70,66],[77,78]]) {
    const base = site(x, z, 0.27);
    if (!base) continue;
    events.add(base, '#c6c5b7', 0, 0.66, 0, 8, 2.74, 10);
    events.add(base, steel, 0, 2.36, 0, 8.08, 0.74, 10.12);
    for (const side of [-1, 1]) events.add(base, ivory, side * 2.1, 3.49, 0, 4.55, 0.12, 10.45, 0, -side * 0.35);
  }
  // Small temporary compounds on the photographed spectator clearings.
  for (const [cx, cz, angle] of [[-20, 455, -0.5], [-327, 1756, 0.12], [-981, 1031, -0.42]]) {
    for (let i = 0; i < 12; i++) {
      const x = (i % 6 - 2.5) * 6.5, z = (i < 6 ? -6 : 6);
      const base = site(cx + x * Math.cos(angle) + z * Math.sin(angle),
        cz - x * Math.sin(angle) + z * Math.cos(angle), angle);
      if (!base) continue;
      if (i % 3 === 0) {
        events.add(base, ivory, 0, 0.99, 0, 2.46, 2.73, 5.81);
        events.add(base, glass, 0, 1.72, 0, 2.48, 0.61, 4.12);
      } else {
        for (const side of [-1, 1]) events.add(base, coats[i % coats.length], side * 0.74, 0.63, 0,
          2.23, 0.1, 3.65, 0, -side * 0.77);
        events.add(base, '#444b47', 0, 0.18, 0, 1.7, 0.89, 3.56);
      }
    }
  }
  const built = structures.finish(), windows = panes.finish();
  if (built) weathered(built.material, true);
  if (windows) windows.material = glazing(2.2, 'vRise.x');
  const fleet = lorries.finish();
  ownColours(fleet);
  if (fleet) {
    // Lettering on both flanks of every trailer, in a grey that reads on any coat.
    const artwork = document.createElement('canvas');
    artwork.width = 1024;
    artwork.height = 256;
    const pen = artwork.getContext('2d')!;
    pen.font = 'italic 900 170px Arial';
    pen.textAlign = 'center';
    pen.fillStyle = '#8b9094';
    pen.fillText('FormulaRL', 512, 180, 900);
    pen.fillStyle = '#e0531f';
    pen.fillRect(70, 218, 880, 14);
    const map = new T.CanvasTexture(artwork);
    map.colorSpace = T.SRGBColorSpace;
    map.anisotropy = 8;
    const flank = new T.PlaneGeometry(8.4, 2.1).translate(-1.3, 2.45, 1.29);
    const lettering = new T.InstancedMesh(mergeGeometries([flank, flank.clone().rotateY(Math.PI).translate(-2.6, 0, 0)]),
      new T.MeshStandardMaterial({ map, alphaTest: 0.4, roughness: 0.4 }), fleet.count);
    lettering.instanceMatrix.copy(fleet.instanceMatrix);
    operations.add(lettering);
  }
  ownColours(cars.finish());
  events.finish();
  wheels.finish();
  service.finish();
}

export function pitStraight(road: Float32Array, materials: ReturnType<typeof tracksideMaterials>, operations: T.Group) {
  const group = new T.Group();
  const wall = instanceBatch(group, 'Illustrative pit wall and start lights');
  const consoles = instanceBatch(operations, 'Pit wall timing stations');
  const wire = fixtures(materials);
  const local = new T.Matrix4().makeRotationY(heading);
  const edge: T.Vector3[] = [];
  const inverse = new T.Matrix4().makeRotationY(-heading);
  for (let row = 0; row < 182; row++) {
    edge.push(new T.Vector3().fromArray(road, (row * 7 + 6) * 6).applyMatrix4(inverse));
  }
  function height(z: number) {
    const j = edge.findIndex(p => p.z <= z);
    if (j <= 0) return edge[0].y;
    const a = edge[j - 1], b = edge[j];
    return T.MathUtils.lerp(a.y, b.y, (z - a.z) / (b.z - a.z));
  }
  const fence: T.Vector3[] = [];
  const along = new T.Matrix4().makeRotationY(heading + Math.atan(4 / 248));
  for (let i = 0; i <= 62; i++) {
    const z = -53 - i * 4, x = -15.35 - i * 4 / 62, y = height(z);
    fence.push(new T.Vector3(x, y + 0.39, z).applyMatrix4(local));
    if (i === 62) break;
    const p = new T.Vector3(x - 2 / 62, (y + height(z - 4)) / 2, z - 2).applyMatrix4(local);
    along.setPosition(p);
    const slope = Math.atan((height(z - 4) - y) / 4);
    wall.add(along, i % 2 ? '#c1beb3' : '#b5b4ab', 0, -0.86, 0, 0.46, 3.89, 4.01, slope);
    wall.add(along, '#555f62', 0, 1.12, 0, 0.51, 0.095, 4.01, slope);
    wall.add(along, '#38434a', -0.232, 0.35, 0, 0.025, 0.32, 3.99, slope);
    if (i % 5 === 3 && i > 18 && i < 59 && i !== 33) {
      const desk = (color: string, x: number, y: number, z: number, w: number, h: number, d: number) =>
        consoles.add(along, color, x, y, z, w, h, d, slope);
      desk('#232c33', 1.1, -0.83, 0, 1.72, 2.16, 4.9);
      desk('#33404a', 0.67, 0.72, 0, 0.71, 1.02, 4.8);
      desk('#adb4af', 0.89, 1.24, 0, 0.93, 0.06, 4.8);
      desk('#1b2428', 1.05, 2.67, 0, 2.04, 0.14, 5.1);
      desk('#bcd949', 2.08, 2.64, 0, 0.04, 0.09, 5.12);
      for (const end of [-2.32, 2.32]) desk('#566069', 0.53, 1.86, end, 0.09, 1.56, 0.09);
      for (let j = -2; j <= 2; j++) {
        desk('#10171b', 0.61, 1.56, j * 0.88, 0.13, 0.59, 0.82);
        desk('#365265', 0.69, 1.56, j * 0.88, 0.03, 0.49, 0.72);
        desk('#192228', 1.65, 0.61, j * 0.88, 0.45, 0.74, 0.5);
        desk('#303943', 1.88, 1.12, j * 0.88, 0.1, 0.59, 0.5);
      }
    }
  }
  wire.fence(fence);
  group.add(wire.finish());

  const y = height(-181);
  const steel = '#424b52', dark = '#1b2328';
  for (const x of [-39, -17]) {
    wall.add(local, steel, x, y + 2.6, -181, 0.54, 8.6, 0.83);
    wall.add(local, '#9d9c93', x, y - 0.36, -181, 1.04, 2.45, 1.52);
  }
  for (const level of [6.25, 7.35]) wall.add(local, steel, -28, y + level, -181, 22.65, 0.16, 0.88);
  for (let i = 0; i < 22; i++) {
    wall.add(local, '#899599', -38.5 + i, y + 6.8, -181, 1.5, 0.1, 0.17, 0, i % 2 ? 0.82 : -0.82);
  }
  for (let i = -2; i <= 2; i++) {
    wall.add(local, dark, -27.5 + i * 0.58, y + 5.94, -180.56, 0.51, 1.3, 0.42);
    for (let lamp = 0; lamp < 3; lamp++) {
      wall.add(local, '#721c1a', -27.5 + i * 0.58, y + 5.56 + lamp * 0.38, -180.34, 0.275, 0.275, 0.06);
    }
  }
  consoles.finish();
  const cast = wall.finish();
  if (cast) weathered(cast.material);
  return group;
}

