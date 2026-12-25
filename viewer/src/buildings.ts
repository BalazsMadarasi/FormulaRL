import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { instanceBatch } from './fixtures';
import { glazing, weathered } from './materials';
import { dressCrowd, spectator } from './traffic';

export interface Imagery {
  file: string;
  bounds?: [number, number, number, number];
  viewToUv: [number[], number[]];
  cover?: boolean; // A map of the land cover instead of a photograph.
}

export interface Vegetation {
  file: string;
  count: number;
}

export interface Structure {
  name: string;
  kind: 'pits' | 'grandstand';
  width: number;
  height: number;
  roof: string;
  sections: number[][];
  trackSide: number;
}

// The sections were levelled one by one. Lay them on a common gradient instead,
// which keeps the rooflines continuous, and shear so that uprights stay plumb.
function placement({ sections }: Structure) {
  const n = sections.length, middle = (n - 1) / 2, mean = sections.reduce((sum, s) => sum + s[1], 0) / n;
  const rise = sections.reduce((sum, s, i) => sum + (i - middle) * (s[1] - mean), 0)
    / Math.max(1, sections.reduce((sum, _, i) => sum + (i - middle) ** 2, 0));
  return sections.map(([x, , z, angle, length], i) => {
    const base = new T.Matrix4().makeRotationY(angle).setPosition(x, mean + (i - middle) * rise, z);
    base.elements[9] = rise / length;
    return base;
  });
}

// All garage identifiers share a single texture and draw call. Numbering
// denotes the rendered bays and makes no claim about team assignments.
function garageSigns(group: T.Group, pits: Structure, place: string) {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#202931';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#f3f4ea';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = 'bold 43px Arial';
  const signs: T.BufferGeometry[] = [];
  const bases = placement(pits);
  for (const [i, [, , , , length]] of pits.sections.entries()) {
    const base = bases[i];
    for (let bay = 0; bay < 3; bay++) {
      const n = i * 3 + bay, u = n % 8, v = Math.floor(n / 8);
      ctx.fillText(String(n + 1).padStart(2, '0'), u * 128 + 64, v * 64 + 34);
      const sign = new T.PlaneGeometry(1.05, 0.525);
      const uv = sign.attributes.uv;
      for (let j = 0; j < uv.count; j++) uv.setXY(j, (u + uv.getX(j)) / 8, (7 - v + uv.getY(j)) / 8);
      signs.push(sign.rotateY(pits.trackSide * Math.PI / 2)
        .translate(pits.trackSide * (pits.width / 2 + 0.63), 3.93, (bay - 1) * length / 3).applyMatrix4(base));
    }
    if (i === pits.sections.length - 1) {
      ctx.font = 'italic bold 90px Arial';
      ctx.fillText(`FormulaRL   /   ${place.split('-')[0].toUpperCase()}`, 512, 411, 1000);
      const sign = new T.PlaneGeometry(9.6, 1.37);
      const uv = sign.attributes.uv;
      for (let j = 0; j < uv.count; j++) uv.setY(j, (uv.getY(j) * 144 + 29) / 512);
      signs.push(sign.translate(0, 4.23, length / 2 + 0.13).applyMatrix4(base));
    }
  }
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  const labels = new T.Mesh(mergeGeometries(signs), new T.MeshStandardMaterial({ map }));
  labels.name = 'Illustrative garage identifiers';
  group.add(labels);
}

// Hoardings along the front of a grandstand, one texture for all panels.
function hoardings(group: T.Group, stand: Structure, place: string, corners: string[]) {
  const canvas = document.createElement('canvas');
  canvas.width = 2048;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const [i, [back, ink, text]] of [['#0d1f45', '#eef0ea', 'FormulaRL'], ['#e9e8e1', '#1d2126', place],
    ['#c9481f', '#f4f2ea', 'FormulaRL'], ['#23272b', '#d7d9d3', corners.join(' · ') || place]].entries()) {
    ctx.fillStyle = back;
    ctx.fillRect(0, i * 128, 2048, 128);
    ctx.fillStyle = ink;
    ctx.font = `italic 900 ${i === 3 ? 62 : 92}px Arial`;
    for (const x of i === 3 ? [1024] : [512, 1536]) ctx.fillText(text, x, i * 128 + 68, 950);
  }
  const panels = placement(stand).map((base, i) => {
    const panel = new T.PlaneGeometry(stand.sections[i][4] - 0.12, 0.72), uv = panel.attributes.uv;
    for (let j = 0; j < uv.count; j++) uv.setY(j, (3 - i % 4 + uv.getY(j)) / 4);
    return panel.rotateY(stand.trackSide * Math.PI / 2)
      .translate(stand.trackSide * (stand.width / 2 + 0.025), 0.28, 0).applyMatrix4(base);
  });
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 8;
  group.add(new T.Mesh(mergeGeometries(panels), new T.MeshStandardMaterial({ map, roughness: 0.55 })));
}

export function buildings(definitions: Structure[], operations: T.Group, raceWeekend: T.Group,
                          activityTime: { value: number }, place: string, corners: string[]) {
  const group = new T.Group();
  const concrete = '#a9a79d', steel = '#3b4044', fascia = '#cfcec6', shadow = '#1f2326';
  const people = spectator();
  const flags: T.Matrix4[] = [];
  type Batch = T.InstancedMesh<T.BufferGeometry, T.MeshStandardMaterial>;
  const stands: { center: T.Vector3; seats: Batch; rows: Batch; spectators: Batch }[] = [];
  for (const definition of definitions) {
    const { name, kind, width, height, roof, sections, trackSide: side } = definition;
    const batch = instanceBatch(group, name);
    const seats = instanceBatch(group, name + ' seats');
    const rows = instanceBatch(group, name + ' distant rows');
    const equipment = instanceBatch(operations, name + ' equipment');
    const tyres = instanceBatch(operations, name + ' tyre stacks', new T.CylinderGeometry(0.5, 0.5, 1, 16));
    const crowd = instanceBatch(raceWeekend, name + ' spectators', people);
    const shirts = ['#d9d8d2', '#23262b', '#7e8489', '#1f2f4c', '#e4e2da', '#a8302b',
      '#4c5a48', '#c0672a', '#33363c', '#5f7690', '#b9ad97', '#16181b', '#6d2a2a', '#c9ccd0', '#39505f', '#8d8a80'];
    const windows: T.Matrix4[] = [];
    const face = side * width / 2;
    const stand = kind === 'grandstand';
    const bases = placement(definition);
    function person(base: T.Matrix4, px: number, py: number, pz: number, seed: number) {
      const size = 0.92 + 0.16 * (seed * 17 % 1);
      crowd.add(base.clone().multiply(new T.Matrix4().makeRotationY((side < 0 ? Math.PI : 0) + 0.7 * (seed * 31 % 1 - 0.5))
        .setPosition(px, py, pz)), shirts[Math.floor(seed * 7919) % shirts.length], 0, 0, 0, size, size, size, 0, 0.16 * (seed * 53 % 1) - 0.12);
    }
    for (const [index, [, , , , length]] of sections.entries()) {
      const base = bases[index];
      function part(color: string, px: number, py: number, pz: number, w: number, h: number, l: number, roll = 0) {
        batch.add(base, color, px, py, pz, w, h, l, 0, roll);
      }
      function glass(px: number, py: number, pz: number, w: number, h: number, l: number) {
        windows.push(base.clone().multiply(new T.Matrix4().makeTranslation(px, py, pz).scale(new T.Vector3(w, h, l))));
      }
      if (stand) {
        const run = width * 0.87 / 18, rise = height * 0.031;
        const back = -side * width * 0.44;
        const access = index % 3 === 1;
        const landing = 0.76 + 17 * rise;
        if (access) {
          // Keep the rear doorway clear above the top row. A short
          // recessed passage connects the stair landing to the aisle.
          part(steel, back, landing / 2 - 2, 0, 0.45, landing + 4, length);
          const opening = -length / 2 + 1.35;
          part(steel, back, landing + 1.16, -length / 2 + 0.17, 0.45, 2.32, 0.34);
          part(steel, back, landing + 1.16, 1.17, 0.45, 2.32, length - 2.34);
          part(steel, back, landing + 2.52, 0, 0.45, 0.4, length);
          part(fascia, back - side * 0.7, landing + 2.29, opening, 1.84, 0.14, 2.61);
          part('#508057', back - side * 0.25, landing + 2.51, opening, 0.1, 0.3, 1.1);
        } else {
          part(steel, back, height * 0.28, 0, 0.45, height * 1.37, length);
        }
        for (const k of [-1, 0, 1]) {
          part('#69767a', back - side * 0.24, 0.4, length * 0.29 * k, 0.24, 8.86, 0.15);
        }
        part(concrete, face - side * 0.53, -1.68, 0, 1.08, 4.8, length);
        for (let row = 0; row < 18; row++) {
          const top = 0.76 + row * rise;
          const center = side * (width * 0.435 - run * (row + 0.5));
          part('#8b8a83', center, top / 2 - 1.75, 0, run + 0.006, top + 3.5, length);
          const seat = (index + Math.floor(row / 6)) % 3 === 0 ? '#4b5f6d' : '#2b3d4a';
          const aisle = access && row === 17 ? 1.56 : 0;
          const count = Math.floor((length - 1.54 - aisle) / 0.52);
          rows.add(base, seat, center, top + 0.26, aisle / 2, 0.5, 0.24, count * 0.52);
          for (let j = 0; j < count; j++) {
            const at = (j - (count - 1) / 2) * 0.52 + aisle / 2;
            seats.add(base, seat, center, top + 0.21, at, 0.49, 0.12, 0.48);
            seats.add(base, seat, center - side * 0.24, top + 0.38, at, 0.095, 0.44, 0.48);
            const seed = Math.abs(Math.sin(17 + index * 1000 + row * 32 + j) * 43758.5453) % 1;
            if (seed < 0.19) continue;
            person(base, center - side * 0.05, top + 0.3, at, seed);
          }
          part(concrete, center - side * run / 4, top + rise / 4, length / 2 - 0.37, run / 2, rise / 2, 0.74);
          if (row % 3 === 0) part(steel, center, top + 0.5, length / 2 - 0.73, 0.065, 1.05, 0.065);
        }
        part(fascia, 0, 1.77 + 8.5 * rise, length / 2 - 0.73, Math.hypot(run, rise) * 18,
          0.061, 0.061, -side * Math.atan2(rise, run));
        for (const y of [1.32, 1.81]) part(steel, face - side * 0.17, y, 0, 0.055, 0.055, length);
        for (const k of [-1, 0, 1]) part(steel, face - side * 0.17, 1.25, length * 0.34 * k, 0.063, 1.18, 0.063);
        // Paired roof chords, knee braces and longitudinal purlins.
        for (const sign of [-1, 1]) {
          part(steel, sign * width * 0.4, height / 2 - 0.3, length * 0.46, 0.27, height + 0.6, 0.29);
          part(steel, sign * width * 0.35, height - 1.46, length * 0.46, 3.45, 0.17, 0.22, -sign * 0.64);
          part(steel, sign * width * 0.21, height - 0.29, 0, 0.17, 0.28, length);
        }
        for (const level of [0.24, 0.91]) part(steel, 0, height - level, length * 0.46, width, 0.14, 0.2);
        for (let i = 0; i < 12; i++) part(steel, width * ((i + 0.5) / 12 - 0.5),
          height - 0.57, length * 0.46, Math.hypot(width / 12, 0.67), 0.078, 0.105, i % 2 ? 0.32 : -0.32);
        if (index % 2 === 0) {
          part(steel, face * 0.66, height + 1.8, 0, 0.075, 3.8, 0.075);
          flags.push(base.clone().multiply(new T.Matrix4().makeTranslation(face * 0.66, height + 2.92, 0))
            .multiply(new T.Matrix4().makeRotationY(-Math.PI / 2)));
        }
        // Rear stair flights and landings give the raked stands an accessible back.
        if (access) {
          const rear = -side * (width / 2 + 1.5);
          part(concrete, rear + side, landing - 0.13, -4.5, 4.65, 0.26, 2.1);
          for (const z of [-5.4, -3.64]) {
            for (const k of [-1, 1]) part(steel, rear + k, landing / 2 - 2, z, 0.19, landing + 4, 0.19);
          }
          for (const k of [-1, 0, 1]) part(steel, rear + side + k * 2.27, landing + 0.5, -5.43, 0.08, 1.05, 0.08);
          for (const h of [0.51, 1]) part(fascia, rear + side, landing + h, -5.43, 4.61, 0.065, 0.065);
          for (let j = 0; j < 30; j++) {
            const step = landing * (30 - j) / 30;
            part(concrete, rear, step - 0.1, -3.48 + j * 0.29, 2.3, 0.2, 0.3);
            if (j === 15 || j === 29) part(steel, rear, step / 2 - 2, -3.48 + j * 0.29, 1.91, step + 3.65, 0.24);
            if (j % 4 === 0) part(steel, -side * (width / 2 + 2.6), step + 0.5, -3.48 + j * 0.29, 0.06, 1, 0.06);
          }
          batch.add(base, steel, -side * (width / 2 + 2.6), landing / 2 + 1, 0.87,
            0.07, 0.07, Math.hypot(landing, 8.7), Math.atan2(landing, 8.7));
          for (const k of [-1, 1]) batch.add(base, steel, rear + k, landing / 2 - 0.32, 0.87,
            0.15, 0.36, Math.hypot(landing, 8.7), Math.atan2(landing, 8.7));
        }
      } else {
        // Set the lower storey back to leave a deep opening under each bay.
        part(concrete, -side * 2.1, -0.13, 0, width - 4.2, 7.6, length);
        part(fascia, 0, (height + 3.61) / 2, 0, width, height - 3.61, length);
        part(steel, face, 3.93, 0, 1.22, 0.66, length);
        part(shadow, face, 3.5, 0, 2.58, 0.2, length);
        part('#b5d337', face + side * 0.64, 4.31, 0, 0.09, 0.094, length);
        part(steel, face, 5.19, 0, 1.35, 0.18, length);
        part(steel, face, 7.8, 0, 1.18, 0.17, length);
        glass(face + side * 0.06, 6.5, 0, 0.15, 2.34, length - 0.23);
        for (let i = -5; i <= 5; i++) {
          part(steel, face + side * 0.18, 6.5, length * i / 10.1, 0.19, 2.41, 0.095);
        }
        // Guests along the balcony rail.
        for (let i = 0; i < 9; i++) {
          const seed = Math.abs(Math.sin(91 + index * 57.3 + i * 12.7) * 43758.5453) % 1;
          if (seed > 0.4) person(base, face + side * 1.2, 5.62, (i - 4.2 + seed) * length / 10, seed);
        }
        // Hospitality deck, balustrades, projecting roof and rear service gallery.
        part(concrete, face + side * 0.92, 5.14, 0, 1.86, 0.19, length);
        part(shadow, face + side * 0.98, 7.84, 0, 2.1, 0.18, length);
        for (const h of [5.42, 5.8, 6.24]) part(steel, face + side * 1.79, h, 0, 0.058, 0.055, length);
        for (let j = -5; j < 5; j++) part(steel, face + side * 1.79, 5.74, j * length / 10, 0.065, 1.08, 0.065);
        glass(-face, 6.42, 0, 0.12, 2.54, length - 0.3);
        part(steel, -face - side * 0.74, 4.12, 0, 1.6, 0.21, length);
        for (let j = -1; j <= 1; j++) {
          part(steel, -face, 1.82, j * length / 3, 0.14, 3.68, 4.6);
          part('#899394', -face - side * 0.09, 1.77, j * length / 3, 0.08, 3.49, 4.39);
          part(shadow, -face - side * 0.14, 1.94, j * length / 3, 0.03, 0.52, 4.2);
          part(steel, -face - side * 0.12, 4.05, j * length / 3 + 2.9, 0.21, 8.3, 0.18);
        }
        if (index % 4 === 1) {
          part(steel, 3, height + 2.1, 0, 0.12, 4.2, 0.12);
          part(fascia, 3, height + 3.6, 0, 0.27, 1.5, 0.3);
        }
        for (const k of [-1, 1]) {
          const end = k * (length / 2 - 0.09);
          part(concrete, face - side * 2, -0.23, end, 4.4, 7.54, 0.18);
          if (index !== (k < 0 ? 0 : sections.length - 1)) continue;
          glass(0, 6.48, end + k * 0.13, width * 0.94, 2.29, 0.17);
          part(steel, 0, 5.18, end, width, 0.2, 0.82);
          for (let j = -5; j <= 5; j++) part(steel, j * width * 0.09, 6.48, end + k * 0.22, 0.13, 2.32, 0.16);
          for (const j of [-1, 0, 1]) part(steel, j * width * 0.28, 1.4, end + k * 0.12, width * 0.21, 3.3, 0.14);
        }
        for (let bay = 0; bay < 3; bay++) {
          const mid = length * (bay - 1) / 3;
          const bayWidth = length / 3;
          part(shadow, face - side * 4.14, 1.68, mid, 0.15, 3.48, bayWidth - 0.14);
          part('#414b51', face - side * 2.1, -0.54, mid, 4.23, 1.04, bayWidth);
          part('#bdc6c5', face - side * 1.15, 3.28, mid, 0.21, 0.08, bayWidth * 0.66);
          part(steel, face - side * 2, 3.44, mid, 4.2, 0.25, bayWidth);
          part(concrete, face - side * 2.02, 0.94, mid - bayWidth / 2 + 0.15, 4.58, 5.1, 0.32);
          part(steel, face + side * 0.22, 1.51, mid - bayWidth / 2 + 0.15, 0.18, 4.07, 0.36);
          const drop = (index + bay) % 4 === 1 ? 2.78 : 0.49;
          part('#717d82', face - side * 0.34, 3.37 - drop / 2, mid, 0.085, drop, bayWidth - 0.31);
          for (let h = 0.3; h < drop; h += 0.31) {
            part(steel, face - side * 0.29, 3.37 - h, mid, 0.023, 0.025, bayWidth - 0.31);
          }
          part(shadow, face - side * 0.33, 3.37 - drop, mid, 0.11, 0.088, bayWidth - 0.31);
          if (drop > 1) continue;
          const accent = ['#c4de38', '#47b4ba', '#e37245', '#d2d6d3'][index % 4];
          const kit = (color: string, depth: number, h: number, at: number, w: number, dy: number, d: number) =>
            equipment.add(base, color, face - side * depth, h, mid + at, w, dy, d);
          kit(accent, 4.02, 2.41, 0, 0.06, 0.12, 5.92);
          kit('#7a868a', 3.68, 0.49, 0, 0.72, 0.97, 5.49);
          kit('#c1c6be', 3.64, 1.02, 0, 0.86, 0.08, 5.62);
          for (const j of [-1, 0, 1]) {
            kit('#182028', 3.81, 1.74, 1.59 * j, 0.19, 0.83, 1.45);
            kit('#385368', 3.7, 1.74, 1.59 * j, 0.04, 0.72, 1.34);
            for (let k = 0; k < 4; k++)
              kit(k === 0 ? accent : '#72a9ac', 3.66, 1.97 - k * 0.14, j * 1.59 - 0.14, 0.02, 0.038, 1 - k * 0.16);
            kit('#252d35', 3.3, 0.53, j * 1.76, 0.06, 0.86, 1.67);
            for (const h of [0.34, 0.57, 0.8]) kit('#9da7a9', 3.25, h, j * 1.76, 0.06, 0.04, 1.54);
          }
          for (const k of [-1, 1]) {
            kit('#eafaff', 2, 3.24, k * 1.83, 3.1, 0.07, 0.16);
            kit(accent, 1.95, 1.18, k * 2.89, 3.66, 0.18, 0.05);
          }
          const flip = bay === 1 ? -1 : 1;
          for (let j = 0; j < 3; j++) {
            const tx = face - side * 1.42, tz = mid + 2.18 * flip;
            tyres.add(base, '#191b22', tx, 0.17 + j * 0.35, tz, 0.74, 0.34, 0.74);
            tyres.add(base, accent, tx, 0.26 + j * 0.35, tz, 0.75, 0.022, 0.75);
          }
          kit('#252930', 1.24, 0.51, -2.13 * flip, 0.66, 0.86, 1.08);
          kit(accent, 1.24, 0.96, -2.13 * flip, 0.7, 0.08, 1.12);
          for (const h of [0.32, 0.51, 0.7]) kit('#cad0cb', 0.89, h, -2.13 * flip, 0.03, 0.04, 0.99);
          if (bay === 1) {
            kit(steel, -2.34, 3.21, 2.51, 5.24, 0.22, 0.22);
            kit(accent, -4.67, 3.21, 2.51, 0.68, 0.24, 0.24);
            kit(shadow, -4.88, 2.56, 2.51, 0.053, 1.28, 0.053);
          }
        }
        part(steel, -side * 2, height + 0.46, 0, 3.8, 0.68, 6.3);
        for (const k of [-1, 0, 1]) part('#8f999c', -side * 2, height + 0.86, k * 2, 3.45, 0.18, 1.63);
        for (let vent = -6; vent <= 6; vent++) {
          part('#424a4d', -side * 2, height + 0.97, vent * 0.43, 3.22, 0.055, 0.16);
        }
        for (const x of [-7, 7]) {
          part('#939b99', x, height + 0.24, 0, 0.28, 0.2, length);
          part('#686f70', x + 0.18, height + 0.16, 0, 0.09, 0.08, length);
        }
        for (const k of [-1, 1]) part(fascia, face * k, height + 0.24, 0, 0.18, 0.54, length);
      }
      part(roof, 0, height, 0, width * 1.025, 0.31, length + 0.03);
      part(fascia, side * width * 0.514, height - 0.07, 0, 0.14, 0.54, length);
    }
    const structure = batch.finish();
    if (structure) weathered(structure.material);
    if (stand) hoardings(group, definition, place, corners);
    equipment.finish();
    tyres.finish();
    const spectators = crowd.finish();
    const individual = seats.finish(), distant = rows.finish();
    if (individual && distant && spectators) {
      stands.push({ center: individual.boundingSphere!.center, seats: individual, rows: distant, spectators });
    }
    if (spectators) dressCrowd(spectators, activityTime);
    if (windows.length) {
      const panes = new T.InstancedMesh(new T.BoxGeometry(), glazing(2.4, 'vRise.x'), windows.length);
      panes.name = name + ' glazing';
      windows.forEach((transform, i) => panes.setMatrixAt(i, transform));
      group.add(panes);
      garageSigns(group, definition, place);
    }
  }
  if (flags.length) {
    const cloth = new T.MeshStandardMaterial({ side: T.DoubleSide });
    cloth.onBeforeCompile = shader => {
      shader.uniforms.activityTime = activityTime;
      shader.vertexShader = 'uniform float activityTime;\n' + shader.vertexShader.replace('#include <begin_vertex>', `
        #include <begin_vertex>
        float phase = 4.7 * position.x - 3.3 * activityTime + float(gl_InstanceID);
        transformed.z += position.x * (0.11 * sin(phase) + 0.06 * cos(phase + position.y));
        transformed.y -= 0.04 * position.x * (1.0 + cos(phase));
      `);
    };
    const mesh = new T.InstancedMesh(new T.PlaneGeometry(2.15, 1.24, 10, 3).translate(1.075, 0, 0), cloth, flags.length);
    flags.forEach((transform, i) => {
      mesh.setMatrixAt(i, transform);
      mesh.setColorAt(i, new T.Color(['#c2df4c', '#404956', '#e3e3da'][i % 3]));
    });
    raceWeekend.add(mesh);
  }
  function updateStands(eye: T.Vector3) {
    for (const stand of stands) {
      const d = eye.distanceToSquared(stand.center);
      stand.seats.visible = d < 330 ** 2;
      stand.rows.visible = !stand.seats.visible;
      stand.spectators.visible = d < 580 ** 2;
      stand.rows.material.color.setHex(raceWeekend.visible && !stand.spectators.visible ? 0xbcb1ac : 0xffffff);
    }
  }
  return { group, updateStands };
}
