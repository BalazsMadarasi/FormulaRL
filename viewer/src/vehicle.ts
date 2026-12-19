import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

type Point = [number, number, number];
type Section = [z: number, x: number, y: number, halfWidth: number, halfHeight: number];
const lime = '#b7df29', black = '#20262b', graphite = '#353e44', recess = '#101418';
const metal = '#adb9c2', ivory = '#e8ede7', orange = '#ff6635';

// Construct rounded sections in the car frame (+Z aft). Interpolating the
// dimensions separately lets the shoulders and waist follow different curves.
function loft(sections: Section[], exponent = 0.68, segments = 24) {
  const shape = (x: number) => Math.sign(x) * Math.pow(Math.abs(x), exponent);
  const positions: number[] = [], indices: number[] = [];
  const steps = (sections.length - 1) * 3;
  const curves = [1, 2, 3, 4].map(axis => new T.SplineCurve(
    sections.map((s, i) => new T.Vector2(i, s[axis]))));
  for (let i = 0; i <= steps; i++) {
    const row = Math.min(Math.floor(i / 3), sections.length - 2);
    const z = T.MathUtils.lerp(sections[row][0], sections[row + 1][0], i / 3 - row);
    const [x, y, w, h] = curves.map(curve => curve.getPoint(i / steps).y);
    for (let j = 0; j < segments; j++) {
      const t = j * Math.PI * 2 / segments;
      positions.push(x + w * shape(Math.cos(t)), y + h * shape(Math.sin(t)), z);
      if (i === steps) continue;
      const a = i * segments + j, b = i * segments + (j + 1) % segments;
      indices.push(a, b, a + segments, b, b + segments, a + segments);
    }
  }
  // Duplicate the end rings to retain a sharp lip on intakes and outlets.
  for (const end of [0, steps]) {
    const first = positions.length / 3;
    positions.push(...positions.slice(end * segments * 3, (end + 1) * segments * 3));
    for (let j = 1; j < segments - 1; j++) {
      if (end) indices.push(first, first + j, first + j + 1);
      else indices.push(first, first + j + 1, first + j);
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  g.setIndex(indices);
  g.computeVertexNormals();
  return g;
}

function rod(a: Point, b: Point, radius: number, end = radius) {
  const start = new T.Vector3(...a), delta = new T.Vector3(...b).sub(start);
  const g = new T.CylinderGeometry(end, radius, delta.length(), 8);
  const center = start.addScaledVector(delta, 0.5);
  return g.applyQuaternion(new T.Quaternion().setFromUnitVectors(
    new T.Vector3(0, 1, 0), delta.normalize())).translate(center.x, center.y, center.z);
}

function tube(path: Point[], radius: number, steps = 20) {
  return new T.TubeGeometry(new T.CatmullRomCurve3(path.map(p => new T.Vector3(...p))), steps, radius, 10);
}

function oval(center: Point, radii: Point) {
  return new T.SphereGeometry(1, 24, 14).scale(...radii).translate(...center);
}

// Bevelled plate in the YZ plane. Shape coordinates are [longitudinal, height].
function plate(x: number, thickness: number, outline: number[][]) {
  const shape = new T.Shape(outline.map(([z, y]) => new T.Vector2(-z, y)));
  return new T.ExtrudeGeometry(shape, {
    depth: thickness, bevelThickness: 0.003, bevelSize: 0.003, bevelSegments: 2,
  }).rotateY(Math.PI / 2).translate(x - thickness / 2, 0, 0);
}

// A small sky/ground radiance map gives the paint and metal a horizon
// reflection without rendering the circuit into a cube camera each frame.
function materials() {
  const finish = (roughness: number, metalness: number, envMapIntensity: number) =>
    new T.MeshStandardMaterial({ vertexColors: true, roughness, metalness, envMapIntensity });
  return {
    paint: finish(0.28, 0.19, 0.56),
    carbon: finish(0.48, 0.26, 0.24),
    alloy: finish(0.31, 0.72, 0.67),
    rubber: finish(0.83, 0.0, 0.085),
    visor: finish(0.15, 0.58, 0.73),
    lamps: new T.MeshBasicMaterial({ vertexColors: true }),
  };
}

type Finishes = ReturnType<typeof materials>;

// Only the pivots, rolling assemblies and steering wheel need independent
// transforms. Bake local transforms and colours into all other parts.
function assembly(target: T.Group) {
  const batches = new Map<T.Material, T.BufferGeometry[]>();
  function add(material: T.Material, color: string, geometry: T.BufferGeometry) {
    const g = geometry.index ? geometry.toNonIndexed() : geometry;
    g.deleteAttribute('uv');
    const rgb = new T.Color(color);
    const colors = new Float32Array(g.attributes.position.count * 3);
    for (let i = 0; i < colors.length; i += 3) rgb.toArray(colors, i);
    g.setAttribute('color', new T.BufferAttribute(colors, 3));
    if (!batches.has(material)) batches.set(material, []);
    batches.get(material)!.push(g);
  }
  function box(material: T.Material, color: string, center: Point, size: Point, pitch = 0) {
    add(material, color, new T.BoxGeometry(...size).rotateX(pitch).translate(...center));
  }
  function finish() {
    for (const [material, geometries] of batches) {
      const mesh = new T.Mesh(mergeGeometries(geometries), material);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      target.add(mesh);
    }
  }
  return { add, box, finish };
}

type Parts = ReturnType<typeof assembly>;

function lettering(text: string, color: string, size = 94) {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = color;
  ctx.font = 'italic 900 ' + size + 'px Arial';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 256, 68, 495);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  return new T.MeshStandardMaterial({ map, alphaTest: 0.38, roughness: 0.5 });
}

// Crop the decal directly from the curved skin. The small depth bias avoids
// coplanar flicker without a flat sign hovering over the sidepod.
function decal(parent: T.Group, source: T.BufferGeometry, material: T.Material,
               project: (x: number, y: number, z: number) => [number, number] | null) {
  const g = source.clone();
  const uv = new Float32Array(g.attributes.position.count * 2);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const coords = project(p.getX(i), p.getY(i), p.getZ(i));
    uv.set(coords ?? [-10, -10], i * 2);
  }
  const indices = g.index!.array;
  const kept: number[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    const tri = [indices[i], indices[i + 1], indices[i + 2]];
    if (tri.some(j => uv[j * 2] === -10)) continue;
    if ([0, 1].some(k => tri.every(j => uv[j * 2 + k] < 0) || tri.every(j => uv[j * 2 + k] > 1))) continue;
    kept.push(...tri);
  }
  g.setIndex(kept);
  g.setAttribute('uv', new T.BufferAttribute(uv, 2));
  material.polygonOffset = true;
  material.polygonOffsetFactor = -1;
  material.polygonOffsetUnits = -2;
  parent.add(new T.Mesh(g, material));
}

function bodywork(shell: T.Group, { add, box }: Parts, m: Finishes, raceNumber: T.Material) {
  const nose = loft([
    [-2.49, 0, 0.194, 0.043, 0.024], [-2.445, 0, 0.213, 0.079, 0.051],
    [-2.26, 0, 0.259, 0.096, 0.077], [-1.94, 0, 0.343, 0.125, 0.104],
    [-1.57, 0, 0.433, 0.166, 0.142], [-1.16, 0, 0.477, 0.217, 0.179],
    [-0.88, 0, 0.484, 0.259, 0.202], [-0.63, 0, 0.464, 0.288, 0.229],
    [-0.53, 0, 0.446, 0.293, 0.211],
  ]);
  add(m.paint, lime, nose);
  decal(shell, nose, raceNumber, (x, y, z) =>
    y > 0.45 ? [0.5 - x / 0.53, 0.5 + (z + 1.48) / 0.26] : null);
  add(m.carbon, black, loft([
    [-1.27, 0, 0.316, 0.17, 0.078], [-0.87, 0, 0.25, 0.26, 0.16],
    [-0.46, 0, 0.296, 0.327, 0.226], [0.28, 0, 0.311, 0.335, 0.239],
    [0.82, 0, 0.278, 0.275, 0.2], [1.73, 0, 0.265, 0.174, 0.14],
  ], 0.52));
  // Engine spine, intake and tail.
  add(m.paint, lime, loft([
    [0.284, 0, 0.617, 0.267, 0.232], [0.42, 0, 0.64, 0.308, 0.314],
    [0.64, 0, 0.586, 0.298, 0.327], [0.99, 0, 0.504, 0.254, 0.261],
    [1.34, 0, 0.435, 0.185, 0.183], [1.73, 0, 0.395, 0.105, 0.119],
  ]));
  add(m.carbon, black, loft([
    [0.327, 0, 0.997, 0.138, 0.126], [0.42, 0, 0.991, 0.15, 0.138],
    [0.66, 0, 0.904, 0.116, 0.136], [1.08, 0, 0.723, 0.07, 0.086],
    [1.52, 0, 0.524, 0.03, 0.046],
  ]));
  add(m.paint, lime, oval([0, 1.005, 0.326], [0.131, 0.114, 0.025]));
  add(m.rubber, recess, oval([0, 1.005, 0.312], [0.109, 0.093, 0.022]));
  box(m.carbon, graphite, [0, 1, 0.287], [0.012, 0.19, 0.014]);
  add(m.paint, lime, plate(0, 0.014, [[0.56, 1.052], [1.51, 0.758], [1.61, 0.493], [0.72, 0.69]]));
  const logo = lettering('FormulaRL', '#161e22');
  const flashes = document.createElement('canvas');
  flashes.width = 512;
  flashes.height = 128;
  const ctx = flashes.getContext('2d')!;
  for (const [offset, width, color] of [[0, 62, '#171e24'], [75, 12, '#edf0e7']] as const) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(6 + offset, 119);
    ctx.lineTo(327 + offset, 7);
    ctx.lineTo(327 + offset + width, 7);
    ctx.lineTo(6 + offset + width * 1.65, 119);
    ctx.fill();
  }
  const map = new T.CanvasTexture(flashes);
  map.colorSpace = T.SRGBColorSpace;
  const accent = new T.MeshStandardMaterial({ map, alphaTest: 0.4, roughness: 0.4 });
  for (const side of [-1, 1]) {
    const cockpitRim = loft([
      [-0.69, side * 0.21, 0.547, 0.065, 0.11],
      [-0.48, side * 0.246, 0.548, 0.063, 0.136],
      [-0.16, side * 0.272, 0.55, 0.053, 0.152],
      [0.165, side * 0.265, 0.583, 0.067, 0.178],
      [0.385, side * 0.212, 0.61, 0.09, 0.213],
    ]);
    add(m.paint, lime, cockpitRim);
    decal(shell, nose, accent, (x, y, z) => side * x > 0.05 ?
      [(z + 1.47) / 0.83, (y - 0.326) / 0.312] : null);
    // Undercut below the radiator inlet, then sweep in towards the gearbox.
    add(m.carbon, graphite, loft([
      [-0.455, side * 0.404, 0.312, 0.109, 0.069],
      [-0.24, side * 0.425, 0.309, 0.178, 0.148],
      [0.14, side * 0.459, 0.29, 0.223, 0.184],
      [0.62, side * 0.383, 0.265, 0.202, 0.16],
      [1.19, side * 0.217, 0.209, 0.131, 0.09],
    ]));
    const pod = loft([
      [-0.49, side * 0.49, 0.462, 0.211, 0.103],
      [-0.414, side * 0.501, 0.463, 0.235, 0.13],
      [-0.24, side * 0.515, 0.459, 0.245, 0.159],
      [0.12, side * 0.513, 0.441, 0.244, 0.175],
      [0.446, side * 0.484, 0.405, 0.224, 0.158],
      [0.735, side * 0.397, 0.356, 0.178, 0.119],
      [1.04, side * 0.293, 0.307, 0.137, 0.081],
      [1.318, side * 0.185, 0.278, 0.095, 0.045],
    ], 0.54);
    add(m.paint, lime, pod);
    decal(shell, pod, logo, (x, y, z) => side * x > 0.55 ?
      [0.5 - side * (z - 0.105) / 0.798, 0.5 + (y - 0.444 + z * 0.08) / 0.171] : null);
    add(m.carbon, black, loft([
      [-0.514, side * 0.49, 0.466, 0.197, 0.086],
      [-0.488, side * 0.49, 0.466, 0.205, 0.097],
    ], 0.52));
    add(m.rubber, '#06090c', loft([
      [-0.517, side * 0.49, 0.466, 0.178, 0.067],
      [-0.511, side * 0.49, 0.466, 0.185, 0.073],
    ], 0.6));
    for (const dx of [-0.09, 0, 0.09]) {
      box(m.carbon, graphite, [side * (0.49 + dx), 0.466, -0.519], [0.007, 0.125, 0.009]);
    }
    for (let i = 0; i < 6; i++) {
      const z = -0.1 + i * 0.064;
      box(m.carbon, black, [side * (0.487 - 0.035 * z), 0.611 - 0.045 * z - 0.13 * z * z, z],
        [0.176, 0.027, 0.032], -0.18);
    }
    add(m.carbon, black, tube([[side * 0.24, 0.602, -0.676], [side * 0.392, 0.645, -0.588],
      [side * 0.529, 0.705, -0.537]], 0.012, 8));
    add(m.paint, lime, oval([side * 0.539, 0.719, -0.532], [0.104, 0.041, 0.053]));
    add(m.alloy, '#778995', oval([side * 0.539, 0.719, -0.502], [0.089, 0.032, 0.025]));
  }
}

function aerodynamics(shell: T.Group, { add, box }: Parts, m: Finishes) {
  // Swept airfoils lofted spanwise. Their positive incidence lifts the
  // trailing edges while retaining clearance at full front-wheel lock.
  function blade(span: number, chord: number, y: number, z: number, pitch: number, rear = false) {
    const stations = [-1, -0.86, -0.57, -0.25, 0, 0.25, 0.57, 0.86, 1];
    const g = loft(stations.map(s => {
      const t = Math.abs(s);
      return [span * s, rear ? 0 : -0.06 * t, rear ? 0.048 * t ** 3 : 0.036 * Math.sin(t * 3),
        chord * (rear ? 1 : 1 - t * 0.13) / 2, 0.014];
    }), 0.85, 12);
    return g.rotateY(Math.PI / 2).rotateX(-pitch).translate(0, y, z);
  }
  add(m.carbon, black, blade(0.91, 0.195, 0.114, -2.467, 0.12));
  add(m.carbon, graphite, blade(0.91, 0.135, 0.158, -2.345, 0.29));
  add(m.paint, lime, blade(0.91, 0.113, 0.214, -2.251, 0.4));
  add(m.carbon, black, blade(0.91, 0.11, 0.273, -2.169, 0.51));
  add(m.carbon, black, blade(0.628, 0.265, 0.819, 1.947, 0.33, true));
  add(m.paint, lime, blade(0.628, 0.158, 0.924, 2.062, 0.52, true));
  const flap = blade(0.628, 0.124, 1.023, 2.17, 0.74, true);
  add(m.carbon, graphite, flap);
  decal(shell, flap, lettering('FormulaRL', ivory), (x, y, z) => {
    const lift = 0.048 * (Math.abs(x) / 0.628) ** 3;
    const h = (y - 1.023) * Math.cos(0.74) - (z - 2.17) * Math.sin(0.74);
    const chord = (y - 1.023) * Math.sin(0.74) + (z - 2.17) * Math.cos(0.74);
    return h < lift + 0.002 ? [0.5 + x / 0.55, 0.5 + chord / 0.105] : null;
  });
  add(m.carbon, black, blade(0.519, 0.127, 0.499, 1.994, 0.39));

  add(m.carbon, black, loft([
    [-1.144, 0, 0.104, 0.307, 0.033], [-1.012, 0, 0.101, 0.586, 0.036],
    [-0.618, 0, 0.104, 0.778, 0.037], [0.735, 0, 0.103, 0.767, 0.039],
    [1.052, 0, 0.106, 0.647, 0.04], [1.178, 0, 0.114, 0.568, 0.039],
    [1.58, 0, 0.151, 0.542, 0.031], [2.019, 0, 0.264, 0.525, 0.024],
  ], 0.22));
  for (const side of [-1, 1]) {
    const front = side * 0.91;
    add(m.carbon, black, plate(front, 0.019, [
      [-2.552, 0.084], [-2.504, 0.182], [-2.334, 0.258], [-2.059, 0.344],
      [-2.052, 0.122], [-2.18, 0.073],
    ]));
    add(m.paint, lime, plate(front, 0.022, [
      [-2.497, 0.18], [-2.318, 0.266], [-2.057, 0.353], [-2.057, 0.321], [-2.302, 0.235],
    ]));
    for (const x of [0.231, 0.654]) {
      add(m.carbon, black, plate(side * x, 0.006, [[-2.418, 0.131], [-2.203, 0.17],
        [-2.113, 0.305], [-2.19, 0.31]]));
    }
    add(m.carbon, black, plate(side * 0.627, 0.018, [
      [1.847, 0.802], [1.957, 0.986], [2.207, 1.118], [2.235, 0.864],
      [2.153, 0.554], [1.99, 0.514], [1.99, 0.742],
    ]));
    add(m.paint, lime, plate(side * 0.627, 0.021, [
      [1.962, 0.985], [2.209, 1.123], [2.215, 1.066], [1.938, 0.937],
    ]));
    add(m.carbon, graphite, plate(side * 0.138, 0.034, [
      [1.632, 0.274], [1.884, 0.309], [2.009, 0.82], [1.892, 0.8], [1.798, 0.497],
    ]));
    add(m.carbon, graphite, plate(side * 0.772, 0.022, [
      [-0.735, 0.115], [-0.617, 0.225], [-0.51, 0.195], [0.862, 0.13], [0.78, 0.092],
    ]));
    for (const x of [0.18, 0.344, 0.515]) {
      add(m.carbon, black, plate(side * x, 0.013, [
        [1.38, 0.108], [2.03, 0.269], [2.035, 0.089], [1.43, 0.072],
      ]));
    }
  }
  add(m.alloy, graphite, rod([0, 0.422, 1.606], [0, 0.422, 1.929], 0.069));
  add(m.rubber, recess, rod([0, 0.422, 1.927], [0, 0.422, 1.932], 0.057));
  box(m.carbon, black, [0, 0.322, 1.905], [0.151, 0.129, 0.276]);
  for (let i = 0; i < 3; i++) box(m.lamps, '#ff342c', [0, 0.303 + 0.026 * i, 2.045], [0.104, 0.015, 0.008]);
}

function cockpit(shell: T.Group, { add, box }: Parts, m: Finishes) {
  box(m.carbon, recess, [0, 0.507, -0.107], [0.488, 0.152, 0.845]);
  const padding = new T.Mesh(oval([0, 0.647, 0.099], [0.231, 0.191, 0.193]),
    new T.MeshStandardMaterial({color:black, roughness:.88}));
  const halo = new T.Group(), rim = assembly(halo);
  shell.add(padding,halo);
  // The eye is at (0, .97, -.02). Keep the entire visor aft of its near plane.
  add(m.paint, ivory, oval([0, 0.883, 0.136], [0.156, 0.175, 0.164]));
  add(m.paint, lime, oval([0, 0.928, 0.132], [0.153, 0.138, 0.164]));
  add(m.carbon, black, oval([0, 0.895, 0.076], [0.161, 0.081, 0.129]));
  add(m.visor, '#154465', oval([0, 0.896, 0.065], [0.158, 0.067, 0.127]));
  add(m.paint, ivory, loft([
    [-0.047, 0, 0.808, 0.085, 0.028], [-0.025, 0, 0.802, 0.109, 0.046],
    [0.062, 0, 0.811, 0.144, 0.063], [0.188, 0, 0.814, 0.126, 0.054],
  ]));
  box(m.carbon, black, [0, 0.809, -0.048], [0.074, 0.016, 0.006]);
  rim.add(m.carbon, black, tube([
    [-0.256, 0.778, 0.233], [-0.27, 1.063, 0.103], [-0.26, 1.128, -0.214],
    [-0.196, 1.126, -0.461], [0, 1.103, -0.594], [0.196, 1.126, -0.461],
    [0.26, 1.128, -0.214], [0.27, 1.063, 0.103], [0.256, 0.778, 0.233],
  ], 0.025, 52));
  rim.add(m.carbon, black, plate(0, 0.021, [
    [-0.735, 0.645], [-0.613, 1.106], [-0.562, 1.096], [-0.627, 0.647],
  ]));
  rim.finish();
  for (const s of [-1, 1]) {
    add(m.carbon, graphite, rod([s * 0.257, 0.729, 0.223], [s * 0.26, 0.854, 0.205], 0.052, 0.028));
    add(m.alloy, metal, rod([s * 0.15, 0.898, 0.07], [s * 0.165, 0.898, 0.07], 0.017));
    add(m.rubber, black, tube([[s * 0.163, 0.682, 0.074], [s * 0.188, 0.62, -0.207],
      [s * 0.143, 0.736, -0.417]], 0.046, 12));
  }
  add(m.carbon, black, rod([0, 0.647, -0.606], [0, 0.759, -0.449], 0.046, 0.034));
  const controls = new T.Group();
  controls.position.set(0, 0.754, -0.448);
  const wheel = assembly(controls);
  wheel.box(m.carbon, graphite, [0, 0, 0], [0.224, 0.137, 0.049]);
  wheel.box(m.visor, '#102931', [0, 0.012, 0.026], [0.113, 0.069, 0.007]);
  for (const s of [-1, 1]) {
    wheel.add(m.rubber, black, tube([[s * 0.082, 0.055, 0], [s * 0.141, 0.068, 0],
      [s * 0.141, -0.056, 0], [s * 0.08, -0.052, 0]], 0.02, 12));
    for (const [j, tint] of [orange, '#499ddb', lime].entries()) {
      wheel.add(m.paint, tint, rod([s * 0.085, 0.041 - j * 0.034, 0.023],
        [s * 0.085, 0.041 - j * 0.034, 0.036], 0.011));
    }
    wheel.add(m.carbon, graphite, rod([s * 0.044, -0.045, 0.022], [s * 0.044, -0.045, 0.037], 0.017));
  }
  for (let i = 0; i < 13; i++) {
    wheel.box(m.lamps, i < 5 ? lime : i < 9 ? orange : '#6dbfe2', [(i - 6) * 0.011, 0.058, 0.026],
      [0.006, 0.006, 0.004]);
  }
  for (const side of [-1,1]) {
    wheel.add(m.rubber,graphite,oval([side*.132,.002,.023],[.035,.059,.034]));
    wheel.add(m.paint,orange,oval([side*.132,.006,.052],[.023,.024,.006]));
  }
  wheel.finish();
  const panel = document.createElement('canvas');
  panel.width=256; panel.height=128;
  const screen = new T.CanvasTexture(panel);
  screen.colorSpace=T.SRGBColorSpace;
  const display = new T.Mesh(new T.PlaneGeometry(.108,.061),new T.MeshBasicMaterial({map:screen}));
  display.position.set(0,.012,.031);
  controls.add(display);
  let previous='';
  function dash(speed: number | null) {
    const value = speed==null ? '—' : String(Math.round(speed*3.6));
    if (previous===value) return;
    previous=value;
    const ctx=panel.getContext('2d')!;
    ctx.fillStyle='#061115'; ctx.fillRect(0,0,256,128);
    ctx.fillStyle='#dafb84'; ctx.textAlign='center'; ctx.font='bold 80px monospace';
    ctx.fillText(value,128,78);
    ctx.fillStyle='#ffffff'; ctx.font='bold 26px monospace'; ctx.fillText('KM/H',128,115);
    screen.needsUpdate=true;
  }
  shell.add(controls);
  return {controls,halo,padding,dash};
}

// Model one wheel facing +X. Mirror inside the roll group so the rolling
// axis and direction stay identical on both sides.
function wheelModel(m: Finishes) {
  const model = new T.Group();
  const { add, finish } = assembly(model);
  function lathe(profile: number[][], segments = 48) {
    return new T.LatheGeometry(profile.map(([r, x]) => new T.Vector2(r, x)), segments).rotateZ(-Math.PI / 2);
  }
  add(m.rubber, '#292b2e', lathe([
    [0.211, -0.143], [0.261, -0.15], [0.304, -0.147], [0.329, -0.138],
    [0.345, -0.124], [0.35, -0.105], [0.35, 0.105], [0.345, 0.124],
    [0.329, 0.138], [0.304, 0.147], [0.261, 0.15], [0.211, 0.143],
  ]));
  add(m.carbon, '#393f44', lathe([
    [0.192, 0.145], [0.193, -0.142], [0.212, -0.144], [0.218, 0.144], [0.192, 0.145],
  ]));
  add(m.alloy, '#818c96', lathe([[0.212, 0.145], [0.209, 0.147], [0.204, 0.146]]));
  add(m.alloy, '#596169', lathe([[0.045, 0.065], [0.169, 0.066], [0.169, 0.082], [0.045, 0.082]], 32));
  for (let i = 0; i < 10; i++) {
    const angle = i * Math.PI / 5;
    add(m.alloy, '#78828b', new T.BoxGeometry(0.026, 0.152, 0.019)
      .rotateZ(-0.15).translate(0.125, 0.122, 0).rotateX(angle));
    add(m.carbon, recess, new T.BoxGeometry(0.006, 0.021, 0.009)
      .translate(0.083, 0.146, 0).rotateX(angle + 0.144));
  }
  add(m.carbon, black, lathe([[0, -0.15], [0.106, -0.14], [0.068, 0.125], [0.064, 0.15], [0, 0.15]], 24));
  add(m.alloy, '#d7b678', rod([0.148, 0, 0], [0.162, 0, 0], 0.041));
  add(m.carbon, recess, rod([0.161, 0, 0], [0.164, 0, 0], 0.023));
  finish();
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.translate(256, 256);
  ctx.strokeStyle = '#9fb849';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(0, 0, 223, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = '#c9cdbe';
  ctx.font = 'italic 900 29px Arial';
  ctx.textAlign = 'center';
  for (const [index, word] of ['FORMULA RL', 'SLICK'].entries()) {
    ctx.save();
    ctx.rotate(index * Math.PI - (word.length - 1) * 0.058);
    for (const c of word) {
      ctx.fillText(c, 0, -182);
      ctx.rotate(0.116);
    }
    ctx.restore();
  }
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  const sidewall = new T.Mesh(new T.PlaneGeometry(0.698, 0.698),
    new T.MeshLambertMaterial({ map, alphaTest: 0.48 }));
  sidewall.rotation.y = Math.PI / 2;
  sidewall.position.x = 0.151;
  model.add(sidewall);
  return model;
}

export function vehicle() {
  const root = new T.Group(), shell = new T.Group();
  root.add(shell);
  const m = materials(), parts = assembly(shell);
  const number=lettering('12','#131b21',118);
  bodywork(shell, parts, m, number);
  aerodynamics(shell, parts, m);
  const cockpitParts = cockpit(shell, parts, m);
  const model = wheelModel(m);
  const wheels: { pivot: T.Group; roll: T.Group; front: boolean }[] = [];
  for (const x of [-0.83, 0.83]) {
    const s = Math.sign(x);
    for (const z of [-1.61, 1.53]) {
      const front = z < 0;
      const pivot = new T.Group(), roll = new T.Group();
      const wheel = model.clone();
      if (s < 0) wheel.rotation.y = Math.PI;
      roll.add(wheel);
      const caliper = new T.Mesh(new T.BoxGeometry(.045,.122,.07), m.alloy.clone());
      caliper.material.vertexColors=false;
      caliper.material.color.set('#aa512d');
      caliper.position.set(.103*s,0,.113);
      pivot.add(roll, caliper);
      pivot.position.set(x, 0.35, z);
      shell.add(pivot);
      wheels.push({ pivot, roll, front });

      // Upper and lower wishbones, pushrod, track rod and rear half-shaft.
      for (const level of [0.23, 0.444]) {
        for (const end of [-1, 1]) {
          const anchorZ = z + (front ? end * 0.293 + 0.114 : end * 0.266 - 0.076);
          const height = front ? (level < 0.3 ? 0.338 : 0.452) : level - 0.025;
          parts.add(m.carbon, graphite, rod([s * 0.058, height, anchorZ],
            [s * 0.71, level, z + end * 0.022], 0.022, 0.015));
        }
      }
      parts.add(m.carbon, black, rod([s * 0.692, 0.233, z], [s * 0.062, 0.504, z - 0.087], 0.016));
      parts.add(m.alloy, graphite, rod([s * 0.076, 0.349, z], [s * 0.721, 0.35, z], front ? 0.012 : 0.027));
      parts.add(m.carbon, black, rod([s * 0.69, 0.204, z], [s * 0.69, 0.47, z], 0.038));
    }
  }
  parts.finish();
  // Identify editable vertex colours once, including shared wheel geometry.
  const masks = new Map<T.BufferAttribute,number[][]>();
  const base = [lime,graphite,orange].map(t=>new T.Color(t));
  const color = new T.Color();
  shell.traverse(obj=>{
    if (!(obj instanceof T.Mesh)) return;
    const attr=obj.geometry.getAttribute('color');
    if (!attr || masks.has(attr)) return;
    const indices:number[][]=[[],[],[]];
    for(let i=0;i<attr.count;i++){
      color.fromBufferAttribute(attr,i);
      base.forEach((v,j)=>{
        if(Math.abs(color.r-v.r)+Math.abs(color.g-v.g)+Math.abs(color.b-v.b)<.00001) indices[j].push(i);
      });
    }
    if(indices.some(a=>a.length)) masks.set(attr,indices);
  });
  function paint(colors:string[], digits:number) {
    const palette=colors.map(c=>new T.Color(c));
    for (const [attr,indices] of masks) {
      indices.forEach((list,j)=>{
        const c=palette[j];
        for(const i of list) attr.setXYZ(i,c.r,c.g,c.b);
      });
      attr.needsUpdate=true;
    }
    const ctx=(number.map!.image as HTMLCanvasElement).getContext('2d')!;
    ctx.clearRect(0,0,512,128);
    ctx.fillStyle=palette[0].g>.26?'#131b21':'#f3f5f2';
    ctx.fillText(String(digits),256,68,495);
    number.map!.needsUpdate=true;
  }
  const size = 128;
  const alpha = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = Math.abs((x / (size - 1) - 0.5) * 3);
      const z = (0.5 - y / (size - 1)) * 5.5;
      const body = Math.hypot(dx / 1.14, z / 2.42);
      const tread = Math.hypot((dx - 0.83) / 0.235, (Math.abs(z + 0.04) - 1.57) / 0.255);
      const shade = Math.max(0.66 * (1 - T.MathUtils.smoothstep(body, 0.46, 1)),
        1 - T.MathUtils.smoothstep(tread, 0.24, 1));
      alpha[(y * size + x) * 4 + 1] = Math.round(255 * shade);
    }
  }
  const opacity = new T.DataTexture(alpha, size, size);
  opacity.minFilter = opacity.magFilter = T.LinearFilter;
  opacity.needsUpdate = true;
  const contact = new T.Mesh(new T.PlaneGeometry(3, 5.5).rotateX(-Math.PI / 2),
    new T.MeshBasicMaterial({ color: '#0a0c11', alphaMap: opacity, transparent: true, opacity: 0.69, depthWrite: false }));
  contact.position.y = 0.024;
  root.add(contact);
  return { root, wheels, contact, paint, ...cockpitParts };
}
