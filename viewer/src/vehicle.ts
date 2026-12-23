import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

type Point = [number, number, number];
type Flat = [number, number];
type Section = [z: number, x: number, y: number, halfWidth: number, halfHeight: number];
type Station = [z: number, outline: Flat[]];
const black = '#0c0d0f', graphite = '#191b1e', recess = '#040506';
const navy = '#07193f', ivory = '#e8ede7', orange = '#f0531c';

// Monotone cubic through unevenly spaced stations: feature lines stay smooth
// without the overshoot of an ordinary spline.
function curve(t: number[], v: number[]) {
  const n = t.length, slope = t.slice(1).map((x, i) => (v[i + 1] - v[i]) / (x - t[i]));
  const tangent = t.map((_, i) => {
    if (i === 0) return slope[0];
    if (i === n - 1) return slope[n - 2];
    const a = slope[i - 1], b = slope[i];
    if (a * b <= 0) return 0;
    const wa = 2 * (t[i + 1] - t[i]) + t[i] - t[i - 1], wb = t[i + 1] - t[i] + 2 * (t[i] - t[i - 1]);
    return (wa + wb) / (wa / a + wb / b);
  });
  return (x: number) => {
    let i = 0;
    while (i < n - 2 && x > t[i + 1]) i++;
    const h = t[i + 1] - t[i], s = (x - t[i]) / h;
    return v[i] * (1 + 2 * s) * (1 - s) ** 2 + tangent[i] * h * s * (1 - s) ** 2
      + v[i + 1] * s * s * (3 - 2 * s) + tangent[i + 1] * h * s * s * (s - 1);
  };
}

// Join a grid of rows into a surface and its mirror image in x. Rows that
// reach the centreline get an upright normal there, which hides the seam.
function surface(rows: Point[][], caps: boolean) {
  const width = rows[0].length, flat = rows.flat(), positions: number[] = [], indices: number[] = [];
  for (const side of [1, -1]) {
    const triangle = (a: number, b: number, c: number) => side > 0 ? indices.push(a, b, c) : indices.push(a, c, b);
    const base = positions.length / 3;
    for (const p of flat) positions.push(p[0] * side, p[1], p[2]);
    for (let i = 0; i < rows.length - 1; i++) for (let j = 0; j < width - 1; j++) {
      const a = base + i * width + j, b = a + width;
      triangle(a, b, a + 1);
      triangle(b, b + 1, a + 1);
    }
    // Separate vertices keep a crisp lip at the ends.
    if (caps) for (const end of [0, rows.length - 1]) {
      const first = positions.length / 3;
      const centre = rows[end].reduce((sum, p) => [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]], [0, 0, 0]);
      positions.push(centre[0] / width * side, centre[1] / width, centre[2] / width);
      for (const p of rows[end]) positions.push(p[0] * side, p[1], p[2]);
      for (let j = 1; j < width; j++) {
        if (end) triangle(first, first + j + 1, first + j);
        else triangle(first, first + j, first + j + 1);
      }
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
  g.setIndex(indices);
  g.computeVertexNormals();
  const normal = g.attributes.normal, half = flat.length;
  const n = new T.Vector3(), other = new T.Vector3();
  for (const base of [0, positions.length / 6]) for (let i = 0; i < rows.length; i++) {
    const a = base + i * width, b = a + width - 1;
    if (rows[i][0].every((value, k) => Math.abs(value - rows[i][width - 1][k]) < 1e-6)) {
      n.fromBufferAttribute(normal, a).add(other.fromBufferAttribute(normal, b)).normalize();
      normal.setXYZ(a, n.x, n.y, n.z);
      normal.setXYZ(b, n.x, n.y, n.z);
    }
  }
  for (let i = 0; i < 2 * half; i++) {
    const v = i < half ? i : positions.length / 6 + i - half;
    if (Math.abs(positions[v * 3]) > 1e-5 || Math.abs(normal.getY(v)) < 0.3) continue;
    n.set(0, normal.getY(v), normal.getZ(v)).normalize();
    normal.setXYZ(v, 0, n.y, n.z);
  }
  return g;
}

// Skin the right-hand half of a body. Each outline runs over the top, down the
// outside and back underneath, and point k follows one feature line along z.
function skin(stations: Station[], { closed = false, caps = false, detail = 9, smooth = 6 } = {}) {
  const z = stations.map(s => s[0]), count = stations[0][1].length;
  const lines = Array.from({ length: count }, (_, k) => [0, 1].map(axis => curve(z, stations.map(s => s[1][k][axis]))));
  const rows: Point[][] = [];
  for (let i = 0; i <= (z.length - 1) * detail; i++) {
    const row = Math.min(Math.floor(i / detail), z.length - 2);
    const depth = T.MathUtils.lerp(z[row], z[row + 1], i / detail - row);
    const outline = lines.map(([x, y]) => new T.Vector2(x(depth), y(depth)));
    const at = (k: number) => closed ? outline[(k + count) % count] : outline[T.MathUtils.clamp(k, 0, count - 1)];
    const points: Point[] = [], spans = closed ? count : count - 1;
    for (let k = 0; k < spans; k++) for (let j = 0; j < smooth; j++) {
      const s = j / smooth;
      const blend = (a: number, b: number, c: number, d: number) =>
        0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s * s + (3 * b - a - 3 * c + d) * s ** 3);
      const [a, b, c, d] = [at(k - 1), at(k), at(k + 1), at(k + 2)];
      points.push([Math.max(0, blend(a.x, b.x, c.x, d.x)), blend(a.y, b.y, c.y, d.y), depth]);
    }
    const last = at(spans);
    points.push([last.x, last.y, depth]);
    rows.push(points);
  }
  return surface(rows, caps);
}

// Thin curved panel. Each path runs from its lower to its upper edge.
function sheet(stations: Station[], thickness = 0.01, detail = 6) {
  return skin(stations.map(([z, path]) => {
    const offset = (side: number) => path.map((p, i): Flat => {
      const a = path[Math.max(0, i - 1)], b = path[Math.min(path.length - 1, i + 1)];
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]) * 2 / (thickness * side);
      return [p[0] + (b[1] - a[1]) / length, p[1] - (b[0] - a[0]) / length];
    });
    return [z, [...offset(1).reverse(), ...offset(-1)]];
  }), { closed: true, caps: true, detail, smooth: 4 });
}

// Inverted aerofoil lofted from the centreline to the tip. The position is
// that of the leading edge; positive pitch lifts the trailing edge.
type Rib = [x: number, y: number, z: number, chord: number, pitch: number];
function wing(ribs: Rib[], thickness = 0.1, camber = 0.07) {
  const lines = [1, 2, 3, 4].map(axis => curve(ribs.map(r => r[0]), ribs.map(r => r[axis])));
  const profile: Flat[] = [];
  for (let i = 0; i <= 28; i++) {
    const angle = i / 28 * Math.PI * 2, c = (1 + Math.cos(angle)) / 2;
    const t = 5 * thickness * (0.2969 * Math.sqrt(c) - 0.126 * c - 0.3516 * c * c + 0.2843 * c ** 3 - 0.0986 * c ** 4);
    profile.push([c, -camber * 4 * c * (1 - c) + Math.sign(Math.sin(angle)) * (t + 0.004)]);
  }
  const rows: Point[][] = [], steps = 28;
  for (let i = 0; i <= steps; i++) {
    const x = T.MathUtils.lerp(ribs[0][0], ribs[ribs.length - 1][0], i / steps);
    const [y, z, chord, pitch] = lines.map(line => line(x));
    rows.push(profile.map(([c, h]): Point => [x,
      y + chord * (c * Math.sin(pitch) + h * Math.cos(pitch)), z + chord * (c * Math.cos(pitch) - h * Math.sin(pitch))]));
  }
  return surface(rows, true);
}

// Rounded sections in the car frame (+Z aft), for simple housings.
function loft(sections: Section[], exponent = 0.68, segments = 40, detail = 6) {
  const shape = (x: number) => Math.sign(x) * Math.pow(Math.abs(x), exponent);
  const positions: number[] = [], indices: number[] = [], steps = (sections.length - 1) * detail;
  const lines = [1, 2, 3, 4].map(axis => curve(sections.map(s => s[0]), sections.map(s => s[axis])));
  for (let i = 0; i <= steps; i++) {
    const row = Math.min(Math.floor(i / detail), sections.length - 2);
    const z = T.MathUtils.lerp(sections[row][0], sections[row + 1][0], i / detail - row);
    const [x, y, w, h] = lines.map(line => line(z));
    for (let j = 0; j < segments; j++) {
      const t = j * Math.PI * 2 / segments;
      positions.push(x + w * shape(Math.cos(t)), y + h * shape(Math.sin(t)), z);
      if (i === steps) continue;
      const a = i * segments + j, b = i * segments + (j + 1) % segments;
      indices.push(a, b, a + segments, b, b + segments, a + segments);
    }
  }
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

// Straight member. A chord wider than the radius gives a suspension fairing.
function rod(a: Point, b: Point, radius: number, end = radius, chord = 1) {
  const start = new T.Vector3(...a), delta = new T.Vector3(...b).sub(start);
  const g = new T.CylinderGeometry(end, radius, delta.length(), 14).scale(1, 1, chord);
  const center = start.addScaledVector(delta, 0.5);
  return g.applyQuaternion(new T.Quaternion().setFromUnitVectors(
    new T.Vector3(0, 1, 0), delta.normalize())).translate(center.x, center.y, center.z);
}

function tube(path: Point[], radius: number, steps = 20) {
  return new T.TubeGeometry(new T.CatmullRomCurve3(path.map(p => new T.Vector3(...p))), steps, radius, 12);
}

function oval(center: Point, radii: Point) {
  return new T.SphereGeometry(1, 28, 18).scale(...radii).translate(...center);
}

// Bevelled plate in the YZ plane. Shape coordinates are [longitudinal, height].
function plate(x: number, thickness: number, outline: number[][]) {
  const shape = new T.Shape(outline.map(([z, y]) => new T.Vector2(-z, y)));
  return new T.ExtrudeGeometry(shape, {
    depth: thickness, bevelThickness: 0.002, bevelSize: 0.002, bevelSegments: 2,
  }).rotateY(Math.PI / 2).translate(x - thickness / 2, 0, 0);
}

function painted(width: number, height: number, draw: (ctx: CanvasRenderingContext2D) => void) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext('2d')!);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

// One sheet of artwork for the whole car, projected from both sides and from
// above: 5 m long from z = -2.6, 1.25 m high, 2 m wide.
const scale = 2048 / 5;
function livery() {
  return painted(2048, 2048, ctx => {
    ctx.fillStyle = navy;
    ctx.fillRect(0, 0, 2048, 2048);
    const seams = [-1.66, -0.74, 0.62, 1.22];
    function polygon(color: string, points: number[][]) {
      ctx.fillStyle = color;
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.fill();
    }
    for (const side of [0, 1]) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, side * 512, 2048, 512);
      ctx.clip();
      // Both flanks are drawn as seen from outside, so lettering reads normally.
      const at = (z: number, y: number) => [side ? (2.4 - z) * scale : (z + 2.6) * scale, side * 512 + 512 - y * scale];
      const band = (color: string, points: number[][]) => polygon(color, points.map(([z, y]) => at(z, y)));
      band(orange, [[-2.6, 0], [-2.34, 0], [-2.34, 1.25], [-2.6, 1.25]]);
      band(ivory, [[-2.32, 0], [-2.305, 0], [-2.305, 1.25], [-2.32, 1.25]]);
      // A blade of colour rises along the sidepod towards the tail.
      band(orange, [[-0.62, 0.30], [-0.2, 0.31], [0.55, 0.37], [1.3, 0.5], [1.7, 0.62], [1.2, 0.44], [0.55, 0.29], [0.1, 0.16], [-0.62, 0.1]]);
      band(ivory, [[-0.62, 0.322], [-0.2, 0.332], [0.55, 0.392], [1.3, 0.522], [1.7, 0.64], [1.3, 0.51], [0.55, 0.38], [-0.2, 0.32], [-0.62, 0.31]]);
      band('#0b0c0e', [[-0.62, 0], [1.7, 0], [1.2, 0.33], [0.55, 0.22], [0.1, 0.13], [-0.62, 0.13]]);
      // Rear endplates.
      band(orange, [[1.8, 0.5], [2.02, 0.5], [2.4, 0.98], [2.4, 1.25], [2.2, 1.0]]);
      band(ivory, [[2.04, 0.5], [2.06, 0.5], [2.4, 0.93], [2.4, 0.96]]);
      ctx.strokeStyle = 'rgba(0,2,8,.75)';
      ctx.lineWidth = 1.6;
      for (const z of seams) {
        ctx.beginPath();
        ctx.moveTo(at(z, 0)[0], at(z, 0)[1]);
        ctx.lineTo(at(z, 1.25)[0], at(z, 1.25)[1]);
        ctx.stroke();
        for (let y = 0.1; y < 1.2; y += 0.07) {
          ctx.fillStyle = '#6d7784';
          ctx.beginPath();
          ctx.arc(at(z + 0.022, y)[0], at(z, y)[1], 1.7, 0, 7);
          ctx.fill();
        }
      }
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const word = (text: string, z: number, y: number, size: number, color: string, tilt = 0) => {
        ctx.save();
        ctx.translate(at(z, y)[0], at(z, y)[1]);
        ctx.rotate(side ? -tilt : tilt);
        ctx.font = `italic 900 ${size * scale}px Arial`;
        ctx.fillStyle = color;
        ctx.fillText(text, 0, 0);
        ctx.restore();
      };
      word('FormulaRL', 0.13, 0.475, 0.125, ivory, 0.07);
      word('12', 1.0, 0.8, 0.17, ivory, 0.3);
      word('SPA 7.004 KM', -1.14, 0.45, 0.042, ivory, -0.18);
      ctx.restore();
    }
    // Plan view: x runs up the sheet from the right-hand side to the left.
    const plan = (z: number, x: number) => [(z + 2.6) * scale, 1024 + (1.25 - x) * scale];
    const band = (color: string, points: number[][]) => polygon(color, points.map(([z, x]) => plan(z, x)));
    band(orange, [[-2.6, -0.22], [-2.34, -0.22], [-2.34, 0.22], [-2.6, 0.22]]);
    band(ivory, [[-2.32, -0.22], [-2.305, -0.22], [-2.305, 0.22], [-2.32, 0.22]]);
    for (const s of [-1, 1]) {
      band(orange, [[-2.6, s * 0.62], [-1.9, s * 0.8], [-1.9, s * 1.1], [-2.6, s * 1.1]]);
      band(ivory, [[-2.6, s * 0.585], [-1.9, s * 0.765], [-1.9, s * 0.785], [-2.6, s * 0.605]]);
      // Cooling louvres on the pod shoulder and two access hatches.
      for (let i = 0; i < 9; i++) {
        const z = 0.16 + i * 0.042, x = 0.5 - i * 0.012;
        band('#02040a', [[z, s * (x - 0.085)], [z + 0.013, s * (x - 0.09)], [z + 0.013, s * (x + 0.075)], [z, s * (x + 0.08)]]);
        band('#33476f', [[z + 0.013, s * (x - 0.09)], [z + 0.018, s * (x - 0.09)], [z + 0.018, s * (x + 0.075)], [z + 0.013, s * (x + 0.075)]]);
      }
    }
    ctx.strokeStyle = 'rgba(0,2,8,.75)';
    ctx.lineWidth = 1.6;
    for (const z of seams) {
      const [x, y] = plan(z, 0.8);
      ctx.strokeRect(x, y, 0, 1.6 * scale);
    }
    ctx.strokeRect(...plan(-1.42, 0.07) as Flat, 0.24 * scale, 0.14 * scale);
    ctx.save();
    ctx.translate(...plan(-1.88, 0) as Flat);
    ctx.rotate(Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `italic 900 ${0.19 * scale}px Arial`;
    ctx.fillStyle = ivory;
    ctx.fillText('12', 0, 0);
    ctx.restore();
  });
}

const finish = (roughness: number, metalness: number, clearcoat = 0, clearcoatRoughness = 0.05) =>
  new T.MeshPhysicalMaterial({ vertexColors: true, roughness, metalness, clearcoat, clearcoatRoughness });

// Give a material the position and normal of the fragment in the car frame.
function local(shader: T.WebGLProgramParametersWithUniforms) {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\nvarying vec3 vPlace, vFacing;')
    .replace('#include <begin_vertex>', '#include <begin_vertex>\nvPlace = position; vFacing = normal;');
  shader.fragmentShader = shader.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vPlace, vFacing;');
}

// Clear lacquer over pigment for the paint, and over a dark weave for carbon.
function materials() {
  const paint = finish(0.5, 0, 0.5, 0.03), carbon = finish(0.55, 0, 0.15, 0.2);
  // The lacquer carries the reflections; a second broad sheen would bleach the
  // colour whenever the sun stands ahead of the car.
  paint.specularIntensity = 0.15;
  carbon.specularIntensity = 0.35;
  paint.onBeforeCompile = shader => {
    local(shader);
    shader.uniforms.livery = { value: livery() };
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D livery;')
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 facing = abs(normalize(vFacing));
        float along = (vPlace.z + 2.6) / 5.0, high = clamp(vPlace.y / 5.0, 0.002, 0.248);
        vec3 flank = texture2D(livery, vPlace.x > 0.0 ? vec2(1.0 - along, 0.5 + high) : vec2(along, 0.75 + high)).rgb;
        vec3 above = texture2D(livery, vec2(along, 0.5 - (1.25 - clamp(vPlace.x, -1.2, 1.2)) / 5.0)).rgb;
        diffuseColor.rgb *= mix(flank, above, smoothstep(-0.08, 0.08, facing.y - facing.x * 1.25));`);
  };
  carbon.onBeforeCompile = shader => {
    local(shader);
    shader.fragmentShader = shader.fragmentShader.replace('#include <color_fragment>', `#include <color_fragment>
      vec3 facing = abs(vFacing);
      vec2 tow = (facing.y > facing.x && facing.y > facing.z ? vPlace.xz : facing.x > facing.z ? vPlace.zy : vPlace.xy) / 0.0045;
      // 2x2 twill: alternate which of the crossing tows lies on top.
      float over = step(2.0, mod(floor(tow.x) + floor(tow.y), 4.0));
      vec2 across = fract(tow) - 0.5;
      float bundle = 1.0 - 2.2 * (over > 0.5 ? across.x * across.x : across.y * across.y);
      float weave = mix(0.55, 1.75, over) * bundle;
      diffuseColor.rgb *= mix(weave, 1.0, smoothstep(0.35, 1.1, max(fwidth(tow.x), fwidth(tow.y))));`);
  };
  return {
    paint, carbon,
    enamel: finish(0.4, 0.1, 1, 0.04),
    alloy: finish(0.3, 0.9),
    rubber: finish(0.86, 0),
    visor: finish(0.06, 0.85, 1),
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

// Lay a graphic over part of a surface. The small depth bias avoids coplanar
// flicker without a flat sign hovering over it.
function decal(parent: T.Group, source: T.BufferGeometry, map: T.Texture,
               project: (x: number, y: number, z: number) => Flat | null) {
  const g = source.clone(), p = g.attributes.position, uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) uv.set(project(p.getX(i), p.getY(i), p.getZ(i)) ?? [-10, -10], i * 2);
  const indices = g.index!.array, kept: number[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    const tri = [indices[i], indices[i + 1], indices[i + 2]];
    if (tri.some(j => uv[j * 2] === -10)) continue;
    if ([0, 1].some(k => tri.every(j => uv[j * 2 + k] < 0) || tri.every(j => uv[j * 2 + k] > 1))) continue;
    kept.push(...tri);
  }
  g.setIndex(kept);
  g.setAttribute('uv', new T.BufferAttribute(uv, 2));
  parent.add(new T.Mesh(g, new T.MeshStandardMaterial({
    map, alphaTest: 0.4, roughness: 0.4, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2,
  })));
}

function bodywork({ add, box }: Parts, m: Finishes) {
  // Nose and survival cell. The first two feature lines part to form the
  // cockpit opening and its padded rim.
  add(m.paint, '#ffffff', skin([
    [-2.53, [[0, .212], [.045, .211], [.08, .204], [.096, .19], [.09, .175], [.05, .166], [0, .165]]],
    [-2.50, [[0, .232], [.055, .23], [.096, .219], [.114, .198], [.107, .175], [.055, .161], [0, .16]]],
    [-2.40, [[0, .265], [.06, .262], [.108, .245], [.128, .213], [.12, .18], [.062, .163], [0, .162]]],
    [-2.10, [[0, .362], [.066, .358], [.118, .338], [.142, .296], [.136, .25], [.075, .222], [0, .218]]],
    [-1.65, [[0, .497], [.078, .494], [.136, .472], [.168, .42], [.166, .34], [.1, .29], [0, .285]]],
    [-1.15, [[0, .602], [.095, .6], [.17, .575], [.21, .5], [.208, .36], [.13, .285], [0, .275]]],
    [-0.82, [[0, .652], [.11, .652], [.205, .625], [.255, .53], [.25, .35], [.16, .255], [0, .245]]],
    [-0.62, [[.125, .6], [.16, .665], [.235, .645], [.285, .55], [.285, .35], [.18, .22], [0, .21]]],
    [-0.30, [[.2, .58], [.225, .678], [.282, .66], [.316, .56], [.316, .35], [.2, .19], [0, .18]]],
    [0.05, [[.212, .6], [.235, .705], [.286, .685], [.326, .58], [.326, .35], [.2, .17], [0, .16]]],
    [0.34, [[.19, .66], [.215, .775], [.265, .75], [.32, .6], [.33, .36], [.2, .16], [0, .15]]],
    [0.55, [[.1, .66], [.13, .72], [.18, .7], [.25, .55], [.26, .36], [.16, .16], [0, .15]]],
  ], { caps: false }));
  add(m.paint, '#ffffff', loft([[-2.532, 0, .189, .088, .021], [-2.51, 0, .19, .098, .028]], 0.8));
  add(m.carbon, black, loft([
    [-1.05, 0, .2, .1, .02], [-0.8, 0, .19, .2, .05], [-0.4, 0, .17, .28, .08], [0.4, 0, .17, .3, .08], [1.3, 0, .2, .16, .1],
  ], 0.5));

  // Engine cover, flaring out onto the sidepod deck.
  add(m.paint, '#ffffff', skin([
    [0.29, [[0, .87], [.09, .865], [.17, .83], [.225, .74], [.262, .665], [.33, .622], [.44, .583]]],
    [0.55, [[0, 1.0], [.055, .985], [.115, .9], [.165, .76], [.215, .645], [.3, .577], [.42, .53]]],
    [0.85, [[0, .93], [.04, .915], [.085, .82], [.125, .69], [.165, .57], [.24, .5], [.34, .455]]],
    [1.20, [[0, .76], [.03, .745], [.06, .67], [.085, .57], [.11, .475], [.155, .41], [.21, .365]]],
    [1.55, [[0, .58], [.025, .57], [.045, .52], [.06, .46], [.075, .4], [.095, .35], [.12, .31]]],
    [1.85, [[0, .47], [.02, .465], [.035, .44], [.045, .4], [.05, .36], [.05, .33], [.05, .3]]],
  ]));
  add(m.paint, '#ffffff', loft([
    [0.262, 0, 1.02, .112, .084], [0.28, 0, 1.021, .124, .096], [0.4, 0, 1.015, .128, .108],
    [0.6, 0, .965, .1, .112], [0.85, 0, .87, .05, .085], [1.05, 0, .78, .02, .06],
  ], 0.85));
  add(m.rubber, recess, loft([[0.258, 0, 1.02, .098, .07], [0.27, 0, 1.02, .1, .072]], 0.85));
  box(m.carbon, graphite, [0, 1.02, .259], [.008, .14, .01]);
  box(m.carbon, graphite, [0, 1.0, .259], [.19, .008, .01]);
  add(m.paint, '#ffffff', plate(0, 0.008, [[0.5, 1.03], [0.62, 1.075], [1.0, .98], [1.62, .84], [1.74, .8], [1.76, .5], [0.9, .8]]));
  // Camera pod and antennas.
  add(m.carbon, black, loft([[0.33, 0, 1.135, .02, .02], [0.5, 0, 1.13, .02, .03]], 0.7));
  add(m.enamel, '#d8c022', loft([[0.32, 0, 1.165, .06, .01], [0.335, 0, 1.165, .07, .017], [0.4, 0, 1.165, .07, .014]], 0.6));
  for (const s of [-1, 1]) add(m.visor, recess, rod([s * .05, 1.166, .316], [s * .05, 1.166, .325], .011));
  add(m.carbon, black, rod([0, .55, -1.28], [0, .7, -1.25], .004, .002));
  add(m.alloy, graphite, rod([0, .47, -1.72], [0, .575, -1.72], .005));
  add(m.alloy, graphite, rod([0, .575, -1.72], [0, .575, -1.8], .004));

  // Sidepods: a shallow inlet over a deep undercut, a downwash ramp behind.
  const inlet: Flat[] = [[.3, .607], [.48, .617], [.66, .602], [.718, .562], [.69, .505], [.55, .478], [.38, .472], [.3, .477], [.285, .54]];
  add(m.paint, '#ffffff', skin([
    [-0.51, inlet],
    [-0.49, [[.292, .617], [.48, .627], [.668, .611], [.732, .562], [.7, .494], [.55, .464], [.38, .456], [.29, .46], [.275, .54]]],
    [-0.35, [[.28, .632], [.48, .64], [.68, .618], [.76, .55], [.718, .46], [.55, .4], [.4, .34], [.3, .3], [.26, .45]]],
    [-0.05, [[.26, .628], [.48, .629], [.69, .597], [.778, .51], [.738, .4], [.56, .3], [.44, .2], [.32, .13], [.24, .4]]],
    [0.30, [[.24, .602], [.46, .594], [.67, .551], [.768, .455], [.737, .34], [.58, .225], [.47, .14], [.32, .1], [.22, .35]]],
    [0.70, [[.2, .54], [.39, .525], [.59, .468], [.685, .375], [.67, .265], [.55, .165], [.43, .11], [.28, .09], [.18, .3]]],
    [1.05, [[.15, .46], [.28, .44], [.42, .373], [.485, .29], [.47, .205], [.4, .14], [.32, .105], [.2, .09], [.13, .26]]],
    [1.35, [[.1, .39], [.17, .37], [.24, .325], [.27, .265], [.265, .2], [.23, .15], [.18, .125], [.13, .12], [.09, .25]]],
    [1.62, [[.05, .36], [.09, .35], [.12, .32], [.135, .275], [.13, .225], [.11, .19], [.08, .175], [.05, .17], [.04, .26]]],
  ], { closed: true, caps: true }));
  const inner = (z: number, f: number): Station => [z, inlet.map(([x, y]) => [.5 + (x - .5) * f, .543 + (y - .543) * (f - .06)])];
  add(m.rubber, recess, skin([inner(-0.514, .95), inner(-0.5, .96)], { closed: true, caps: true, detail: 1 }));
  for (const s of [-1, 1]) {
    for (const x of [.39, .5, .61]) box(m.carbon, graphite, [s * x, .543, -.514], [.005, .115, .012]);
    // Mirrors on two thin stays.
    add(m.carbon, black, rod([s * .27, .64, -.52], [s * .55, .745, -.5], .007, .007, 2.4));
    add(m.carbon, black, rod([s * .56, .62, -.42], [s * .59, .72, -.48], .006, .006, 2.4));
    add(m.paint, '#ffffff', loft([[-0.555, s * .585, .762, .05, .012], [-0.53, s * .585, .764, .092, .034],
      [-0.475, s * .585, .765, .104, .042], [-0.44, s * .585, .765, .102, .041]], 0.62));
    add(m.visor, '#8d9ba6', loft([[-0.441, s * .585, .765, .092, .032], [-0.437, s * .585, .765, .092, .032]], 0.62));
  }
}

function aerodynamics(shell: T.Group, { add, box }: Parts, m: Finishes) {
  add(m.carbon, black, wing([[0, .138, -2.53, .24, .05], [.18, .13, -2.535, .245, .05], [.36, .088, -2.54, .25, .06],
    [.62, .078, -2.49, .25, .08], [.85, .1, -2.43, .22, .12], [.935, .125, -2.4, .2, .15]], .07));
  add(m.carbon, black, wing([[.05, .175, -2.315, .1, .25], [.36, .118, -2.315, .11, .3], [.62, .115, -2.265, .11, .32],
    [.85, .145, -2.23, .1, .34], [.935, .172, -2.215, .09, .34]]));
  add(m.paint, '#ffffff', wing([[.1, .216, -2.23, .085, .35], [.36, .162, -2.23, .1, .42], [.62, .162, -2.175, .1, .45],
    [.85, .19, -2.15, .085, .45], [.935, .215, -2.14, .075, .45]]));
  add(m.paint, '#ffffff', wing([[.1, .256, -2.165, .07, .4], [.36, .212, -2.155, .085, .55], [.62, .212, -2.1, .085, .58],
    [.85, .235, -2.085, .07, .55], [.935, .252, -2.08, .065, .5]]));
  add(m.carbon, black, sheet([
    [-2.53, [[.925, .075], [.935, .1], [.94, .13]]], [-2.33, [[.92, .062], [.948, .15], [.938, .235]]],
    [-2.16, [[.93, .06], [.96, .175], [.94, .29]]], [-2.04, [[.95, .1], [.975, .19], [.955, .295]]],
  ]));
  add(m.carbon, graphite, sheet([[-2.5, [[.95, .068], [.985, .066], [1.0, .075]]], [-2.1, [[.95, .066], [.995, .062], [1.01, .08]]]], .008));
  for (const s of [-1, 1]) for (const x of [.3, .55, .76]) {
    add(m.alloy, graphite, plate(s * x, .003, [[-2.33, .13], [-2.12, .19], [-2.06, .28], [-2.1, .285], [-2.2, .22], [-2.32, .165]]));
  }

  // Rear wing: a flap over a main plane, both running into rolled endplates.
  add(m.carbon, black, wing([[0, .85, 1.9, .245, .17], [.3, .858, 1.9, .24, .18], [.5, .885, 1.905, .22, .2], [.565, .905, 1.92, .19, .22]], .1, .1));
  const flap = wing([[0, .938, 2.11, .15, .72], [.3, .942, 2.112, .148, .72], [.48, .955, 2.12, .14, .7], [.555, .965, 2.13, .13, .66]], .08, .08);
  // DRS swings the flap about its trailing edge, so it moves on its own.
  const drs = new T.Group(), hung = new T.Group();
  drs.position.set(0, 1.037, 2.223);
  hung.position.copy(drs.position).negate();
  drs.add(hung);
  shell.add(drs);
  const moving = assembly(hung);
  moving.add(m.paint, '#ffffff', flap);
  moving.finish();
  decal(hung, flap, painted(1024, 128, ctx => {
    ctx.fillStyle = ivory;
    ctx.font = 'italic 900 104px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('FormulaRL', 512, 68);
  }), (x, y, z) => {
    const c = (y - .938) * Math.sin(.72) + (z - 2.11) * Math.cos(.72), h = (y - .938) * Math.cos(.72) - (z - 2.11) * Math.sin(.72);
    // Only the rear face, below the camber line.
    const camber = -.08 * 4 * (c / .15) * (1 - c / .15) * .15;
    return h < camber + .0005 ? [.5 + x / .98, .5 + (c - .078) / .122] : null;
  });
  add(m.paint, '#ffffff', sheet([
    [1.9, [[.552, .69], [.572, .77], [.574, .85], [.56, .895], [.52, .905]]],
    [2.06, [[.54, .56], [.572, .74], [.578, .92], [.555, .985], [.5, 1.0]]],
    [2.24, [[.535, .56], [.57, .74], [.58, .96], [.55, 1.045], [.47, 1.066]]],
  ], .012));
  add(m.carbon, black, sheet([
    [2.03, [[.505, .3], [.515, .42], [.54, .6]]], [2.12, [[.505, .33], [.515, .44], [.538, .58]]], [2.2, [[.507, .36], [.516, .45], [.536, .57]]],
  ]));
  add(m.carbon, black, wing([[0, .455, 1.94, .15, .32], [.25, .47, 1.94, .15, .34], [.525, .44, 1.95, .13, .3]]));
  add(m.carbon, black, wing([[0, .528, 2.06, .1, .6], [.25, .545, 2.06, .1, .62], [.52, .505, 2.06, .09, .55]]));
  add(m.carbon, black, plate(0, .014, [[1.66, .4], [1.86, .42], [1.93, .62], [1.98, .8], [2.0, .86], [1.94, .87], [1.86, .7], [1.76, .52]]));
  add(m.carbon, black, loft([[1.98, 0, .94, .012, .012], [2.03, 0, .955, .022, .022], [2.2, 0, 1.04, .014, .014]], .8));

  // Floor: raised tunnel mouths, a flat plank edge and the diffuser roof.
  const half = (w: number, top: number, edge: number, bottom: number): Flat[] =>
    [[0, top], [w * .55, top], [w - .06, (top + edge) / 2 + .006], [w, edge], [w, edge - .01], [w - .05, bottom], [0, bottom]];
  add(m.carbon, black, skin([
    [-0.98, half(.38, .2, .2, .185)], [-0.8, half(.62, .19, .188, .172)], [-0.58, half(.74, .155, .13, .115)],
    [-0.25, half(.785, .115, .09, .07)], [0.85, half(.785, .11, .088, .068)], [1.1, half(.69, .12, .092, .07)],
    [1.26, half(.55, .14, .11, .08)], [1.62, half(.53, .24, .225, .205)], [2.04, half(.52, .345, .34, .322)],
  ], { caps: true }));
  add(m.carbon, graphite, sheet([[-0.2, [[.77, .1], [.81, .098], [.83, .118]]], [0.35, [[.78, .1], [.82, .097], [.84, .12]]],
    [0.88, [[.77, .1], [.8, .1], [.82, .135]]]], .007));
  for (const [x, z] of [[.36, -.98], [.47, -.92], [.58, -.84], [.68, -.72]]) {
    add(m.carbon, black, sheet([[z, [[x, .075], [x, .13], [x, .2]]], [z + .16, [[x + .02, .065], [x + .025, .12], [x + .02, .185]]],
      [z + .36, [[x + .07, .06], [x + .075, .09], [x + .07, .12]]]], .007));
  }
  for (const s of [-1, 1]) {
    for (const x of [.16, .29, .41, .515]) {
      add(m.carbon, black, plate(s * x, .006, [[1.3, .09], [1.62, .21], [2.04, .335], [2.05, .25], [1.88, .14], [1.4, .08]]));
    }
  }
  // Gearbox, crash structure, exhaust and rain light.
  add(m.carbon, graphite, loft([[1.2, 0, .3, .12, .12], [1.7, 0, .3, .09, .1], [1.95, 0, .335, .055, .055], [2.14, 0, .35, .042, .05]], .6));
  add(m.alloy, '#5b5148', rod([0, .43, 1.75], [0, .445, 1.96], .052, .055));
  add(m.rubber, recess, rod([0, .445, 1.958], [0, .4452, 1.963], .048));
  box(m.rubber, recess, [0, .352, 2.141], [.062, .078, .006]);
  for (let i = 0; i < 4; i++) box(m.lamps, '#ff2a20', [0, .325 + .018 * i, 2.145], [.05, .011, .004]);
  for (const s of [-1, 1]) box(m.lamps, '#c81c16', [s * .572, .8, 2.247], [.007, .12, .008]);
  return drs;
}

// Helmet artwork wraps the sphere: u runs around it, v up it.
function helmet(shell: T.Group, { add, box }: Parts, m: Finishes) {
  const artwork = painted(1024, 512, ctx => {
    ctx.fillStyle = ivory;
    ctx.fillRect(0, 0, 1024, 512);
    ctx.fillStyle = navy;
    ctx.fillRect(0, 0, 1024, 120);
    ctx.fillStyle = orange;
    ctx.fillRect(0, 120, 1024, 20);
    for (const centre of [0, 512, 1024]) {
      ctx.fillStyle = navy;
      ctx.beginPath();
      ctx.moveTo(centre - 130, 330); ctx.lineTo(centre + 130, 250); ctx.lineTo(centre + 130, 330); ctx.lineTo(centre - 130, 410);
      ctx.fill();
      ctx.fillStyle = orange;
      ctx.beginPath();
      ctx.moveTo(centre - 130, 420); ctx.lineTo(centre + 130, 340); ctx.lineTo(centre + 130, 362); ctx.lineTo(centre - 130, 442);
      ctx.fill();
    }
  });
  const dome = new T.SphereGeometry(1, 40, 28);
  const p = dome.attributes.position;
  for (let i = 0; i < p.count; i++) {
    // Draw the chin forward and narrow the neck.
    const y = p.getY(i), low = Math.max(0, -y), front = Math.max(0, -p.getZ(i));
    p.setXYZ(i, p.getX(i) * (1 - .2 * low), y * .98, p.getZ(i) * (1 - .1 * low) - .12 * front * low);
  }
  dome.scale(.128, .148, .152).translate(0, .885, .128);
  dome.computeVertexNormals();
  const head = new T.Mesh(dome, new T.MeshPhysicalMaterial({ map: artwork, roughness: .35, clearcoat: 1, clearcoatRoughness: .04 }));
  head.castShadow = true;
  shell.add(head);
  // The eye port sits proud of the shell; the sphere's seam is at -x.
  const port = (r: Point, half: number, top: number, bottom: number) =>
    new T.SphereGeometry(1, 30, 10, Math.PI * 1.5 - half, half * 2, top, bottom - top).scale(...r).translate(0, .885, .128);
  // Three's sphere places phi = 3π/2 on -z.
  add(m.rubber, black, port([.1305, .1505, .1555], 1.42, 1.16, 1.78));
  add(m.visor, '#3a4c6b', port([.1325, .1515, .158], 1.33, 1.22, 1.72));
  for (const s of [-1, 1]) add(m.alloy, graphite, rod([s * .122, .895, .11], [s * .134, .895, .11], .016));
  box(m.enamel, orange, [0, .955, -.022], [.09, .012, .004], -.45);
  add(m.carbon, black, oval([0, 1.03, .16], [.022, .012, .05]));
  // Driver's shoulders and restraint, then belts.
  add(m.rubber, navy, loft([[-.02, 0, .62, .15, .06], [.1, 0, .66, .205, .095], [.24, 0, .67, .2, .1]], .75));
  add(m.carbon, black, loft([[.02, 0, .735, .1, .02], [.2, 0, .77, .11, .035]], .7));
  for (const s of [-1, 1]) add(m.rubber, orange, tube([[s * .08, .775, .2], [s * .085, .762, .08], [s * .07, .68, -.03]], .012, 10));
}

function cockpit(shell: T.Group, parts: Parts, m: Finishes) {
  const { add, box } = parts;
  box(m.carbon, recess, [0, 0.48, -0.107], [0.42, 0.152, 0.9]);
  helmet(shell, parts, m);
  // Head surround, thicker behind the shoulders.
  for (const s of [-1, 1]) {
    add(m.rubber, '#15181d', tube([[s * .14, .7, -.56], [s * .19, .705, -.36], [s * .205, .73, -.05], [s * .19, .81, .17], [s * .1, .87, .285]], .03, 24));
    add(m.rubber, navy, tube([[s * 0.163, 0.682, 0.074], [s * 0.188, 0.62, -0.207], [s * 0.143, 0.736, -0.417]], 0.044, 14));
  }
  // Halo: a flattened hoop that tapers forward to one slim pillar.
  const path = new T.CatmullRomCurve3([
    [.225, .74, .4], [.262, .86, .27], [.277, .985, .08], [.27, 1.065, -.14], [.225, 1.1, -.35], [.125, 1.106, -.515], [0, 1.104, -.575],
    [-.125, 1.106, -.515], [-.225, 1.1, -.35], [-.27, 1.065, -.14], [-.277, .985, .08], [-.262, .86, .27], [-.225, .74, .4],
  ].map(p => new T.Vector3(...p)));
  const hoop = new T.TubeGeometry(path, 90, 1, 16), centre = new T.Vector3(), q = hoop.attributes.position;
  for (let i = 0; i < q.count; i++) {
    const t = Math.floor(i / 17) / 90;
    path.getPointAt(t, centre);
    const r = .021 + .008 * Math.abs(2 * t - 1) ** 2;
    q.setXYZ(i, centre.x + (q.getX(i) - centre.x) * r, centre.y + (q.getY(i) - centre.y) * r * .8, centre.z + (q.getZ(i) - centre.z) * r * 1.25);
  }
  hoop.computeVertexNormals();
  add(m.carbon, black, hoop);
  add(m.carbon, black, rod([0, .63, -.8], [0, 1.1, -.565], .013, .011, 3.4));
  add(m.carbon, black, oval([0, 1.098, -.562], [.05, .024, .036]));
  // Dash hood ahead of the steering wheel.
  add(m.carbon, black, loft([[-.76, 0, .61, .06, .03], [-.68, 0, .63, .13, .05], [-.58, 0, .635, .165, .06]], .8));
  add(m.carbon, black, rod([0, 0.64, -0.62], [0, 0.752, -0.449], 0.022, 0.018));
  const controls = new T.Group();
  controls.position.set(0, 0.754, -0.448);
  const wheel = assembly(controls);
  wheel.box(m.carbon, graphite, [0, 0, 0], [0.224, 0.137, 0.049]);
  wheel.box(m.visor, '#102931', [0, 0.012, 0.026], [0.113, 0.069, 0.007]);
  for (const s of [-1, 1]) {
    wheel.add(m.rubber, black, tube([[s * 0.082, 0.055, 0], [s * 0.141, 0.068, 0],
      [s * 0.141, -0.056, 0], [s * 0.08, -0.052, 0]], 0.02, 12));
    for (const [j, tint] of [orange, '#499ddb', navy].entries()) {
      wheel.add(m.enamel, tint, rod([s * 0.085, 0.041 - j * 0.034, 0.023],
        [s * 0.085, 0.041 - j * 0.034, 0.036], 0.011));
    }
    wheel.add(m.carbon, graphite, rod([s * 0.044, -0.045, 0.022], [s * 0.044, -0.045, 0.037], 0.017));
  }
  for (let i = 0; i < 13; i++) {
    wheel.box(m.lamps, i < 5 ? '#2f6bff' : i < 9 ? orange : '#6dbfe2', [(i - 6) * 0.011, 0.058, 0.026],
      [0.006, 0.006, 0.004]);
  }
  for (const side of [-1,1]) {
    wheel.add(m.rubber,graphite,oval([side*.132,.002,.023],[.035,.059,.034]));
    wheel.add(m.enamel,orange,oval([side*.132,.006,.052],[.023,.024,.006]));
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
  return {controls,dash};
}

// Model one wheel facing +X. Mirror inside the roll group so the rolling
// axis and direction stay identical on both sides.
function wheelModel(m: Finishes) {
  const model = new T.Group();
  const { add, finish } = assembly(model);
  function lathe(profile: number[][], segments = 64) {
    return new T.LatheGeometry(profile.map(([r, x]) => new T.Vector2(r, x)), segments).rotateZ(-Math.PI / 2);
  }
  const sidewall = [[0.236, 0.139], [0.248, 0.147], [0.275, 0.152], [0.302, 0.15], [0.326, 0.142], [0.34, 0.131]];
  add(m.rubber, '#17171a', lathe([
    ...sidewall.map(([r, x]) => [r, -x]), [0.3475, -0.118], [0.35, -0.1], [0.3505, 0], [0.35, 0.1], [0.3475, 0.118],
    ...sidewall.slice().reverse(),
  ]));
  // Scrubbed band across the tread, where the tyre meets the road.
  add(m.rubber, '#232224', lathe([[0.3508, -0.092], [0.3514, -0.05], [0.3514, 0.05], [0.3508, 0.092]]));
  add(m.alloy, '#33373c', lathe([[0.2, -0.13], [0.232, -0.142], [0.238, -0.138], [0.23, -0.12], [0.2, -0.1]]));
  add(m.carbon, black, lathe([[0, -0.125], [0.2, -0.13], [0.2, -0.1]], 32));
  // The rim edge stands proud of a dished cover.
  add(m.alloy, '#6d747b', lathe([[0.239, 0.139], [0.236, 0.142], [0.231, 0.14], [0.227, 0.128]]));
  const cover = [[0.227, 0.129], [0.2, 0.13], [0.14, 0.123], [0.07, 0.112], [0.035, 0.108]];
  add(m.carbon, graphite, lathe(cover));
  add(m.alloy, '#24272b', lathe([[0.04, 0.104], [0.036, 0.13], [0.026, 0.13], [0.02, 0.118], [0, 0.118]], 24));
  add(m.enamel, orange, lathe([[0.0355, 0.1305], [0.027, 0.1305]], 24));
  finish();
  const map = painted(1024, 1024, ctx => {
    const metre = 1024 / 0.7;
    ctx.translate(512, 512);
    const ring = (radius: number, width: number, color: string, from = 0, to = Math.PI * 2) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width * metre;
      ctx.beginPath();
      ctx.arc(0, 0, radius * metre, from, to);
      ctx.stroke();
    };
    ring(0.216, 0.007, orange);
    for (let i = 0; i < 3; i++) ring(0.19, 0.012, ivory, i * 2.094, i * 2.094 + 0.9);
    for (let i = 0; i < 10; i++) {
      ctx.save();
      ctx.rotate(i * Math.PI / 5);
      ctx.fillStyle = '#030405';
      ctx.beginPath();
      ctx.ellipse(0.1 * metre, 0, 0.028 * metre, 0.006 * metre, 0.5, 0, 7);
      ctx.fill();
      ctx.restore();
    }
    // Compound band, broken by the lettering.
    for (const start of [0, Math.PI]) ring(0.318, 0.0055, '#d9b21f', start - 0.72, start + 0.72);
    ctx.fillStyle = '#cfd0c8';
    ctx.font = `italic 900 ${0.043 * metre}px Arial`;
    ctx.textAlign = 'center';
    for (const [index, word] of ['FormulaRL', 'SLICK'].entries()) {
      ctx.save();
      const step = (c: string) => (ctx.measureText(c).width / metre + 0.004) / 0.285;
      const total = [...word].reduce((sum, c) => sum + step(c), 0);
      ctx.rotate(index * Math.PI - total / 2);
      for (const c of word) {
        ctx.rotate(step(c) / 2);
        ctx.fillText(c, 0, -0.271 * metre);
        ctx.rotate(step(c) / 2);
      }
      ctx.restore();
    }
  });
  const face = mergeGeometries([lathe(cover), lathe(sidewall.slice().reverse()).toNonIndexed()]
    .map(g => g.index ? g.toNonIndexed() : g))!;
  const p = face.attributes.position, uv = face.attributes.uv;
  for (let i = 0; i < p.count; i++) uv.setXY(i, 0.5 - p.getZ(i) / 0.7, 0.5 + p.getY(i) / 0.7);
  model.add(new T.Mesh(face, new T.MeshStandardMaterial({
    map, alphaTest: 0.45, roughness: 0.6, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2,
  })));
  return model;
}

export function vehicle() {
  const root = new T.Group(), shell = new T.Group();
  root.add(shell);
  const m = materials(), parts = assembly(shell);
  bodywork(parts, m);
  const drs = aerodynamics(shell, parts, m);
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
      pivot.add(roll);
      pivot.position.set(x, 0.35, z);
      shell.add(pivot);
      wheels.push({ pivot, roll, front });

      // Brake drum and duct inside the rim, and the winglet over the front tyre.
      const upright = assembly(pivot), inward = (d: number) => -s * d;
      upright.add(m.carbon, black, rod([inward(0.09), 0, 0], [inward(0.155), 0, 0], 0.196, 0.17));
      upright.add(m.carbon, graphite, loft([[-0.2, inward(0.18), 0, 0.03, 0.1], [0, inward(0.17), 0, 0.045, 0.13], [0.16, inward(0.16), 0, 0.02, 0.09]], 0.6));
      if (front) {
        for (let i = 0; i < 9; i++) {
          const a = -0.62 + i * 0.12, r = 0.378;
          upright.add(m.carbon, black, new T.BoxGeometry(0.05, 0.004, r * 0.125)
            .rotateX(a).translate(inward(0.145), r * Math.cos(a), r * Math.sin(a)));
        }
        upright.add(m.carbon, black, rod([inward(0.17), 0.12, 0], [inward(0.17), 0.377, -0.04], 0.008, 0.005, 4));
      }
      upright.finish();

      // Faired wishbones, push or pull rod, track rod and rear half-shaft.
      for (const level of [0.225, 0.46]) {
        for (const end of [-1, 1]) {
          const anchorZ = z + (front ? end * 0.25 + 0.12 : end * 0.25 - 0.1);
          const height = front ? (level < 0.3 ? 0.33 : 0.46) : level - 0.04;
          parts.add(m.carbon, black, rod([s * 0.06, height, anchorZ], [s * 0.7, level, z + end * 0.03], 0.0085, 0.0075, 3.6));
        }
      }
      parts.add(m.carbon, black, rod([s * 0.68, front ? 0.25 : 0.44, z], [s * 0.08, front ? 0.49 : 0.25, z - 0.07], 0.009, 0.009, 2.4));
      parts.add(m.carbon, black, rod([s * 0.07, 0.35, z - 0.12], [s * 0.7, 0.35, z - 0.12], 0.008, 0.008, 3));
      if (!front) parts.add(m.carbon, black, rod([s * 0.076, 0.33, z], [s * 0.72, 0.35, z], 0.026, 0.026, 1.6));
    }
  }
  parts.finish();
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
    new T.MeshBasicMaterial({ color: '#0a0c11', alphaMap: opacity, transparent: true, opacity: 0.8, depthWrite: false }));
  contact.position.y = 0.024;
  root.add(contact);
  return { root, wheels, drs, ...cockpitParts };
}
