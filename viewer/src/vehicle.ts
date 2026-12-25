import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

type Point = [number, number, number];
type Flat = [number, number];
type Section = [z: number, x: number, y: number, halfWidth: number, halfHeight: number];
type Station = [z: number, outline: Flat[]];
const black = '#0c0d0f', graphite = '#191b1e', recess = '#040506';
// Dimensions of a 2025 Formula 1 car, in metres from the centre of gravity.
const axles = { front: -1.944, rear: 1.656 };
export const wheelRadius = 0.36;
const navy = '#0a2358', ivory = '#e8ede7', orange = '#f0531c';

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
// above. The shader repeats this layout: flanks in the top half, plan below.
const sheetStart = -3.05, sheetLength = 5.8, sheetPixels = 4096;
function livery() {
  const scale = sheetPixels / sheetLength, flank = sheetPixels / 4;
  return painted(sheetPixels, sheetPixels, ctx => {
    ctx.fillStyle = navy;
    ctx.fillRect(0, 0, sheetPixels, sheetPixels);
    const seams = [-1.98, -0.8, 0.7, 1.36];
    function polygon(color: string, points: number[][]) {
      ctx.fillStyle = color;
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.fill();
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const side of [0, 1]) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, side * flank, sheetPixels, flank);
      ctx.clip();
      // Both flanks are drawn as seen from outside, so lettering reads normally.
      const at = (z: number, y: number) =>
        [(side ? sheetStart + sheetLength - z : z - sheetStart) * scale, (side + 1) * flank - y * scale];
      const band = (color: string, points: number[][]) => polygon(color, points.map(([z, y]) => at(z, y)));
      band(orange, [[-3.05, 0], [-2.62, 0], [-2.78, 1.4], [-3.05, 1.4]]);
      band(ivory, [[-2.6, 0], [-2.575, 0], [-2.735, 1.4], [-2.76, 1.4]]);
      // Slashes sweep up over the engine cover and thin out forwards.
      for (const [z, width] of [[0.62, .012], [0.68, .022], [0.75, .04], [0.85, .07]]) {
        band(orange, [[z, .3], [z + width, .3], [z + .62 + width, 1.2], [z + .62, 1.2]]);
      }
      band(orange, [[1.0, .3], [2.0, .3], [2.0, 1.2], [1.62, 1.2]]);
      band(ivory, [[1.0, .3], [1.018, .3], [1.638, 1.2], [1.62, 1.2]]);
      // The undercut and the lower chassis stay in bare black.
      band('#08090b', [[-2.0, 0], [2.1, 0], [1.6, .19], [1.2, .215], [.75, .29], [.3, .39], [-.1, .455], [-.42, .5], [-.6, .36], [-1.3, .33], [-2.0, .33]]);
      band(orange, [[-.42, .5], [-.1, .455], [.3, .39], [.75, .29], [1.2, .215], [1.2, .23], [.75, .308], [.3, .41], [-.1, .472], [-.42, .515]]);
      // Rear endplates.
      band(navy, [[2.0, 0], [2.75, 0], [2.75, 1.4], [2.0, 1.4]]);
      band(orange, [[2.0, .5], [2.24, .5], [2.62, 1.0], [2.62, 1.3], [2.42, 1.0], [2.0, .62]]);
      band(ivory, [[2.27, .5], [2.292, .5], [2.62, .935], [2.62, .965]]);
      ctx.strokeStyle = 'rgba(0,2,8,.75)';
      ctx.lineWidth = .004 * scale;
      for (const z of seams) {
        ctx.beginPath();
        ctx.moveTo(at(z, 0)[0], at(z, 0)[1]);
        ctx.lineTo(at(z, 1.4)[0], at(z, 1.4)[1]);
        ctx.stroke();
        for (let y = 0.1; y < 1.2; y += 0.07) {
          ctx.fillStyle = '#6d7784';
          ctx.beginPath();
          ctx.arc(at(z + 0.022, y)[0], at(z, y)[1], .004 * scale, 0, 7);
          ctx.fill();
        }
      }
      const word = (text: string, z: number, y: number, size: number, color: string, tilt = 0) => {
        ctx.save();
        ctx.translate(at(z, y)[0], at(z, y)[1]);
        ctx.rotate(side ? -tilt : tilt);
        ctx.font = `italic 900 ${size * scale}px Arial`;
        ctx.fillStyle = color;
        ctx.fillText(text, 0, 0);
        ctx.restore();
      };
      word('FormulaRL', 0.12, .525, .125, ivory, .1);
      word('12', .84, .77, .2, ivory, .12);
      word('DAGGER', 1.3, .5, .062, ivory, .2);
      word('FORMULARL', -1.42, .52, .075, ivory, -.04);
      word('PPO', -2.1, .435, .065, ivory, -.25);
      ctx.restore();
    }
    // Plan view: x runs up the sheet from the right-hand side to the left.
    const plan = (z: number, x: number): Flat => [(z - sheetStart) * scale, sheetPixels * .75 - x * scale];
    const band = (color: string, points: number[][]) => polygon(color, points.map(([z, x]) => plan(z, x)));
    band(orange, [[-3.05, -.2], [-2.75, -.2], [-2.67, 0], [-2.75, .2], [-3.05, .2]]);
    band(ivory, [[-2.72, -.2], [-2.64, 0], [-2.72, .2], [-2.695, .2], [-2.615, 0], [-2.695, -.2]]);
    for (const s of [-1, 1]) {
      // Outer halves of the front flaps and the tail of the engine cover.
      band(orange, [[-2.8, s * .66], [-2.2, s * .74], [-2.2, s * 1.2], [-2.8, s * 1.2]]);
      band(ivory, [[-2.8, s * .632], [-2.2, s * .712], [-2.2, s * .728], [-2.8, s * .648]]);
      band(orange, [[1.0, s * .4], [1.62, 0], [2.0, 0], [2.0, s * .4]]);
      // Pinstripe along the pod shoulder.
      band(orange, [[-.42, s * .69], [.3, s * .7], [.9, s * .58], [.9, s * .57], [.3, s * .688], [-.42, s * .678]]);
      // Cooling louvres on the pod shoulder.
      for (let i = 0; i < 12; i++) {
        const z = .1 + i * .045, x = .5 - i * .01;
        band('#02040a', [[z, s * (x - .1)], [z + .017, s * (x - .108)], [z + .017, s * (x + .085)], [z, s * (x + .09)]]);
        band('#4a6396', [[z + .017, s * (x - .108)], [z + .022, s * (x - .108)], [z + .022, s * (x + .085)], [z + .017, s * (x + .085)]]);
      }
    }
    ctx.strokeStyle = 'rgba(0,2,8,.75)';
    ctx.lineWidth = .004 * scale;
    for (const z of seams) ctx.strokeRect(...plan(z, .8), 0, 1.6 * scale);
    ctx.strokeRect(...plan(-1.6, .08), .3 * scale, .16 * scale);
    const top = (text: string, z: number, x: number, size: number, turn: number) => {
      ctx.save();
      ctx.translate(...plan(z, x));
      ctx.rotate(turn);
      ctx.font = `italic 900 ${size * scale}px Arial`;
      ctx.fillStyle = ivory;
      ctx.fillText(text, 0, 0);
      ctx.restore();
    };
    top('12', -2.32, 0, .21, Math.PI / 2);
    top('FormulaRL', -1.15, 0, .075, 0);
    for (const s of [-1, 1]) top('RL', -2.4, s * .85, .1, Math.PI / 2);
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
    const metres = sheetLength.toFixed(3);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D livery;')
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 facing = abs(normalize(vFacing));
        float along = (vPlace.z + ${(-sheetStart).toFixed(3)}) / ${metres}, high = clamp(vPlace.y / ${metres}, 0.002, 0.248);
        vec3 flank = texture2D(livery, vPlace.x > 0.0 ? vec2(1.0 - along, 0.5 + high) : vec2(along, 0.75 + high)).rgb;
        vec3 above = texture2D(livery, vec2(along, 0.25 + clamp(vPlace.x, -1.4, 1.4) / ${metres})).rgb;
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
  // Long nose, then a high survival cell that is nearly level from the front
  // axle to the cockpit. The first two feature lines part to form its opening.
  add(m.paint, '#ffffff', skin([
    [-2.98, [[0, .222], [.055, .221], [.095, .212], [.112, .197], [.104, .18], [.055, .171], [0, .17]]],
    [-2.94, [[0, .246], [.066, .244], [.114, .232], [.134, .208], [.124, .182], [.066, .168], [0, .167]]],
    [-2.80, [[0, .287], [.07, .285], [.124, .269], [.148, .234], [.138, .196], [.074, .176], [0, .175]]],
    [-2.50, [[0, .388], [.074, .386], [.132, .368], [.16, .322], [.152, .262], [.086, .23], [0, .228]]],
    [-2.15, [[0, .507], [.082, .505], [.146, .486], [.178, .43], [.172, .35], [.1, .3], [0, .297]]],
    [-1.90, [[0, .572], [.092, .571], [.164, .553], [.198, .49], [.192, .38], [.112, .313], [0, .308]]],
    [-1.50, [[0, .614], [.105, .614], [.186, .597], [.224, .52], [.216, .37], [.13, .295], [0, .288]]],
    [-1.05, [[0, .642], [.112, .643], [.205, .627], [.25, .54], [.242, .36], [.15, .27], [0, .262]]],
    [-0.80, [[0, .655], [.115, .657], [.215, .637], [.268, .545], [.262, .35], [.165, .247], [0, .238]]],
    [-0.62, [[.125, .6], [.16, .668], [.238, .648], [.288, .55], [.285, .35], [.18, .22], [0, .21]]],
    [-0.30, [[.2, .58], [.225, .68], [.284, .662], [.318, .56], [.316, .35], [.2, .19], [0, .18]]],
    [0.05, [[.212, .6], [.235, .71], [.288, .69], [.328, .58], [.326, .35], [.2, .17], [0, .16]]],
    [0.34, [[.19, .66], [.215, .785], [.267, .76], [.322, .6], [.33, .36], [.2, .16], [0, .15]]],
    [0.55, [[.1, .66], [.13, .72], [.18, .7], [.25, .55], [.26, .36], [.16, .16], [0, .15]]],
  ], { caps: false }));
  add(m.paint, '#ffffff', loft([[-3.0, 0, .196, .09, .018], [-2.975, 0, .197, .111, .027]], 0.8));
  // Keel and the splitter under the driver's legs.
  add(m.carbon, black, loft([
    [-1.35, 0, .2, .05, .02], [-1.1, 0, .17, .13, .05], [-0.6, 0, .16, .27, .08], [0.4, 0, .17, .3, .08], [1.4, 0, .2, .16, .1],
  ], 0.5));
  add(m.carbon, black, loft([[-1.32, 0, .075, .1, .008], [-1.2, 0, .07, .17, .014], [-.7, 0, .07, .2, .016]], .5));

  // Engine cover: tall behind the roll hoop, tightly waisted at the gearbox.
  add(m.paint, '#ffffff', skin([
    [0.29, [[0, .88], [.09, .875], [.17, .84], [.228, .75], [.265, .675], [.335, .635], [.44, .612]]],
    [0.58, [[0, 1.0], [.055, .985], [.112, .9], [.158, .76], [.205, .65], [.29, .59], [.42, .56]]],
    [0.92, [[0, .925], [.038, .91], [.078, .82], [.115, .69], [.155, .575], [.23, .51], [.34, .475]]],
    [1.30, [[0, .765], [.026, .75], [.052, .675], [.076, .575], [.1, .485], [.145, .42], [.21, .375]]],
    [1.70, [[0, .6], [.022, .59], [.04, .54], [.054, .475], [.068, .41], [.09, .355], [.12, .315]]],
    [2.06, [[0, .5], [.018, .495], [.032, .465], [.042, .42], [.048, .375], [.05, .34], [.05, .31]]],
  ]));
  add(m.paint, '#ffffff', loft([
    [0.235, 0, 1.03, .108, .078], [0.255, 0, 1.031, .124, .094], [0.4, 0, 1.02, .128, .108],
    [0.62, 0, .97, .098, .112], [0.9, 0, .872, .048, .085], [1.12, 0, .78, .02, .06],
  ], 0.8));
  add(m.rubber, recess, loft([[0.23, 0, 1.03, .098, .068], [0.245, 0, 1.03, .1, .07]], 0.8));
  box(m.carbon, graphite, [0, 1.03, .232], [.01, .136, .012]);
  for (const s of [-1, 1]) add(m.carbon, graphite, rod([s * .09, .985, .232], [0, 1.01, .232], .006));
  // Shark fin.
  add(m.paint, '#ffffff', plate(0, 0.008, [[0.55, 1.03], [0.7, 1.07], [1.05, 1.0], [1.7, .875], [1.98, .83], [2.02, .8], [2.04, .52], [1.2, .75]]));
  // Camera pod and antennas.
  add(m.carbon, black, loft([[0.31, 0, 1.145, .018, .022], [0.5, 0, 1.14, .02, .03]], 0.7));
  add(m.enamel, '#d8c022', loft([[0.29, 0, 1.18, .075, .01], [0.31, 0, 1.18, .088, .018], [0.38, 0, 1.18, .088, .014], [.41, 0, 1.18, .08, .006]], 0.6));
  for (const s of [-1, 1]) add(m.visor, recess, rod([s * .062, 1.181, .286], [s * .062, 1.181, .297], .012));
  add(m.carbon, black, rod([0, .62, -1.42], [0, .76, -1.38], .004, .002));
  add(m.alloy, graphite, rod([0, .54, -2.0], [0, .645, -2.0], .005));
  add(m.alloy, graphite, rod([0, .645, -2.0], [0, .645, -2.09], .004));
  for (const s of [-1, 1]) {
    // Nose cameras, and the vanity panel gap ahead of the bulkhead.
    add(m.carbon, black, loft([[-2.6, s * .205, .335, .008, .01], [-2.57, s * .205, .335, .018, .02], [-2.49, s * .205, .338, .018, .02], [-2.44, s * .205, .34, .008, .01]], .8));
    add(m.carbon, black, rod([s * .14, .33, -2.53], [s * .2, .335, -2.53], .006, .006, 3));
  }

  // Sidepods: a wide letterbox inlet under a forward upper lip, a deep undercut,
  // and a broad ramp that carries the air down to the coke-bottle waist.
  const inlet: Flat[] = [[.31, .62], [.49, .626], [.68, .618], [.738, .598], [.744, .545], [.69, .506], [.44, .488], [.325, .492], [.298, .555]];
  add(m.paint, '#ffffff', skin([
    [-0.43, inlet],
    [-0.41, [[.3, .632], [.49, .638], [.69, .63], [.752, .606], [.758, .545], [.7, .494], [.44, .47], [.32, .47], [.285, .555]]],
    [-0.25, [[.28, .643], [.48, .65], [.715, .639], [.786, .606], [.792, .53], [.725, .468], [.44, .41], [.335, .28], [.26, .45]]],
    [0.05, [[.26, .641], [.48, .645], [.725, .628], [.797, .586], [.8, .498], [.725, .425], [.45, .33], [.34, .135], [.24, .4]]],
    [0.38, [[.23, .622], [.46, .62], [.715, .59], [.795, .538], [.797, .44], [.715, .362], [.47, .235], [.34, .105], [.2, .36]]],
    [0.72, [[.19, .573], [.43, .557], [.68, .508], [.77, .447], [.772, .352], [.69, .272], [.49, .16], [.33, .1], [.17, .3]]],
    [1.02, [[.15, .497], [.35, .468], [.565, .404], [.658, .336], [.66, .256], [.585, .186], [.43, .12], [.27, .1], [.13, .27]]],
    [1.34, [[.11, .413], [.225, .386], [.35, .33], [.415, .27], [.412, .212], [.355, .16], [.27, .125], [.17, .115], [.1, .25]]],
    [1.76, [[.06, .375], [.11, .357], [.155, .318], [.175, .27], [.17, .225], [.14, .188], [.1, .172], [.06, .167], [.05, .26]]],
  ], { closed: true, caps: true, detail: 12 }));
  add(m.paint, '#ffffff', sheet([
    [-0.56, [[.34, .613], [.5, .622], [.655, .611], [.715, .588]]], [-0.5, [[.318, .621], [.49, .63], [.665, .618], [.732, .588]]],
    [-0.4, [[.3, .624], [.49, .634], [.675, .621], [.745, .586]]],
  ], .014));
  const inner = (z: number, f: number): Station => [z, inlet.map(([x, y]) => [.515 + (x - .515) * f, .558 + (y - .558) * (f - .06)])];
  add(m.rubber, recess, skin([inner(-0.434, .95), inner(-0.42, .96)], { closed: true, caps: true, detail: 1 }));
  for (const s of [-1, 1]) {
    for (const x of [.42, .52, .62]) box(m.carbon, graphite, [s * x, .558, -.434], [.005, .1, .012]);
    // Mirrors: a housing inside a turning vane, on two thin stays.
    add(m.carbon, black, rod([s * .27, .66, -.6], [s * .57, .775, -.56], .007, .007, 2.8));
    add(m.carbon, black, rod([s * .6, .63, -.44], [s * .635, .74, -.53], .006, .006, 3));
    add(m.paint, '#ffffff', loft([[-0.625, s * .605, .79, .05, .012], [-0.6, s * .605, .792, .098, .034],
      [-0.54, s * .605, .793, .112, .042], [-0.5, s * .605, .793, .11, .041]], 0.6));
    add(m.visor, '#8d9ba6', loft([[-0.501, s * .605, .793, .1, .032], [-0.497, s * .605, .793, .1, .032]], 0.6));
    add(m.carbon, black, tube([[s * .5, .737, -.56], [s * .7, .74, -.55], [s * .735, .77, -.55], [s * .735, .82, -.545], [s * .7, .85, -.54]], .006, 18));
  }
}

function aerodynamics(shell: T.Group, { add, box }: Parts, m: Finishes) {
  // Front wing: four elements, low outboard of the nose and swept to the tips.
  add(m.carbon, black, wing([[0, .137, -2.98, .26, .04], [.2, .126, -2.98, .26, .05], [.45, .076, -2.93, .27, .07],
    [.7, .076, -2.83, .26, .1], [.9, .1, -2.73, .23, .15], [.98, .13, -2.69, .2, .18]], .07));
  add(m.carbon, black, wing([[.08, .168, -2.735, .12, .22], [.45, .115, -2.68, .125, .3], [.7, .12, -2.59, .12, .34],
    [.9, .152, -2.515, .11, .36], [.98, .18, -2.5, .1, .36]]));
  add(m.paint, '#ffffff', wing([[.1, .21, -2.632, .11, .4], [.45, .17, -2.575, .12, .5], [.7, .177, -2.49, .11, .54],
    [.9, .206, -2.425, .095, .54], [.98, .23, -2.415, .085, .5]]));
  add(m.paint, '#ffffff', wing([[.12, .268, -2.545, .1, .55], [.45, .242, -2.485, .11, .7], [.7, .248, -2.41, .1, .72],
    [.9, .266, -2.355, .08, .7], [.98, .28, -2.35, .07, .6]]));
  // Endplate, turned outwards towards the tyre, with its foot and dive plane.
  add(m.paint, '#ffffff', sheet([
    [-2.74, [[.962, .07], [.978, .105], [.975, .15]]], [-2.6, [[.955, .056], [.985, .15], [.975, .27]]],
    [-2.42, [[.96, .055], [.992, .18], [.978, .338]]], [-2.28, [[.975, .1], [1.0, .21], [.985, .345]]],
  ]));
  add(m.carbon, graphite, sheet([[-2.72, [[.95, .062], [.985, .06], [1.0, .07]]], [-2.3, [[.95, .06], [.99, .057], [1.0, .078]]]], .008));
  for (const s of [-1, 1]) {
    // Slot-gap separators between the elements.
    for (const x of [.3, .55]) for (const [z, y, tilt] of [[-2.665, .11, .3], [-2.56, .162, .5], [-2.47, .232, .75]]) {
      box(m.alloy, graphite, [s * x, y + .012, z], [.004, .03, .06], -tilt);
    }
  }

  // Rear wing: a deep spooned main plane under a tall flap, both rolling into
  // the endplates.
  add(m.carbon, black, wing([[0, .82, 2.03, .29, .2], [.25, .832, 2.03, .285, .21], [.44, .872, 2.04, .255, .22], [.565, .915, 2.07, .21, .24]], .1, .11));
  const flap = wing([[0, .932, 2.275, .195, .74], [.3, .938, 2.277, .192, .74], [.48, .952, 2.285, .18, .72], [.555, .965, 2.295, .165, .68]], .08, .08);
  // DRS swings the flap about its trailing edge, so it moves on its own.
  const drs = new T.Group(), hung = new T.Group();
  drs.position.set(0, 1.063, 2.419);
  hung.position.copy(drs.position).negate();
  drs.add(hung);
  shell.add(drs);
  const moving = assembly(hung);
  moving.add(m.paint, '#ffffff', flap);
  moving.finish();
  decal(hung, flap, painted(1024, 160, ctx => {
    ctx.fillStyle = ivory;
    ctx.font = 'italic 900 138px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('FormulaRL', 512, 86);
  }), (x, y, z) => {
    const c = (y - .932) * Math.sin(.74) + (z - 2.275) * Math.cos(.74), h = (y - .932) * Math.cos(.74) - (z - 2.275) * Math.sin(.74);
    // Only the rear face, below the camber line.
    const camber = -.08 * 4 * (c / .195) * (1 - c / .195) * .195;
    return h < camber + .0005 ? [.5 + x / .98, .5 + (c - .1) / .153] : null;
  });
  add(m.paint, '#ffffff', sheet([
    [2.04, [[.548, .67], [.572, .77], [.576, .86], [.562, .915], [.52, .928]]],
    [2.22, [[.532, .54], [.57, .73], [.58, .93], [.558, 1.005], [.5, 1.02]]],
    [2.44, [[.525, .54], [.567, .73], [.582, .975], [.552, 1.075], [.46, 1.096]]],
  ], .012));
  add(m.carbon, black, sheet([
    [2.1, [[.5, .3], [.51, .42], [.533, .58]]], [2.24, [[.5, .34], [.512, .44], [.531, .56]]], [2.36, [[.502, .38], [.512, .46], [.53, .55]]],
  ]));
  add(m.carbon, black, wing([[0, .475, 2.08, .17, .34], [.25, .49, 2.08, .17, .36], [.52, .45, 2.09, .15, .32]]));
  add(m.carbon, black, wing([[0, .555, 2.215, .12, .62], [.25, .572, 2.215, .12, .64], [.515, .52, 2.215, .105, .57]]));
  // Swan-neck pylon and the DRS actuator.
  add(m.carbon, black, plate(0, .016, [[1.8, .42], [2.0, .44], [2.03, .62], [2.06, .78], [2.12, .88], [2.2, .9], [2.18, .93], [2.06, .93], [1.98, .82], [1.92, .6]]));
  add(m.carbon, black, loft([[2.1, 0, .95, .012, .012], [2.16, 0, .97, .024, .024], [2.38, 0, 1.06, .014, .014]], .8));

  // Floor: raised tunnel mouths, a flat plank edge and the diffuser roof.
  const half = (w: number, top: number, edge: number, bottom: number): Flat[] =>
    [[0, top], [w * .55, top], [w - .06, (top + edge) / 2 + .006], [w, edge], [w, edge - .01], [w - .05, bottom], [0, bottom]];
  add(m.carbon, black, skin([
    [-1.04, half(.5, .222, .22, .206)], [-0.86, half(.7, .21, .2, .186)], [-0.58, half(.785, .165, .14, .125)],
    [-0.22, half(.8, .118, .09, .072)], [0.9, half(.8, .112, .088, .07)], [1.12, half(.7, .12, .092, .072)],
    [1.3, half(.555, .14, .11, .08)], [1.72, half(.535, .235, .22, .2)], [2.2, half(.525, .36, .355, .337)],
  ], { caps: true }));
  // Edge wing with its supports, and the fences at the tunnel mouths.
  add(m.carbon, graphite, sheet([[-0.3, [[.775, .125], [.815, .118], [.835, .14]]], [0.3, [[.785, .118], [.825, .108], [.845, .135]]],
    [0.92, [[.775, .12], [.808, .112], [.825, .16]]]], .007));
  for (const s of [-1, 1]) for (let i = 0; i < 6; i++) box(m.alloy, graphite, [s * .81, .112, -.2 + i * .2], [.05, .02, .004]);
  for (const [x, z] of [[.31, -1.03], [.41, -1.01], [.51, -.97], [.61, -.88]]) {
    add(m.carbon, black, sheet([[z, [[x, .07], [x, .14], [x, .215]]], [z + .18, [[x + .025, .06], [x + .03, .13], [x + .025, .195]]],
      [z + .42, [[x + .085, .06], [x + .09, .095], [x + .085, .13]]]], .007));
  }
  for (const s of [-1, 1]) {
    for (const x of [.16, .29, .41, .515]) {
      add(m.carbon, black, plate(s * x, .006, [[1.36, .09], [1.72, .2], [2.2, .35], [2.22, .25], [2.02, .13], [1.48, .075]]));
    }
  }
  // Gearbox, crash structure, exhaust and rain light.
  add(m.carbon, graphite, loft([[1.3, 0, .3, .12, .12], [1.8, 0, .31, .085, .1], [2.1, 0, .35, .055, .055], [2.42, 0, .37, .04, .048]], .6));
  add(m.alloy, '#6b5d50', rod([0, .455, 1.95], [0, .475, 2.17], .056, .06));
  add(m.rubber, recess, rod([0, .475, 2.168], [0, .4752, 2.173], .053));
  for (const s of [-1, 1]) add(m.alloy, '#5b5148', rod([s * .068, .425, 1.98], [s * .068, .43, 2.12], .018));
  box(m.rubber, recess, [0, .37, 2.421], [.062, .078, .006]);
  for (let i = 0; i < 4; i++) box(m.lamps, '#ff2a20', [0, .343 + .018 * i, 2.425], [.05, .011, .004]);
  for (const s of [-1, 1]) box(m.lamps, '#c81c16', [s * .572, .82, 2.447], [.007, .13, .008]);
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
    [.225, .74, .42], [.262, .84, .28], [.277, .935, .08], [.27, .995, -.14], [.225, 1.025, -.36], [.125, 1.034, -.53], [0, 1.033, -.59],
    [-.125, 1.034, -.53], [-.225, 1.025, -.36], [-.27, .995, -.14], [-.277, .935, .08], [-.262, .84, .28], [-.225, .74, .42],
  ].map(p => new T.Vector3(...p)));
  const hoop = new T.TubeGeometry(path, 90, 1, 16), centre = new T.Vector3(), q = hoop.attributes.position;
  for (let i = 0; i < q.count; i++) {
    const t = Math.floor(i / 17) / 90;
    path.getPointAt(t, centre);
    const r = .026 + .009 * Math.abs(2 * t - 1) ** 2;
    q.setXYZ(i, centre.x + (q.getX(i) - centre.x) * r, centre.y + (q.getY(i) - centre.y) * r * .8, centre.z + (q.getZ(i) - centre.z) * r * 1.25);
  }
  hoop.computeVertexNormals();
  add(m.carbon, black, hoop);
  add(m.carbon, black, rod([0, .635, -.86], [0, 1.028, -.58], .015, .013, 4));
  add(m.carbon, black, oval([0, 1.028, -.577], [.055, .024, .04]));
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
function wheelModel(m: Finishes, halfWidth: number) {
  const model = new T.Group();
  const { add, finish } = assembly(model);
  function lathe(profile: number[][], segments = 64) {
    return new T.LatheGeometry(profile.map(([r, x]) => new T.Vector2(r, x + Math.sign(x) * (halfWidth - .152))), segments).rotateZ(-Math.PI / 2);
  }
  const sidewall = [[0.236, 0.139], [0.248, 0.147], [0.275, 0.152], [0.306, 0.15], [0.333, 0.142], [0.349, 0.13]];
  add(m.rubber, '#17171a', lathe([
    ...sidewall.map(([r, x]) => [r, -x]), [0.3565, -0.117], [0.3595, -0.1], [0.3605, 0], [0.3595, 0.1], [0.3565, 0.117],
    ...sidewall.slice().reverse(),
  ]));
  // Scrubbed band across the tread, where the tyre meets the road.
  add(m.rubber, '#232224', lathe([[0.3602, -0.092], [0.361, -0.05], [0.361, 0.05], [0.3602, 0.092]]));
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
    const metre = 1024 / 0.74;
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
    // Soft-compound band, broken by the lettering.
    for (const start of [0, Math.PI]) {
      ring(0.322, 0.014, '#d8201f', start - 0.8, start + 0.8);
      ring(0.262, 0.004, '#d8201f', start - 0.8, start + 0.8);
    }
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
  for (let i = 0; i < p.count; i++) uv.setXY(i, 0.5 - p.getZ(i) / 0.74, 0.5 + p.getY(i) / 0.74);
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
  const wheels: { pivot: T.Group; roll: T.Group; front: boolean }[] = [];
  for (const front of [true, false]) {
    // 305 mm and 405 mm tyres, flush with a car 2 m wide.
    const halfWidth = front ? .1525 : .2025, track = 1 - halfWidth, z = front ? axles.front : axles.rear;
    const model = wheelModel(m, halfWidth);
    for (const s of [-1, 1]) {
      const pivot = new T.Group(), roll = new T.Group();
      const wheel = model.clone();
      if (s < 0) wheel.rotation.y = Math.PI;
      roll.add(wheel);
      pivot.add(roll);
      pivot.position.set(s * track, wheelRadius, z);
      shell.add(pivot);
      wheels.push({ pivot, roll, front });

      // Brake drum and duct inside the rim.
      const upright = assembly(pivot), inward = (d: number) => -s * (d + halfWidth - .152), hub = track - halfWidth - .01;
      upright.add(m.carbon, black, rod([inward(0.09), 0, 0], [inward(0.158), 0, 0], 0.205, 0.18));
      upright.add(m.carbon, graphite, loft([[-0.22, inward(0.185), 0, 0.03, 0.11], [0, inward(0.175), 0, 0.045, 0.14], [0.16, inward(0.16), 0, 0.02, 0.1]], 0.6));
      if (front) {
        // Wake deflector curving over the inner half of the tyre.
        const r = .386, w = .042;
        upright.add(m.carbon, black, new T.LatheGeometry([[r, w], [r, -w], [r + .006, -w], [r + .006, w], [r, w]]
          .map(([y, x]) => new T.Vector2(y, x)), 40, -.8 - Math.PI / 2, 1.3).rotateZ(-Math.PI / 2).translate(inward(.12), 0, 0));
        upright.add(m.carbon, black, rod([inward(0.175), 0.1, 0], [inward(0.15), 0.392, -0.03], 0.009, 0.006, 5));
      } else {
        // Cascade of winglets on the inner face of the rear drum.
        for (let i = 0; i < 6; i++) {
          upright.add(m.carbon, black, new T.BoxGeometry(.075, .004, .13 - .008 * i).rotateX(-.35 - .05 * i)
            .translate(inward(.2), -.18 + i * .075, .13 - Math.abs(i - 2.5) * .012));
        }
        upright.add(m.carbon, black, new T.BoxGeometry(.004, .42, .1).translate(inward(.238), .01, .13));
      }
      upright.finish();

      // Faired wishbones, push or pull rod, track rod and rear half-shaft.
      const arm = (from: Point, to: Point, radius = .009, chord = 4.4) =>
        parts.add(m.carbon, black, rod([s * from[0], from[1], z + from[2]], [s * to[0], to[1], z + to[2]], radius, radius * .9, chord));
      if (front) {
        for (const end of [-1, 1]) {
          arm([.17, .52 + .02 * end, end * .24 + .12], [hub, .5, end * .03]);
          arm([.15, .335, end * .26 + .14], [hub, .225, end * .03]);
        }
        arm([hub, .26, .02], [.17, .535, .06], .01, 2.6);
        arm([.17, .43, -.17], [hub, .4, -.13], .008, 3.4);
      } else {
        for (const end of [-1, 1]) {
          arm([.075, .43, end * .22 - .12], [hub, .5, end * .03]);
          arm([.09, .27, end * .25 - .1], [hub, .235, end * .03]);
        }
        arm([hub, .47, 0], [.08, .27, -.09], .01, 2.6);
        arm([.08, .3, .16], [hub, .33, .14], .008, 3.4);
        arm([.076, .34, 0], [hub, wheelRadius, 0], .027, 1.6);
      }
    }
  }
  parts.finish();
  const size = 128;
  const alpha = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = Math.abs((x / (size - 1) - 0.5) * 3);
      const z = (0.5 - y / (size - 1)) * 6.4;
      const body = Math.hypot(dx / 1.14, (z + .2) / 2.75), middle = (axles.front + axles.rear) / 2;
      const tread = Math.hypot((dx - (z < middle ? .85 : .8)) / (z < middle ? .235 : .285), (Math.abs(z - middle) - 1.8) / 0.26);
      const shade = Math.max(0.66 * (1 - T.MathUtils.smoothstep(body, 0.46, 1)),
        1 - T.MathUtils.smoothstep(tread, 0.24, 1));
      alpha[(y * size + x) * 4 + 1] = Math.round(255 * shade);
    }
  }
  const opacity = new T.DataTexture(alpha, size, size);
  opacity.minFilter = opacity.magFilter = T.LinearFilter;
  opacity.needsUpdate = true;
  const contact = new T.Mesh(new T.PlaneGeometry(3, 6.4).rotateX(-Math.PI / 2),
    new T.MeshBasicMaterial({ color: '#0a0c11', alphaMap: opacity, transparent: true, opacity: 0.8, depthWrite: false }));
  contact.position.y = 0.024;
  root.add(contact);
  return { root, wheels, drs, ...cockpitParts };
}
