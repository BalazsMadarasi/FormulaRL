import * as T from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries, toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

// Models for instancing. White vertices take the colour of the instance, all
// others keep their own.
const coat = '#ffffff', glass = '#0b1014', rubber = '#141517', trim = '#24282c', chrome = '#9aa2a6';

function model() {
  const parts: T.BufferGeometry[] = [];
  function add(color: string, geometry: T.BufferGeometry) {
    const g = geometry.index ? geometry.toNonIndexed() : geometry;
    g.deleteAttribute('uv');
    const rgb = new T.Color(color), colors = new Float32Array(g.attributes.position.count * 3);
    for (let i = 0; i < colors.length; i += 3) rgb.toArray(colors, i);
    parts.push(g.setAttribute('color', new T.BufferAttribute(colors, 3)));
  }
  return {
    add, finish: () => mergeGeometries(parts),
    box: (color: string, x: number, y: number, z: number, w: number, h: number, l: number) =>
      add(color, new T.BoxGeometry(w, h, l).translate(x, y, z)),
    // Side elevation in x and y, extruded symmetrically across z.
    profile(color: string, shape: T.Shape, width: number, bevel: number) {
      add(color, toCreasedNormals(new T.ExtrudeGeometry(shape, {
        depth: width - 2 * bevel, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 3, curveSegments: 9,
      }).translate(0, 0, bevel - width / 2), 0.75));
    },
    wheel(x: number, z: number, radius: number, width: number) {
      add(rubber, new T.CylinderGeometry(radius, radius, width, 18).rotateX(Math.PI / 2).translate(x, radius, z));
      add(chrome, new T.CylinderGeometry(radius * 0.6, radius * 0.66, width + 0.02, 14).rotateX(Math.PI / 2).translate(x, radius, z));
      add(trim, new T.CylinderGeometry(radius * 0.22, radius * 0.22, width + 0.05, 8).rotateX(Math.PI / 2).translate(x, radius, z));
    },
  };
}

// Tapered cabin over a rectangle: [rear, front, half width] at two heights.
function cabin(low: number[], y0: number, high: number[], y1: number) {
  const corner = ([rear, front, half]: number[], y: number) =>
    [[rear, y, -half], [front, y, -half], [front, y, half], [rear, y, half]];
  const a = corner(low, y0), b = corner(high, y1), faces: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    faces.push(a[i], b[i], a[j], a[j], b[i], b[j]);
  }
  faces.push(b[0], b[3], b[1], b[1], b[3], b[2]);
  const g = new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(faces.flat(), 3));
  g.computeVertexNormals();
  return g;
}

// Round the ends in plan by drawing them in towards the centreline.
function tapered(geometry: T.BufferGeometry, from: number, to: number, amount: number) {
  const p = geometry.attributes.position;
  for (let i = 0; i < p.count; i++) {
    p.setZ(i, p.getZ(i) * (1 - amount * T.MathUtils.clamp((Math.abs(p.getX(i)) - from) / (to - from), 0, 1) ** 2));
  }
  return geometry;
}

export function parkedCar() {
  const { add, box, profile, wheel, finish } = model();
  const side = new T.Shape();
  side.moveTo(-2.06, 0.3);
  side.lineTo(-1.72, 0.24);
  side.absarc(-1.33, 0.32, 0.38, Math.PI, 0, true);
  side.lineTo(0.95, 0.22);
  side.absarc(1.35, 0.32, 0.38, Math.PI, 0, true);
  side.lineTo(2.08, 0.27);
  side.quadraticCurveTo(2.17, 0.5, 2.05, 0.66);
  side.quadraticCurveTo(1.6, 0.83, 0.92, 0.9);
  side.lineTo(-1.85, 0.94);
  side.quadraticCurveTo(-2.14, 0.9, -2.1, 0.6);
  profile(coat, side, 1.78, 0.07);
  box(rubber, 0, 0.4, 0, 3.6, 0.3, 1.5);
  add(glass, cabin([-1.98, 1.02, 0.8], 0.88, [-1.42, 0.2, 0.6], 1.41));
  add(coat, cabin([-1.48, 0.26, 0.63], 1.395, [-1.3, 0.06, 0.55], 1.455));
  for (const s of [-1, 1]) {
    for (const [x0, x1] of [[1.0, 0.2], [-0.42, -0.44], [-1.95, -1.42]]) {
      const from = new T.Vector3(x0, 0.89, s * 0.795), to = new T.Vector3(x1, 1.41, s * 0.605), d = to.clone().sub(from);
      add(coat, new T.BoxGeometry(0.075, d.length(), 0.03)
        .applyQuaternion(new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), d.clone().normalize()))
        .translate(...from.add(to).multiplyScalar(0.5).toArray()));
    }
    for (const x of [-1.33, 1.35]) wheel(x, s * 0.78, 0.32, 0.2);
    box('#e8ebe9', 2.045, 0.64, s * 0.66, 0.2, 0.11, 0.38);
    box('#7e1411', -2.09, 0.76, s * 0.7, 0.16, 0.15, 0.36);
    box(coat, 0.72, 0.98, s * 0.93, 0.12, 0.13, 0.2);
    box(trim, -0.45, 0.62, s * 0.893, 0.012, 0.5, 0.004);
    box(trim, 0.7, 0.62, s * 0.893, 0.012, 0.5, 0.004);
  }
  box(trim, 2.17, 0.42, 0, 0.08, 0.17, 1.2);
  box(trim, 2.12, 0.62, 0, 0.1, 0.07, 0.8);
  box(trim, -2.13, 0.33, 0, 0.12, 0.14, 1.5);
  box('#d8d9d2', -2.17, 0.56, 0, 0.04, 0.11, 0.5);
  return tapered(finish(), 1.1, 2.2, 0.17);
}

// Articulated lorry with its cab towards +x.
export function transporter() {
  const { add, box, profile, wheel, finish } = model();
  add(coat, new RoundedBoxGeometry(10.6, 2.95, 2.56, 2, 0.07).translate(-1.3, 2.42, 0));
  box(trim, -1.3, 0.92, 0, 10.4, 0.12, 2.5);
  box(rubber, 0, 0.72, 0, 11.4, 0.3, 1.1);
  const cab = new T.Shape();
  cab.moveTo(4.35, 0.62);
  cab.absarc(5.75, 0.5, 0.66, Math.PI, 0, true);
  for (const [x, y] of [[6.46, 0.5], [6.56, 0.9], [6.54, 1.75], [6.32, 2.92], [6.05, 3.2], [4.7, 3.78], [4.35, 3.8]]) cab.lineTo(x, y);
  profile(coat, cab, 2.46, 0.09);
  // Raked windscreen, side glass, grille, bumper and lights.
  add(glass, new T.BoxGeometry(0.03, 1.06, 2.18).rotateZ(0.186).translate(6.52, 2.33, 0));
  add(trim, new T.BoxGeometry(0.34, 0.05, 2.3).rotateZ(-0.35).translate(6.58, 3.0, 0));
  for (let i = 0; i < 6; i++) box(trim, 6.65, 0.98 + i * 0.13, 0, 0.04, 0.085, 1.5);
  box(trim, 6.62, 0.6, 0, 0.12, 0.3, 2.34);
  for (const s of [-1, 1]) {
    box(glass, 5.86, 2.32, s * 1.235, 0.86, 0.76, 0.02);
    box(trim, 5.37, 1.75, s * 1.232, 0.014, 1.9, 0.01);
    box('#eef1ee', 6.65, 0.9, s * 0.98, 0.06, 0.2, 0.36);
    box(trim, 6.5, 2.35, s * 1.42, 0.16, 0.72, 0.24);
    box(coat, 4.9, 0.98, s * 1.16, 1.1, 0.5, 0.16);
    box(trim, 1.2, 0.75, s * 1.2, 3.1, 0.62, 0.05);
    box(chrome, 3.05, 0.88, s * 0.9, 0.13, 0.8, 0.13);
    box('#8c1612', -6.62, 1.02, s * 1.0, 0.04, 0.14, 0.4);
    for (const x of [-4.9, -3.65, -2.4, 4.0, 5.75]) wheel(x, s * 1.08, 0.5, 0.36);
    box(trim, -3.65, 1.08, s * 1.04, 3.8, 0.05, 0.42);
    box(chrome, -6.62, 2.4, s * 0.32, 0.04, 2.6, 0.035);
  }
  box(trim, -6.61, 2.42, 0, 0.02, 2.8, 0.03);
  return tapered(finish(), 5.9, 6.7, 0.06);
}

// Seated spectator facing +x with the seat at the origin. The green channel
// numbers the part, so that each person's skin, hair and trousers can vary.
export function spectator() {
  const { add, finish } = model();
  const skin = '#00ff00', hair = '#000000', trousers = '#0000ff';
  const limb = (color: string, a: number[], b: number[], r: number) => {
    const from = new T.Vector3(...a), d = new T.Vector3(...b).sub(from);
    add(color, new T.CylinderGeometry(r * 0.8, r, d.length(), 3, 1, true).applyQuaternion(
      new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), d.clone().normalize()))
      .translate(...from.addScaledVector(d, 0.5).toArray()));
  };
  add(coat, new T.CylinderGeometry(0.16, 0.14, 0.44, 6, 1, true).scale(0.72, 1, 1.25).translate(0, 0.24, 0));
  add(coat, new T.CylinderGeometry(0.05, 0.16, 0.09, 6, 1, true).scale(0.72, 1, 1.25).translate(0, 0.505, 0));
  const head = new T.SphereGeometry(1, 6, 4);
  add(skin, head.scale(0.088, 0.115, 0.08).translate(0.02, 0.655, 0));
  const crown = new T.SphereGeometry(1, 6, 2, 0, Math.PI * 2, 0, 1.75);
  add(hair, crown.scale(0.116, 0.132, 0.11).rotateZ(0.5).translate(0, 0.67, 0));
  for (const s of [-1, 1]) {
    limb(coat, [0, 0.45, s * 0.2], [0.09, 0.2, s * 0.235], 0.05);
    limb(skin, [0.09, 0.2, s * 0.235], [0.3, 0.13, s * 0.1], 0.036);
    limb(trousers, [0, 0.06, s * 0.09], [0.4, 0.08, s * 0.1], 0.075);
    limb(trousers, [0.38, 0.09, s * 0.1], [0.36, -0.38, s * 0.1], 0.055);
  }
  return finish();
}

export function ownColours(mesh: T.InstancedMesh<T.BufferGeometry, T.MeshStandardMaterial> | undefined) {
  if (!mesh) return;
  mesh.material.vertexColors = true;
  mesh.material.roughness = 0.32;
  mesh.material.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader.replace('#include <color_vertex>',
      '#include <color_vertex>\nif (min(color.r, min(color.g, color.b)) < 0.999) vColor.rgb = color;');
  };
}

export function dressCrowd(mesh: T.InstancedMesh<T.BufferGeometry, T.MeshStandardMaterial>, time: { value: number }) {
  mesh.material.vertexColors = true;
  mesh.material.roughness = 0.9;
  mesh.material.onBeforeCompile = shader => {
    shader.uniforms.activityTime = time;
    shader.vertexShader = 'uniform float activityTime;\n' + shader.vertexShader
      .replace('#include <color_vertex>', `#include <color_vertex>
        vec3 lot = fract(sin(float(gl_InstanceID) * vec3(12.9898, 78.233, 39.425)) * 43758.5453);
        if (color.b < 0.5 && color.g > 0.5) vColor.rgb = mix(vec3(0.55, 0.30, 0.19), vec3(0.17, 0.08, 0.045), lot.x * lot.x);
        else if (color.b > 0.5 && color.g < 0.5) vColor.rgb = mix(vec3(0.02, 0.028, 0.05), vec3(0.17, 0.15, 0.12), lot.y * lot.y);
        else if (color.g < 0.5) vColor.rgb = lot.z > 0.62 ? instanceColor.rgb * 0.8 : mix(vec3(0.012, 0.008, 0.006), vec3(0.18, 0.11, 0.05), lot.z * lot.z);`)
      .replace('#include <project_vertex>', `
        float phase = float(gl_InstanceID) * 37.41;
        transformed.y += (0.006 + 0.02 * max(0.0, sin(phase))) * sin(phase + activityTime * 2.7);
        #include <project_vertex>`);
  };
}
