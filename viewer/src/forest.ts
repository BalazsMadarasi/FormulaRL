import * as T from 'three';
import { matte, sunDirection, texture } from './materials';

// Real scanned trees, baked from eight sides and two elevations. Metres of the
// baked tree, then the width and height of its frame.
const species = [
  [8.91, 5.38, 10.76], [7.83, 4.35, 8.71], [19.2, 9.61, 19.2], [14.7, 7.36, 14.7],
  [5.11, 4.91, 9.83], [4.62, 4.38, 8.76], [19.71, 24.9, 49.8],
];
const conifers = [0, 1, 0, 1, 2, 0, 1, 3], broadleaf = [4, 5, 4, 6, 4, 5, 4];

const vertex = `
  attribute vec4 tree;
  uniform vec3 sunRay;
  uniform float windTime;
  varying vec2 frameA, frameB;
  varying vec2 crown;
  varying float turnBlend;
  varying vec3 axisX, axisY, axisZ;
`;
const place = (eye: string) => `
  vec3 root = instanceMatrix[3].xyz;
  vec3 scale = instanceMatrix[0].xyz;
  vec3 toEye = ${eye};
  float flatDistance = length(toEye.xz);
  float raised = step(.38, (toEye.y - scale.x*.5) / max(flatDistance, .01));
  axisZ = normalize(raised > .5 ? toEye : vec3(toEye.x, 0., toEye.z));
  axisX = normalize(vec3(axisZ.z, 0., -axisZ.x));
  axisY = cross(axisZ, axisX);
  // A raised frame is centred on the tree. A level one stands on its foot.
  vec3 placed = root + axisX * position.x * scale.y + (raised > .5
    ? vec3(0., scale.x*.5, 0.) + axisY * (position.y - .5) * scale.z : axisY * position.y * scale.z);
  float sway = position.y * position.y * scale.x * .006;
  placed.xz += sway * vec2(sin(windTime*1.3 + root.x*.11 + root.z*.07), cos(windTime*1.1 + root.z*.13));
  float turn = fract((atan(toEye.x, toEye.z) - tree.y) / 6.2831853) * 8.;
  turnBlend = smoothstep(.25, .75, fract(turn));
  vec2 local = vec2(position.x + .5, 1. - position.y);
  vec2 slot = vec2(mod(tree.x, 2.) * .5, floor(tree.x * .5) * .25 + raised * .125);
  vec2 inset = mix(vec2(.006), vec2(.994), local);
  frameA = slot + vec2((floor(turn) + inset.x) * .0625, inset.y * .125);
  frameB = slot + vec2((mod(floor(turn) + 1., 8.) + inset.x) * .0625, inset.y * .125);
  crown = vec2(position.x * scale.y, position.y * scale.z) / scale.x;
`;
const fragment = `
  uniform sampler2D leaves;
  varying vec2 frameA, frameB;
  varying vec2 crown;
  varying float turnBlend;
  varying vec3 axisX, axisY, axisZ;
  vec4 foliage() {
    vec4 a = texture2D(leaves, frameA), b = texture2D(leaves, frameB);
    vec4 c = vec4(mix(a.rgb*a.a, b.rgb*b.a, turnBlend), mix(a.a, b.a, turnBlend));
    c.rgb /= max(c.a, .001);
    // Mipmaps thin out fine twigs. Restore their coverage with distance.
    vec2 rate = fwidth(frameA) * 4096.;
    c.a *= 1. + .28 * clamp(log2(max(rate.x, rate.y)), 0., 5.);
    return c;
  }
`;

export function forest(data: Float32Array, cell: number, clock: { value: number }) {
  const group = new T.Group();
  const shape = new T.PlaneGeometry(1, 1).translate(0, 0.5, 0);
  const leaves = texture('trees', { srgb: true, repeat: false, flipY: false });
  const bumps = texture('trees-normal', { repeat: false, flipY: false });
  leaves.anisotropy = 2;
  const uniforms = { leaves: { value: leaves }, bumps: { value: bumps }, sunRay: { value: sunDirection }, windTime: clock };
  const material = new T.MeshStandardMaterial({ roughness: 1, alphaTest: 0.42, alphaToCoverage: true, shadowSide: T.DoubleSide });
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = vertex + shader.vertexShader
      .replace('#include <project_vertex>', `
        ${place('cameraPosition - root')}
        vec4 mvPosition = viewMatrix * vec4(placed, 1.);
        gl_Position = projectionMatrix * mvPosition;`)
      // A flat card would shadow half of itself. Look up its shadow from the
      // sunny side of the crown so that only its neighbours darken it.
      .replace('#include <worldpos_vertex>',
        'vec4 worldPosition = vec4(placed + sunRay * scale.x * .34, 1.);');
    shader.fragmentShader = 'uniform sampler2D bumps; uniform vec3 sunRay;\n' + fragment + shader.fragmentShader
      .replace('#include <map_fragment>', `
        vec4 leaf = foliage();
        diffuseColor = vec4(diffuseColor.rgb * leaf.rgb, leaf.a);`)
      .replace('#include <normal_fragment_begin>', `
        vec3 twig = mix(texture2D(bumps, frameA).xyz, texture2D(bumps, frameB).xyz, turnBlend) * 2. - 1.;
        vec2 bulge = vec2(crown.x * 2.6, (crown.y - .45) * 1.5);
        vec3 dome = vec3(bulge, sqrt(max(.08, 1. - dot(bulge, bulge))));
        vec3 shape = normalize(mix(twig, normalize(dome), .62));
        vec3 worldNormal = normalize(axisX*shape.x + axisY*shape.y + axisZ*shape.z);
        vec3 normal = normalize((viewMatrix * vec4(worldNormal, 0.)).xyz);
        vec3 nonPerturbedNormal = normal;
        // Light is lost towards the trunk and the forest floor.
        float depth = mix(.45, 1., smoothstep(-.05, .7, crown.y)) * mix(.72, 1., smoothstep(.0, .22, abs(crown.x)));`)
      .replace('#include <aomap_fragment>', `
        reflectedLight.indirectDiffuse *= depth;
        reflectedLight.directDiffuse *= mix(.55, 1., depth);
        // Thin leaves pass warm light when the sun is behind them.
        float through = pow(max(dot(-axisZ, sunRay) * .5 + .5, 0.), 3.);
        reflectedLight.directDiffuse += diffuseColor.rgb * vec3(1.05, 1.2, .4) * through * depth * .5;`);
    matte(shader, 0.25);
  };
  const depth = new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking, alphaTest: 0.4, side: T.DoubleSide });
  depth.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = vertex + shader.vertexShader.replace('#include <project_vertex>', `
      ${place('sunRay * 4000.')}
      vec4 mvPosition = viewMatrix * vec4(placed, 1.);
      gl_Position = projectionMatrix * mvPosition;`);
    shader.fragmentShader = fragment + shader.fragmentShader
      .replace('#include <map_fragment>', 'diffuseColor.a = foliage().a;');
  };

  const cells = new Map<string, number[]>();
  for (let i = 0; i < data.length; i += 6) {
    const key = `${Math.floor(data[i] / cell)},${Math.floor(data[i + 2] / cell)}`;
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key)!.push(i);
  }
  const matrix = new T.Matrix4(), color = new T.Color();
  for (const items of cells.values()) {
    const geometry = shape.clone();
    const trees = new Float32Array(items.length * 4);
    const mesh = new T.InstancedMesh(geometry, material, items.length);
    const box = new T.Box3();
    for (const [i, index] of items.entries()) {
      const [x, y, z, height, seed, shade] = data.subarray(index, index + 6);
      const mix = Math.floor(seed * 997 + shade * 613);
      const type = height < 3.5 ? 4 + mix % 3 : seed < 0.46 ? conifers[mix % conifers.length] : broadleaf[mix % broadleaf.length];
      const [tall, wide, frame] = species[type];
      const s = height / tall, broad = 0.92 + 0.3 * shade;
      matrix.identity().setPosition(x, y - 0.12, z);
      matrix.elements[0] = height;
      matrix.elements[1] = wide * s * broad;
      matrix.elements[2] = frame * s;
      mesh.setMatrixAt(i, matrix);
      trees.set([type, (seed * 125.7 + shade * 101.3) % (2 * Math.PI), 0, 0], i * 4);
      const light = 0.78 + shade * 0.44;
      if (type < 4) color.setRGB(light * 0.6, light * 0.72, light * 0.66);
      else color.setRGB(light * (0.42 + 0.22 * seed * shade), light * 0.55, light * 0.42);
      mesh.setColorAt(i, color);
      box.expandByPoint(new T.Vector3(x, y - 1, z)).expandByPoint(new T.Vector3(x, y + height, z));
    }
    geometry.setAttribute('tree', new T.InstancedBufferAttribute(trees, 4));
    mesh.boundingSphere = box.expandByScalar(9).getBoundingSphere(new T.Sphere());
    mesh.customDepthMaterial = depth;
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  }
  return group;
}
