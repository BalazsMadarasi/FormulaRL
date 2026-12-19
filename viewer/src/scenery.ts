import { countryside } from './landscape';
import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { instanceBatch } from './fixtures';
import { pitCoordinates } from './pit';

export interface Imagery {
  file: string;
  bounds?: [number, number, number, number];
  viewToUv: [number[], number[]];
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

export const graphicsPresets = {
  low: { pixelRatio: 0.8, anisotropy: 2, nearTrees: 0, farTrees: 480, shadows: false },
  medium: { pixelRatio: 1, anisotropy: 4, nearTrees: 150, farTrees: 950, shadows: true },
  high: { pixelRatio: 1, anisotropy: 8, nearTrees: 210, farTrees: 1500, shadows: true },
  ultra: { pixelRatio: 1.5, anisotropy: 16, nearTrees: 265, farTrees: 2100, shadows: true },
};
export type GraphicsPreset = keyof typeof graphicsPresets;

// Pack blade strokes, stone relief and soil grain into a single linear tile.
// Wrapped strokes and mipmaps keep the detail stable in shallow camera views.
function groundDetail() {
  const size = 512;
  const pixels = new Uint8Array(size * size * 4);
  let seed = 1349;
  const random = () => (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296;
  for (let i = 0; i < pixels.length; i += 4) {
    pixels[i] = 45 + random() * 110;
    pixels[i + 1] = 48 + random() * 84;
    pixels[i + 2] = random() * 255;
    pixels[i + 3] = 255;
  }
  const offset = (x: number, y: number) => (((y & 511) * size) + (x & 511)) * 4;
  for (let i = 0; i < 42000; i++) {
    const x = Math.floor(random() * size), y = Math.floor(random() * size);
    const angle = random() * Math.PI * 2;
    const dx = Math.cos(angle), dy = Math.sin(angle);
    const length = 3 + random() * 9;
    const light = 32 + random() * 170;
    for (let j = 0; j < length; j++) {
      pixels[offset(Math.round(x + j * dx), Math.round(y + j * dy))] = light + j * 4;
    }
    const radius = 0.7 + random() * 1.65;
    for (let a = -2; a <= 2; a++) {
      for (let b = -2; b <= 2; b++) {
        if (a * a + b * b < radius * radius) {
          pixels[offset(x + a, y + b) + 1] = 85 + light * 0.4 + (a - b) * 21;
        }
      }
    }
  }
  const tile = new T.DataTexture(pixels, size, size);
  tile.wrapS = tile.wrapT = T.RepeatWrapping;
  tile.generateMipmaps = true;
  tile.minFilter = T.LinearMipmapLinearFilter;
  tile.magFilter = T.LinearFilter;
  // The atlas already uses preset anisotropy. Keep both detail reads trilinear.
  tile.needsUpdate = true;
  return tile;
}

export function terrainMaterials(photo: T.Texture | null, pavement?: T.Texture) {
  const detail = groundDetail();
  const scenery = { value: true };
  const shade: { value: T.Texture | null } = { value: null };
  const ground = new T.MeshLambertMaterial({ vertexColors: true });
  const photographic = photo ? new T.MeshLambertMaterial({ vertexColors: true, map: photo }) : null;
  for (const material of photographic ? [ground, photographic] : [ground]) {
    material.onBeforeCompile = (shader) => {
      const varyings = 'varying vec2 terrainPosition; varying float vergeWidth; varying vec4 zone;\n';
      shader.vertexShader = 'attribute float edgeDistance; attribute vec4 runoff;\n' + varyings + shader.vertexShader
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nterrainPosition = position.xz; vergeWidth = edgeDistance; zone = runoff;');
      shader.uniforms.scenery = scenery;
      shader.uniforms.canopyShade = shade;
      if (pavement) shader.uniforms.pitMap = { value: pavement };
      shader.uniforms.detailMap = { value: detail };
      shader.fragmentShader = 'uniform sampler2D pitMap, canopyShade; uniform bool scenery; uniform sampler2D detailMap;\n'
        + varyings + countryside + shader.fragmentShader
        .replace('#include <map_fragment>', '')
        .replace('#include <color_fragment>', `
          #include <color_fragment>
          #ifdef USE_MAP
            vec4 aerial = texture2D(map, vMapUv);
            float shadowTone = 1.0 - smoothstep(0.0, 0.14, max(aerial.r, aerial.g));
            if (scenery) aerial.rgb *= mix(vec3(1.0), vec3(1.20, 1.12, 0.93), shadowTone);
            diffuseColor.rgb = mix(diffuseColor.rgb, aerial.rgb, aerial.a);
          #endif
          if (scenery) {
          // Infer material blends from colour only. Keep the unmodified
          // orthophoto dominant beyond the close-up detail range.
          vec3 base = diffuseColor.rgb;
          float nearGround = 1.0 - smoothstep(90.0, 350.0, length(vViewPosition));
          vec3 fine = texture2D(detailMap, terrainPosition * 0.20).rgb - 0.5;
          vec3 coarse = texture2D(detailMap, mat2(0.046, -0.035, 0.035, 0.046) * terrainPosition).rgb - 0.5;
          float width = vergeWidth + 0.17 * fine.b + 0.32 * coarse.r;
          float green = smoothstep(0.0, 0.055, base.g - max(base.r, base.b * 1.16));
          float earth = smoothstep(0.005, 0.085, base.r - base.b);
          float gravel = earth * smoothstep(0.11, 0.36, base.g);
          float shadow = 1.0 - smoothstep(0.015, 0.085, max(base.r, base.g));
          vec3 turf = vec3(0.091, 0.141, 0.048);
          base = mix(base, turf, shadow * 0.44);
          green = max(green, shadow * 0.65);
          base = mix(base, turf * (0.65 + 2.4 * base.g), green * 0.38);
          vec3 aggregate = mix(vec3(0.065, 0.063, 0.058), vec3(0.15, 0.14, 0.12),
                               smoothstep(0.0, 0.85, width));
          float apron = 1.0 - smoothstep(0.55, 3.35, width);
          // Suppress colour bleed from photographed stripes next to the mesh.
          float paint = smoothstep(0.075, 0.22, base.r - base.b) *
                        (1.0 - smoothstep(2.5, 5.0, width));
          base = mix(base, aggregate, 0.80 * paint);
          base = mix(base, aggregate, apron * (1.0 - 0.6 * green));
          float grit = mix(0.36 * fine.b, 0.65 * fine.b + 0.33 * coarse.g, earth);
          grit = mix(grit, 1.12 * fine.g + 0.52 * coarse.g, max(gravel, apron * 0.72));
          float blades = 1.04 * fine.r + 0.84 * coarse.r + 0.35 * fine.b;
          float slope = 1.0 - abs((vec4(normalize(vNormal), 0.0) * viewMatrix).y);
          float rock = smoothstep(0.12, 0.39, slope + 0.12 * coarse.g);
          float meadow = smoothstep(0.0, 0.045, base.g - base.r) * (1.0 - gravel);
          vec3 bed = mix(vec3(0.11,0.085,0.053), turf, max(meadow, green));
          bed = mix(bed, vec3(0.16,0.138,0.115) * (1.0 + grit), rock);
          float groundCover = max(max(green, meadow), max(shadow, rock));
          base = mix(base, bed, 0.83 * groundCover * smoothstep(1.0, 3.5, width));
          base *= 1.0 + mix(grit, blades, green);
          base += green * coarse.b * vec3(0.032, 0.025, 0.008);
          diffuseColor.rgb = mix(diffuseColor.rgb, max(base, vec3(0.004)), nearGround);
          diffuseColor.rgb = mix(aggregate, diffuseColor.rgb, smoothstep(0.25, 1.45, width));
          float total = dot(zone, vec4(1.0));
          float edgeGrass = (1.0 - total) * smoothstep(1.35, 2.1, width) *
            (1.0 - smoothstep(6.6, 9.0, width));
          diffuseColor.rgb = mix(diffuseColor.rgb, turf * (1.0 + blades + coarse.g * 0.38),
            edgeGrass * (0.73 + 0.27 * green));
          if (total > 0.0) {
            // The first metre is shared with the raised kerbs. Keep the
            // painted apron crisp, feather loose material into the atlas.
            float w = vergeWidth;
            vec3 paved = vec3(0.115, 0.118, 0.12) * (1.0 + 0.42 * fine.b + 0.13 * coarse.g);
            vec3 stones = vec3(0.49, 0.39, 0.275) * (1.0 + fine.g + 0.54 * coarse.g + 0.22 * fine.b);
            vec3 grass = turf * (1.0 + blades + coarse.g * 0.38);
            vec3 enamel = vec3(0.023, 0.205, 0.124) * (1.0 + 0.36 * fine.b + 0.18 * coarse.r);
            float stripe = smoothstep(2.42, 2.48, w) * (1.0 - smoothstep(2.56, 2.62, w));
            vec3 painted = mix(enamel, paved, smoothstep(2.47, 2.58, w));
            painted = mix(painted, vec3(0.55), stripe * nearGround);
            vec3 loose = mix(paved, stones, smoothstep(1.1, 1.45, width));
            vec3 lawn = mix(paved, grass, smoothstep(0.86, 1.16, width));
            vec3 surface = (zone.x * paved + zone.y * loose + zone.z * lawn + zone.w * painted) / total;
            float coverage = min(total, 1.0) * (1.0 - smoothstep(5.3, 8.15, width));
            diffuseColor.rgb = mix(diffuseColor.rgb, surface, coverage);
          }
          ${pavement ? `
          vec2 local = ${pitCoordinates} * terrainPosition;
          vec2 st = (local + vec2(112.0,480.0)) * vec2(6.0/1536.0,6.0/4096.0);
          st.y = 1.0 - st.y;
          if (all(greaterThan(st, vec2(0.0))) && all(lessThan(st, vec2(1.0)))) {
            vec4 surfTex = texture2D(pitMap, st);
            float stone = smoothstep(0.06, 0.19, surfTex.r - surfTex.b) * smoothstep(0.20, 0.37, surfTex.g);
            float grain = mix(0.45 * fine.b + 0.11 * coarse.r, fine.g + 0.54 * coarse.g, stone);
            float border = smoothstep(0.0, 0.013, min(st.x, min(st.y, 1.0 - st.y)));
            float retainKerb = total > 0.0 ? smoothstep(0.9, 1.4, vergeWidth) : 1.0;
            diffuseColor.rgb = mix(diffuseColor.rgb, surfTex.rgb * (1.0 + grain), surfTex.a * border * retainKerb);
          }` : ''}
          #ifdef USE_MAP
            float cover = texture2D(canopyShade, vMapUv).a;
            vec3 duff = mix(vec3(.078,.047,.021), vec3(.058,.096,.025), smoothstep(-.2,.2,coarse.r));
            diffuseColor.rgb = mix(diffuseColor.rgb, duff*(1.0+grit+blades*.44), nearGround*cover*.76);
            diffuseColor.rgb *= 1.0 - 0.62 * cover;
            vec2 grid = vMapUv * vec2(1830.,2610.) - vec2(125.,70.);
            vec2 inset = min(grid,vec2(1545.,2480.)-grid);
            float blend = smoothstep(0.,190.,min(inset.x,inset.y)+coarse.g*14.) * aerial.a;
            diffuseColor.rgb = mix(countryside(terrainPosition),diffuseColor.rgb,max(blend,nearGround*smoothstep(0.,22.,min(inset.x,inset.y))));
          #endif
          }
        `);
    };
  }
  return { ground, photographic, scenery, shade };
}

export function asphaltTexture() {
  const size = 256;
  const pixels = new Uint8Array(size * size * 4);
  let state = 0x7d8acb41;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      const grain = (state >>> 24) / 255;
      const value = 96 + 40 * grain;
      const offset = (y * size + x) * 4;
      // Pack aggregate roughness in alpha to reuse the albedo mip chain.
      pixels.set([value, value + 1, value + 2, grain * 255], offset);
    }
  }
  const texture = new T.DataTexture(pixels, size, size);
  texture.colorSpace = T.SRGBColorSpace;
  texture.wrapS = texture.wrapT = T.RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = T.LinearMipmapLinearFilter;
  texture.magFilter = T.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

// Bake two silhouettes from seeded twigs and leaf clusters. The same
// silhouettes survive the near/far transition, including the crown outline.
function foliageMap() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 1024;
  const ctx = canvas.getContext('2d')!;
  let seed = 937;
  const random = () => (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296;
  function twig(x: number, y: number, u: number, v: number, width: number) {
    ctx.strokeStyle = '#584330';
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.stroke();
  }
  ctx.lineCap = 'round';
  for (const conifer of [false, true]) {
    const center = conifer ? 768 : 256;
    ctx.save();
    ctx.beginPath();
    ctx.rect(center - 254, 3, 508, 1020);
    ctx.clip();
    // Dormant bark at the base, thinner branches beneath each canopy.
    for (let i = 0; i < 10; i++) twig(center, 1019 - i * 87, center, 931 - i * 87, 18 - 1.65 * i);
    const count = conifer ? 265 : 170;
    for (let i = 0; i < count; i++) {
      const t = i / count, angle = i * 2.4;
      const radius = conifer ? 224 * (1 - 0.94 * t) : 184 * Math.sqrt(1 - (2 * t - 1) ** 2);
      const dx = radius * Math.cos(angle) * (0.53 + 0.51 * random());
      const y = conifer ? 785 - t * 756 : 654 - t * 558;
      const lift = conifer ? -22 - 0.14 * Math.abs(dx) : 34 + random() * 78;
      const x = center + dx;
      twig(center, y + lift, x, y, 3 + random() * 4);
      const light = 0.55 + 0.37 * t + 0.12 * Math.sin(angle) + 0.16 * random();
      for (let k = 0; k < (conifer ? 32 : 46); k++) {
        const a = random() * 6.283, r = Math.sqrt(random());
        const f = conifer ? random() : 1;
        const u = center + dx * f + r * Math.cos(a) * (conifer ? 13 : 46);
        const v = y + (1 - f) * lift + r * Math.sin(a) * (conifer ? 16 : 54);
        const l = light * (0.65 + random() * 0.53);
        ctx.fillStyle = conifer ? `rgb(${69*l},${98*l},${70*l})` : `rgb(${93*l},${121*l},${67*l})`;
        for (let j = 0; j < 5; j++) {
          ctx.beginPath();
          ctx.ellipse(u + random() * 21 - 10, v + random() * 26 - 12, 3 + 4 * random(),
            6 + random() * 10, conifer ? -0.5 * Math.sign(dx) : a, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.restore();
  }
  // Reserve the transparent gutter for solid bark, cut wood and ground flora.
  for (const [i, tone] of ['#687d37','#d5ba68','#62503b','#aaa699'].entries()) {
    ctx.fillStyle = tone;
    ctx.fillRect(500, 930+i*18, 24, 16);
  }
  ctx.fillStyle = '#49382b';
  ctx.fillRect(0, 0, 8, 8);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  return texture;
}

function treeModel(conifer: boolean, detailed: boolean) {
  const parts: T.BufferGeometry[] = [];
  if (detailed) {
    const bark = new T.CylinderGeometry(0.008, 0.018, 0.69, 7).translate(0, 0.327, 0);
    const uv = bark.getAttribute('uv');
    for (let i = 0; i < uv.count; i++) uv.setXY(i, 0.004, 0.996);
    parts.push(bark.toNonIndexed());
  }
  if (detailed) {
    // At sapling scale these fronds sit close to the forest floor.
    const positions: number[] = [], coords: number[] = [];
    function leaf(a: number, r: number, h: number, width: number, tone: number) {
      const x = Math.cos(a), z = Math.sin(a);
      positions.push(x*.019,0,z*.019, x*r*.63-z*width,h,z*r*.63+x*width,
        x*r,h*.71,z*r, x*.019,0,z*.019, x*r,h*.71,z*r, x*r*.63+z*width,h,z*r*.63-x*width);
      for (let i=0;i<6;i++) coords.push(.5,1-(938+tone*18)/1024);
    }
    for (let i=0;i<17;i++) leaf(i*2.4,.046+.012*(i%4),.021+.006*(i%5),.007,i===3 ? 1 : 0);
    leaf(1,.091,.012,.008,2);
    const fronds = new T.BufferGeometry();
    fronds.setAttribute('position',new T.Float32BufferAttribute(positions,3));
    fronds.setAttribute('uv',new T.Float32BufferAttribute(coords,2));
    fronds.computeVertexNormals();
    parts.push(fronds);
  }
  const span = conifer ? 0.46 : 0.59;
  for (let i = 0; i < (detailed ? 5 : 2); i++) {
    const plane = new T.PlaneGeometry(span, 1, detailed ? 3 : 1, detailed ? 5 : 1);
    const uv = plane.getAttribute('uv'), p = plane.getAttribute('position');
    for (let j = 0; j < uv.count; j++) {
      const u = uv.getX(j), v = uv.getY(j);
      uv.setXY(j, Number(conifer) * 0.5 + (i % 2 ? 1 - u : u) * 0.46 + 0.02, v * 0.99);
      if (detailed) p.setZ(j, v * Math.abs(u - 0.5) * 0.08 * Math.sin(17 * v + i));
    }
    plane.translate(0, 0.5, 0);
    plane.rotateY([0, Math.PI / 2, 0.76, 2.36, 1.95][i]);
    parts.push(plane.toNonIndexed());
  }
  return mergeGeometries(parts);
}

export function forest(data: Float32Array | null, clock: { value: number }) {
  const group = new T.Group();
  const range = { value: 1500 };
  const batches: { near: T.InstancedMesh; far: T.InstancedMesh; center: T.Vector3 }[] = [];
  if (data?.length) {
    const collections = new Map<string, number[]>();
    for (let index = 0; index < data.length; index += 6) {
      const key = `${Math.floor(data[index] / 156)},${Math.floor(data[index + 2] / 156)},${Number(data[index + 4] < 0.46)}`;
      const items = collections.get(key) ?? [];
      items.push(index);
      collections.set(key, items);
    }
    const foliage = new T.MeshBasicMaterial({
      side: T.DoubleSide, map: foliageMap(), alphaTest: 0.32, alphaToCoverage: true,
    });
    foliage.onBeforeCompile = shader => {
      shader.uniforms.windTime = clock;
      shader.uniforms.forestRange = range;
      shader.vertexShader = 'uniform float windTime, forestRange; varying float treeFade;\n' + shader.vertexShader
        .replace('#include <begin_vertex>', `
          #include <begin_vertex>
          vec3 root = instanceMatrix[3].xyz;
          float distanceToEye = length(root - cameraPosition);
          treeFade = 1.0 - smoothstep(forestRange * 0.79, forestRange, distanceToEye);
          float gust = sin(dot(root.xz, vec2(0.09,0.04)) - windTime * 1.53);
          float sunlight = dot(normalize(cameraPosition-root),normalize(vec3(-.6,.65,.25)));
          vColor *= 0.81 + .19*position.y + .26*max(0.,-sunlight)*position.y;
          if (uv.x < .007 && uv.y > .99 && fract(root.x*3.1) > .84) vColor *= vec3(3.2,4.4,5.1);
          transformed.x += 0.009 * transformed.y * transformed.y * gust;
        `);
      shader.fragmentShader = 'varying float treeFade;\n' + shader.fragmentShader
        .replace('#include <alphatest_fragment>', `
          diffuseColor.a *= treeFade;
          #include <alphatest_fragment>
        `);
    };
    const nearModels = [treeModel(false, true), treeModel(true, true)];
    const farModels = [treeModel(false, false), treeModel(true, false)];
    const transform = new T.Object3D();
    const color = new T.Color();
    for (const [key, items] of collections) {
      const species = Number(key.endsWith(',1'));
      const near = new T.InstancedMesh(nearModels[species], foliage, items.length);
      const far = new T.InstancedMesh(farModels[species], foliage, items.length);
      for (const [i, index] of items.entries()) {
        const [x, y, z, height, seed, shade] = data.subarray(index, index + 6);
        // Spruce spires, broad oak crowns, upright beech and slender birch.
        const proportion = species ? .83 : seed > .89 ? .72 : seed > .67 ? 1.16 : .92;
        const width = height * (height < 3.5 ? 2.45 : proportion + shade * .32);
        transform.position.set(x, y - 0.16, z);
        transform.rotation.y = (seed * 125.7 + shade * 101.3) % (2 * Math.PI);
        transform.scale.set(width, height, width);
        transform.updateMatrix();
        const light = 0.56 + shade * 0.52;
        color.setRGB(light * (0.85 + 0.35 * shade), light * (0.95 + seed * 0.17), light * (1.4 - shade * 0.39));
        for (const mesh of [near, far]) {
          mesh.setMatrixAt(i, transform.matrix);
          mesh.setColorAt(i, color);
        }
      }
      near.computeBoundingSphere();
      far.computeBoundingSphere();
      batches.push({ near, far, center: near.boundingSphere!.center });
      group.add(near, far);
    }
  }
  return {
    group,
    count: (data?.length ?? 0) / 6,
    update(position: T.Vector3, quality: GraphicsPreset, distanceScale = 1) {
      if (!group.visible) return;
      const { nearTrees, farTrees } = graphicsPresets[quality];
      range.value = farTrees * distanceScale;
      for (const batch of batches) {
        const distance = position.distanceToSquared(batch.center);
        batch.near.visible = distance < nearTrees ** 2;
        batch.far.visible = !batch.near.visible && distance < (range.value + 126) ** 2;
      }
    },
  };
}

// All garage identifiers share a single texture and draw call. Numbering
// denotes the rendered bays and makes no claim about team assignments.
function garageSigns(group: T.Group, pits: Structure) {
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
  for (const [i, [x, y, z, angle, length]] of pits.sections.entries()) {
    const base = new T.Matrix4().makeRotationY(angle).setPosition(x, y, z);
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
      ctx.fillText('FormulaRL   /   SPA', 512, 411);
      const sign = new T.PlaneGeometry(9.6, 1.37);
      const uv = sign.attributes.uv;
      for (let j = 0; j < uv.count; j++) uv.setY(j, (uv.getY(j) * 144 + 29) / 512);
      signs.push(sign.translate(0, 4.23, length / 2 + 0.13).applyMatrix4(base));
    }
  }
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  const labels = new T.Mesh(mergeGeometries(signs), new T.MeshLambertMaterial({ map }));
  labels.name = 'Illustrative garage identifiers';
  group.add(labels);
}

export function buildings(definitions: Structure[], operations: T.Group, raceWeekend: T.Group,
                          activityTime: { value: number }) {
  const group = new T.Group();
  const glazing = new T.MeshStandardMaterial({ color: '#526e79', roughness: 0.32, metalness: 0.28 });
  // Two layers of mullions, recessed blinds and a sky band in the glazing.
  // The interior pattern moves relative to the glass as the camera passes.
  glazing.onBeforeCompile = shader => {
    shader.vertexShader = 'varying vec2 pane;\n' + shader.vertexShader
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        pane = vec2(dot(position.xz, vec2(length(instanceMatrix[0].xyz), length(instanceMatrix[2].xyz))),
                    position.y + 0.5);`);
    shader.fragmentShader = 'varying vec2 pane;\n' + shader.fragmentShader
      .replace('#include <opaque_fragment>', `
        float angle = dot(normalize(vViewPosition), normal);
        float u = pane.x - 0.52 * dot(normalize(vViewPosition), vec3(normal.z,0.0,-normal.x));
        float bay = floor(u / 1.91);
        float blind = fract(sin(bay * 21.3) * 652.2);
        float aa = max(fwidth(u), 0.009);
        float frame = smoothstep(0.025, 0.025 + aa, abs(fract(u / 1.91) - 0.5));
        float interior = smoothstep(blind * 0.66 + 0.28, blind * 0.66 + 0.31, pane.y);
        outgoingLight *= mix(0.52, 1.0, frame) * (0.56 + 0.58 * interior);
        outgoingLight += vec3(0.07,0.115,0.16) * smoothstep(0.18,0.8,pane.y)
                       * (1.0 - 0.55 * angle);
        outgoingLight += vec3(0.065,0.08,0.082) * pow(1.0 - clamp(angle,0.0,1.0), 3.0);
        #include <opaque_fragment>
      `);
  };
  const concrete = '#b7b7ae', steel = '#424d54', fascia = '#d6d7ce', shadow = '#242e36';
  const flags: T.Matrix4[] = [];
  type Batch = T.InstancedMesh<T.BufferGeometry, T.MeshLambertMaterial>;
  const stands: { center: T.Vector3; seats: Batch; rows: Batch; spectators: Batch }[] = [];
  for (const definition of definitions) {
    const { name, kind, width, height, roof, sections, trackSide: side } = definition;
    const batch = instanceBatch(group, name);
    const seats = instanceBatch(group, name + ' seats');
    const rows = instanceBatch(group, name + ' distant rows');
    const equipment = instanceBatch(operations, name + ' equipment');
    const tyres = instanceBatch(operations, name + ' tyre stacks', new T.CylinderGeometry(0.5, 0.5, 1, 16));
    const crowd = instanceBatch(raceWeekend, name + ' spectators', new T.IcosahedronGeometry(0.55));
    const shirts = ['#b32728', '#ccceba', '#e98c33', '#204a69', '#282934', '#44628c', '#9c3e36'];
    const windows: T.Matrix4[] = [];
    const face = side * width / 2;
    const stand = kind === 'grandstand';
    for (const [index, [x, y, z, heading, length]] of sections.entries()) {
      const base = new T.Matrix4().makeRotationY(heading).setPosition(x, y, z);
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
          part('#767e81', center, top / 2 - 1.75, 0, run + 0.006, top + 3.5, length);
          const seat = (index + Math.floor(row / 6)) % 3 === 0 ? '#3d738c' : '#275268';
          const aisle = access && row === 17 ? 1.56 : 0;
          const count = Math.floor((length - 1.54 - aisle) / 0.52);
          rows.add(base, seat, center, top + 0.26, aisle / 2, 0.5, 0.24, count * 0.52);
          for (let j = 0; j < count; j++) {
            const at = (j - (count - 1) / 2) * 0.52 + aisle / 2;
            seats.add(base, seat, center, top + 0.21, at, 0.49, 0.12, 0.48);
            seats.add(base, seat, center - side * 0.24, top + 0.38, at, 0.095, 0.44, 0.48);
            const seed = Math.abs(Math.sin(17 + index * 1000 + row * 32 + j) * 43758.5453) % 1;
            if (seed < 0.19) continue;
            const size = 0.49 + 0.16 * seed;
            const shirt = shirts[Math.floor(seed * 71) % shirts.length];
            crowd.add(base, shirt, center, top + 0.26 + size / 2, at, 0.38, size, 0.47);
            crowd.add(base, seed > 0.56 ? '#c28c65' : '#77513e', center + side * 0.04,
              top + 0.33 + size, at, 0.22, 0.27, 0.21);
            crowd.add(base, seed > 0.65 ? shirt : '#392d26', center + side * 0.04,
              top + 0.43 + size, at, 0.26, 0.13, 0.24);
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
    if (structure) structure.material.onBeforeCompile = shader => {
      shader.vertexShader = 'varying vec3 facade; varying float edge;\n' + shader.vertexShader
        .replace('#include <begin_vertex>', `#include <begin_vertex>
          facade = (instanceMatrix * vec4(position, 1.0)).xyz;
          edge = position.y + 0.5;`);
      shader.fragmentShader = 'varying vec3 facade; varying float edge;\n' + shader.fragmentShader
        .replace('#include <color_fragment>', `#include <color_fragment>
          float streak = sin(dot(facade.xz, vec2(5.1, 12.21))) * sin(dot(facade.xz, vec2(7.31, 3.4)));
          float grain = fract(52.982 * fract(dot(facade, vec3(0.93,0.65,0.41))));
          float detail = 1.0 - smoothstep(16.0, 85.0, length(vViewPosition));
          diffuseColor.rgb *= 1.0 + detail * (0.044 * streak + 0.052 * (grain - 0.5));
          diffuseColor.rgb *= 0.79 + 0.21 * smoothstep(0.0, 0.24, edge);
        `);
    };
    equipment.finish();
    tyres.finish();
    const spectators = crowd.finish();
    const individual = seats.finish(), distant = rows.finish();
    if (individual && distant && spectators) {
      stands.push({ center: individual.boundingSphere!.center, seats: individual, rows: distant, spectators });
    }
    if (spectators) spectators.material.onBeforeCompile = shader => {
      shader.uniforms.activityTime = activityTime;
      shader.vertexShader = 'uniform float activityTime;\n' + shader.vertexShader.replace('#include <project_vertex>', `
        // The three components of a spectator move together on the replay clock.
        float phase = floor(float(gl_InstanceID) / 3.0) * 37.41;
        transformed.y += (0.008 + 0.027 * max(0.0, sin(phase))) * sin(phase + activityTime * 2.7)
                          / length(instanceMatrix[1].xyz);
        #include <project_vertex>
      `);
    };
    if (windows.length) {
      const panes = new T.InstancedMesh(new T.BoxGeometry(), glazing, windows.length);
      panes.name = name + ' glazing';
      windows.forEach((transform, i) => panes.setMatrixAt(i, transform));
      group.add(panes);
      garageSigns(group, definition);
    }
  }
  if (flags.length) {
    const cloth = new T.MeshLambertMaterial({ side: T.DoubleSide });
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

export function horizon(haze: T.Color, sunDirection: T.Vector3) {
  const geometry = new T.SphereGeometry(8400, 32, 16);
  const sky = new T.Mesh(geometry, new T.ShaderMaterial({
    side: T.BackSide, depthWrite: false, fog: false, toneMapped: true,
    uniforms: { haze: { value: haze }, sun: { value: sunDirection }, clouds: { value: 0.43 }, warm: { value: 0 } },
    vertexShader: `
      varying vec3 skyDirection;
      void main() {
        skyDirection = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec3 skyDirection;
      uniform vec3 haze;
      uniform vec3 sun;
      uniform float clouds, warm;
      float hash(vec2 p) {
        vec3 n = fract(p.xyx * vec3(.1031,.1030,.0973));
        n += dot(n,n.yzx + 33.33);
        return fract((n.x+n.y)*n.z);
      }
      float noise(vec2 p) {
        vec2 i = floor(p), f = smoothstep(vec2(0.),vec2(1.),fract(p));
        return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
      }
      float vapour(vec2 p) {
        float v = 0., a = .51;
        for(int i=0;i<6;i++) {
          v += a*noise(p);
          p = mat2(1.63,-1.22,1.22,1.63)*p + 13.2;
          a *= .5;
        }
        return v;
      }
      void main() {
        vec3 ray = normalize(skyDirection);
        float h = max(ray.y,0.);
        float mu = max(0.,dot(ray,sun));
        vec3 light = mix(vec3(1.,.945,.84),vec3(1.,.49,.195),warm);
        vec3 zenith = mix(vec3(.085,.295,.64),vec3(.09,.137,.24),warm);
        vec3 air = mix(haze,zenith,smoothstep(.0,.88,sqrt(h)));
        air += light*(.33*pow(mu,7.)+1.6*pow(mu,330.)+12.*smoothstep(.99992,.99998,mu));
        vec2 p = ray.xz*2.35/(h+.085);
        float density = vapour(p) + clouds*.78 - .74;
        float cover = smoothstep(-.075,.095,density);
        float rim = max(.0, density - (vapour(p+sun.xz*.19) + clouds*.78 - .74));
        vec3 bank = mix(vec3(1.28,1.34,1.43),vec3(.27,.355,.45),smoothstep(.0,.42,density));
        bank *= mix(vec3(1.),light,.78*warm);
        bank += (rim*3.2 + pow(mu,32.)*.67) * light;
        gl_FragColor = vec4(mix(air,bank,cover*smoothstep(.0,.1,h)),1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }));
  sky.frustumCulled = false;
  sky.renderOrder = -10;
  return sky;
}
