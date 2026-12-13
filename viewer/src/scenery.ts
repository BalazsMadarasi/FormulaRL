import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

export interface Imagery {
  file: string;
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
  high: { pixelRatio: 1.5, anisotropy: 8, nearTrees: 210, farTrees: 1500, shadows: true },
};
export type GraphicsPreset = keyof typeof graphicsPresets;

export function terrainMaterials(photo: T.Texture | null) {
  const ground = new T.MeshLambertMaterial({ vertexColors: true });
  const photographic = photo ? new T.MeshLambertMaterial({ vertexColors: true, map: photo }) : null;
  for (const material of photographic ? [ground, photographic] : [ground]) {
    material.onBeforeCompile = (shader) => {
      shader.vertexShader = 'varying vec2 terrainPosition;\n' + shader.vertexShader
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nterrainPosition = position.xz;');
      shader.fragmentShader = 'varying vec2 terrainPosition;\n' + shader.fragmentShader
        .replace('#include <map_fragment>', '')
        .replace('#include <color_fragment>', `
          #include <color_fragment>
          #ifdef USE_MAP
            vec4 aerial = texture2D(map, vMapUv);
            float shadowTone = 1.0 - smoothstep(0.0, 0.14, max(aerial.r, aerial.g));
            aerial.rgb *= mix(vec3(1.0), vec3(1.20, 1.12, 0.93), shadowTone);
            diffuseColor.rgb = mix(diffuseColor.rgb, aerial.rgb, aerial.a);
          #endif
          vec2 grain = terrainPosition * 14.0;
          float detailMask = 1.0 - smoothstep(0.12, 0.65, length(fwidth(grain)));
          float noise = fract(sin(dot(floor(grain), vec2(127.1, 311.7))) * 43758.5453) - 0.5;
          diffuseColor.rgb *= 1.0 + detailMask * 0.19 * noise;
        `);
    };
  }
  return { ground, photographic };
}

export function asphaltTexture() {
  const size = 256;
  const pixels = new Uint8Array(size * size * 4);
  let state = 0x7d8acb41;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      const grain = (state >>> 24) / 255;
      const value = 100 + 35 * grain;
      const offset = (y * size + x) * 4;
      pixels.set([value, value + 1, value + 2, 255], offset);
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

function tint(geometry: T.BufferGeometry, color: string) {
  const tintColor = new T.Color(color);
  const positions = geometry.getAttribute('position');
  const colors = new Float32Array(positions.count * 3);
  for (let i = 0; i < positions.count; i++) {
    const light = 0.88 + 0.12 * Math.sin(positions.getY(i) * 8 + positions.getX(i) * 28);
    colors.set([tintColor.r * light, tintColor.g * light, tintColor.b * light], i * 3);
  }
  geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
  return geometry;
}

function treeModel(conifer: boolean, detailed: boolean) {
  const parts: T.BufferGeometry[] = [];
  parts.push(tint(new T.CylinderGeometry(0.014, 0.025, 0.64, detailed ? 6 : 3)
    .translate(0, 0.31, 0), '#5b4938'));
  if (conifer) {
    const tiers = detailed ? 5 : 3;
    for (let i = 0; i < tiers; i++) {
      const fraction = i / (tiers - 1);
      const radius = 0.17 - 0.075 * fraction;
      const tier = new T.CylinderGeometry(0.012, radius, 0.48 - 0.16 * fraction, detailed ? 12 : 6, 2);
      const vertices = tier.getAttribute('position');
      for (let v = 0; v < vertices.count; v++) {
        const x = vertices.getX(v), z = vertices.getZ(v);
        const angle = Math.atan2(z, x);
        const taper = 1 + 0.16 * Math.cos(angle * 5 + i) + 0.11 * Math.sin(angle * 3);
        vertices.setXYZ(v, x * taper, vertices.getY(v) + Math.hypot(x, z) * Math.cos(angle * 3 + i) * 0.25, z * taper);
      }
      tier.computeVertexNormals();
      parts.push(tint(tier.rotateY(i * 1.7).translate(0.018 * Math.sin(i), 0.44 + fraction * 0.40, 0),
        i % 2 ? '#3d5b3e' : '#385337'));
    }
  } else {
    const leaves = ['#546637', '#425f32', '#627642', '#485f36', '#566f3a'];
    const clusters = detailed ? [
      [0, 0.72, 0, 0.20, 0.28], [-0.12, 0.64, 0.02, 0.13, 0.19],
      [0.11, 0.66, 0.05, 0.13, 0.22], [-0.02, 0.58, -0.10, 0.13, 0.15],
      [0.05, 0.85, -0.06, 0.14, 0.15],
    ] : [[-0.045, 0.66, 0, 0.18, 0.23], [0.07, 0.78, 0.015, 0.17, 0.22]];
    for (const [i, [x, y, z, width, height]] of clusters.entries()) {
      const crown = new T.IcosahedronGeometry(1, 1);
      const vertices = crown.getAttribute('position');
      for (let v = 0; v < vertices.count; v++) {
        const vx = vertices.getX(v), vy = vertices.getY(v), vz = vertices.getZ(v);
        const shape = 1 + 0.15 * Math.sin(vx * 9 + vy * 6 + vz * 5 + i * 1.8);
        vertices.setXYZ(v, vx * shape, vy * shape, vz * shape);
      }
      parts.push(tint(crown.scale(width, height, width).translate(x, y, z), leaves[i]));
    }
  }
  const normalized = parts.map((part) => part.index ? part.toNonIndexed() : part);
  return mergeGeometries(normalized);
}

export function forest(data: Float32Array | null) {
  const group = new T.Group();
  const batches: { near: T.InstancedMesh; far: T.InstancedMesh; center: T.Vector3 }[] = [];
  if (data?.length) {
    const collections = new Map<string, number[]>();
    for (let index = 0; index < data.length; index += 6) {
      const key = `${Math.floor(data[index] / 100)},${Math.floor(data[index + 2] / 100)},${Number(data[index + 4] < 0.46)}`;
      const items = collections.get(key) ?? [];
      items.push(index);
      collections.set(key, items);
    }
    const material = new T.MeshLambertMaterial({ vertexColors: true });
    const nearModels = [treeModel(false, true), treeModel(true, true)];
    const farModels = [treeModel(false, false), treeModel(true, false)];
    const transform = new T.Object3D();
    const color = new T.Color();
    for (const [key, items] of collections) {
      const species = Number(key.endsWith(',1'));
      const near = new T.InstancedMesh(nearModels[species], material, items.length);
      const far = new T.InstancedMesh(farModels[species], material, items.length);
      for (const [i, index] of items.entries()) {
        const [x, y, z, height, seed, shade] = data.subarray(index, index + 6);
        const width = height * (0.78 + shade * 0.45);
        transform.position.set(x, y - 0.035, z);
        transform.rotation.y = (seed * 125.7 + shade * 101.3) % (2 * Math.PI);
        transform.scale.set(width, height, width);
        transform.updateMatrix();
        const light = 0.72 + shade * 0.43;
        color.setRGB(light, light * (0.95 + seed * 0.19), light * 0.92);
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
    update(position: T.Vector3, quality: GraphicsPreset) {
      if (!group.visible) return;
      const { nearTrees, farTrees } = graphicsPresets[quality];
      for (const batch of batches) {
        const distance = position.distanceToSquared(batch.center);
        batch.near.visible = distance < nearTrees ** 2;
        batch.far.visible = !batch.near.visible && distance < farTrees ** 2;
      }
    },
  };
}

export function buildings(definitions: Structure[]) {
  const group = new T.Group();
  const box = new T.BoxGeometry(1, 1, 1);
  const concrete = new T.MeshLambertMaterial({ color: '#afa99a' });
  const glazing = new T.MeshStandardMaterial({ color: '#52646b', roughness: 0.52, metalness: 0.16 });
  const doors = new T.MeshLambertMaterial({ color: '#51595c' });
  const bleachers = new T.MeshLambertMaterial({ color: '#858782' });
  const supports = new T.MeshLambertMaterial({ color: '#5d6260' });
  for (const { name, kind, width, height, roof, sections, trackSide } of definitions) {
    const roofMaterial = new T.MeshLambertMaterial({ color: roof });
    const stand = kind === 'grandstand';
    const elements = new Map<T.Material, T.Matrix4[]>();
    const dummy = new T.Object3D();
    const anchor = new T.Object3D();
    const matrix = new T.Matrix4();
    for (const [x, y, z, heading, length] of sections) {
      anchor.position.set(x, y, z);
      anchor.rotation.y = heading;
      anchor.updateMatrix();
      function part(material: T.Material, px: number, py: number, pz: number, w: number, h: number, l: number) {
        dummy.position.set(px, py, pz);
        dummy.scale.set(w, h, l);
        dummy.updateMatrix();
        const instances = elements.get(material) ?? [];
        instances.push(matrix.multiplyMatrices(anchor.matrix, dummy.matrix).clone());
        elements.set(material, instances);
      }
      if (stand) {
        part(concrete, -trackSide * width * 0.43, height * 0.34 - 1.8, 0, width * 0.16, height * 0.68 + 3.6, length);
        for (let step = 0; step < 7; step++) {
          const rise = 0.7 + step * height * 0.072;
          part(bleachers, trackSide * width * (0.41 - 0.13 * step), rise / 2 - 0.9, 0, width * 0.15, rise + 1.8, length);
        }
        for (const side of [-1, 1]) {
          part(supports, side * width * 0.40, height / 2 - 0.2, length * 0.46, 0.36, height + 0.4, 0.36);
        }
      } else {
        part(concrete, 0, height / 2 - 1.6, 0, width, height + 3.2, length);
        part(glazing, trackSide * (width / 2 + 0.035), height * 0.72, 0, 0.08, height * 0.23, length * 0.96);
        for (let bay = 0; bay < 3; bay++) {
          part(doors, trackSide * (width / 2 + 0.04), 1.45, length * (bay - 1) / 3, 0.09, 2.9, length * 0.27);
        }
      }
      part(roofMaterial, 0, height, 0, width * 1.025, 0.33, length * (stand ? 0.985 : 1));
    }
    for (const [material, instances] of elements) {
      const batch = new T.InstancedMesh(box, material, instances.length);
      batch.name = name;
      instances.forEach((transform, index) => batch.setMatrixAt(index, transform));
      batch.computeBoundingSphere();
      group.add(batch);
    }
  }
  return group;
}

export function horizon(haze: T.Color, sunDirection: T.Vector3) {
  const geometry = new T.SphereGeometry(8400, 32, 16);
  const sky = new T.Mesh(geometry, new T.ShaderMaterial({
    side: T.BackSide, depthWrite: false, fog: false, toneMapped: false,
    uniforms: { haze: { value: haze }, sun: { value: sunDirection } },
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
      void main() {
        vec3 ray = normalize(skyDirection);
        float elevation = max(ray.y, 0.0);
        vec3 air = mix(haze, vec3(0.17, 0.38, 0.65), smoothstep(0.0, 0.9, sqrt(elevation)));
        float glare = pow(max(dot(ray, sun), 0.0), 26.0);
        air = mix(air, vec3(0.93, 0.83, 0.65), 0.28 * glare);
        vec2 p = ray.xz / (0.24 + elevation);
        float streaks = sin(6.7 * p.x + 2.4 * p.y + sin(p.y * 5.3)) * 0.36
          + sin(p.x * 11.6 - p.y * 6.8) * 0.14 + sin(p.x * 19.0 + p.y * 9.0) * 0.07;
        float cloud = smoothstep(0.30, 0.61, streaks) * smoothstep(0.02, 0.27, elevation);
        gl_FragColor = vec4(mix(air, vec3(0.73, 0.80, 0.86), cloud * 0.64), 1.0);
        #include <colorspace_fragment>
      }`,
  }));
  sky.frustumCulled = false;
  sky.renderOrder = -10;
  return sky;
}
