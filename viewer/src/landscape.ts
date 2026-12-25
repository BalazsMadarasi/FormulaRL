import * as T from 'three';
import type { Imagery, Structure } from './buildings';
import { distantMaterial, woods } from './ground';
import { matte } from './materials';

type Height = (x: number, z: number) => number | undefined;

function sequence(seed: number) {
  return () => (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296;
}

// Each draw covers a short section of verge. Wind and the distance fade
// operate on the blade tips only, so the roots stay fixed.
export function vergesideGrass(shoulder: T.Mesh, rows: number, clock: { value: number },
                               bare: (row: number, x: number, z: number) => boolean) {
  const radius = 85, density = 44;
  const patches: { mesh: T.InstancedMesh; bounds: T.Sphere }[] = [];
  const shape = new T.BufferGeometry();
  const vertices: number[] = [], normals: number[] = [];
  for (let i = 0; i < 11; i++) {
    const a = i * 2.4, r = 0.05 + 0.19 * Math.sqrt(i / 11);
    const x = Math.cos(a) * r, z = Math.sin(a) * r, w = 0.011, lean = 0.05 + 0.05 * (i % 4);
    const dx = Math.cos(a * 1.7) * w, dz = Math.sin(a * 1.7) * w;
    vertices.push(x - dx, -0.07, z - dz, x + dx, -0.07, z + dz,
      x + Math.cos(a) * lean, 0.44 + (i % 5) * 0.14, z + Math.sin(a) * lean);
    // Blades share the light of the turf below them, not of their thin sides.
    for (let j = 0; j < 3; j++) normals.push(Math.cos(a) * 0.3, 1, Math.sin(a) * 0.3);
  }
  shape.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
  shape.setAttribute('normal', new T.Float32BufferAttribute(normals, 3));
  const material = new T.MeshStandardMaterial({ roughness: 1, side: T.DoubleSide });
  material.onBeforeCompile = shader => {
    shader.uniforms.windTime = clock;
    shader.vertexShader = 'uniform float windTime;\n' + shader.vertexShader
      .replace('#include <begin_vertex>', `
        #include <begin_vertex>
        vec3 root = instanceMatrix[3].xyz;
        float fade = 1.0 - smoothstep(${(radius * 0.45).toFixed(1)}, ${radius.toFixed(1)}, length(cameraPosition - root));
        transformed.y = transformed.y * fade - (1.0 - fade) * 0.25;
        transformed.x += 0.07 * fade * max(0.0,position.y) * sin(dot(root.xz,vec2(0.4,0.2))-windTime*2.7);
        vColor *= 0.5 + 0.95 * max(0., position.y);
      `);
    shader.fragmentShader = shader.fragmentShader.replace('#include <normal_fragment_begin>',
      'vec3 normal = normalize(vNormal); vec3 nonPerturbedNormal = normal;');
    matte(shader, 0.2);
  };
  const rng = sequence(2486);
  const pos = shoulder.geometry.getAttribute('position'), zone = shoulder.geometry.getAttribute('runoff');
  const stride = pos.count / (2 * rows);
  const dummy = new T.Object3D(), color = new T.Color(), target = new T.Vector3();
  for (let start = 0; start < rows; start += 32) {
    const mesh = new T.InstancedMesh(shape, material, 32 * 2 * density);
    let n = 0;
    for (let row = start; row < Math.min(rows - 1, start + 32); row++) {
      for (const side of [0, 1]) {
        const index = (side * rows + row) * stride;
        if (bare(row, pos.getX(index + 3), pos.getZ(index + 3))) continue;
        if (zone.getX(index) + zone.getY(index) + zone.getW(index) > 0.05) continue;
        for (let j = 0; j < density; j++) {
          const t = rng(), u = rng(), edge = rng() < 0.3;
          const column = edge ? 0 : 1 + Math.floor(rng() * 4);
          const across = edge ? 0.3 + 0.7 * t : t;
          const k = index + column;
          dummy.position.fromBufferAttribute(pos, k).lerp(target.fromBufferAttribute(pos, k + 1), across);
          const next = target.fromBufferAttribute(pos, k + stride);
          next.x += (pos.getX(k + stride + 1) - next.x) * across;
          next.y += (pos.getY(k + stride + 1) - next.y) * across;
          next.z += (pos.getZ(k + stride + 1) - next.z) * across;
          dummy.position.lerp(next, u);
          const height = (edge ? 0.06 : column < 3 ? 0.085 : 0.16) * (0.6 + rng());
          dummy.rotation.y = rng() * Math.PI * 2;
          dummy.scale.set(1.15, height, 1.15);
          dummy.updateMatrix();
          mesh.setMatrixAt(n, dummy.matrix);
          const shade = 0.75 + rng() * 0.55, dry = rng() ** 3;
          color.setRGB((0.062 + 0.11 * dry) * shade, (0.088 + 0.07 * dry) * shade, (0.026 + 0.03 * dry) * shade);
          mesh.setColorAt(n++, color);
        }
      }
    }
    if (!n) continue;
    mesh.count = n;
    mesh.receiveShadow = true;
    mesh.computeBoundingSphere();
    patches.push({ mesh, bounds: mesh.boundingSphere! });
    shoulder.add(mesh);
  }
  return (position: T.Vector3) => {
    for (const { mesh, bounds } of patches) mesh.visible = bounds.distanceToPoint(position) < radius;
  };
}

// Extend the LiDAR corridor only on dark, consistently green aerial patches.
// The occupancy raster is a rendering aid. It is never used for track queries.
export function woodland(photo: T.Texture, imagery: Imagery, sample: Height, road: Float32Array,
                         trees: Float32Array, infrastructure: T.Group, buildings: Structure[]) {
  const random = sequence(45271);
  const map = document.createElement('canvas');
  map.width = 512;
  map.height = 736;
  const ctx = map.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(photo.image as HTMLImageElement, 0, 0, map.width, map.height);
  const pixels = ctx.getImageData(0, 0, map.width, map.height).data;
  const [[a,b,c],[d,e,f]] = imagery.viewToUv;
  const occupied = new Uint8Array(1024 * 1536);
  const cell = (x: number, z: number) => Math.floor(x * 0.5 + 410) + Math.floor(z * 0.5 + 428) * 1024;
  function reserve(x: number, z: number, r: number) {
    const center = cell(x, z);
    for (let j = -r; j <= r; j++) {
      const start = center + j * 1024;
      occupied.fill(1, start - r, start + r + 1);
    }
  }
  for (const building of buildings) {
    for (const [x, , z] of building.sections) reserve(x, z, Math.ceil(building.width / 4) + 5);
  }
  // Keep the inclined sightline from the climb to the Raidillon seats open.
  for (let row = 747; row < 1000; row += 3) {
    const p = row * 42;
    reserve(road[p], road[p + 2], 17);
  }
  const position = new T.Vector3(), scale = new T.Vector3(), transform = new T.Matrix4();
  infrastructure.traverse(child => {
    if (!(child instanceof T.InstancedMesh)) return;
    for (let i = 0; i < child.count; i++) {
      child.getMatrixAt(i, transform);
      position.setFromMatrixPosition(transform);
      scale.setFromMatrixScale(transform);
      reserve(position.x, position.z, Math.ceil(Math.hypot(scale.x, scale.z) / 4) + 2);
    }
  });
  const additions: number[] = [];
  for (let i = 0; i < trees.length; i += 6) {
    const x = trees[i], z = trees[i + 2];
    if (occupied[cell(x,z)]) continue;
    additions.push(...trees.subarray(i, i + 6));
    // Young growth at the forest edge, inside a mature tree's drip line.
    for (let k = 0; k < 2; k++) {
      const angle = random() * Math.PI * 2;
      const sx = x + 1.8 * Math.cos(angle), sz = z + 1.8 * Math.sin(angle);
      const y = sample(sx, sz);
      if (y === undefined || occupied[cell(sx, sz)] || trees[i + 3] < 6) continue;
      additions.push(sx, y, sz, 0.8 + random() * 2.45, 0.5 + 0.49 * random(), 0.28 + random() * 0.56);
    }
  }
  for (let i = 0; i < road.length; i += 42) reserve(road[i + 18], road[i + 20], 10);
  for (let i = 0; i < trees.length; i += 6) reserve(trees[i], trees[i + 2], 2);
  // Shaded foliage in the September atlas has a pronounced blue cast.
  const darkCanopy = (i: number) => pixels[i + 3] > 232 && pixels[i + 1] < 92
    && pixels[i + 1] > pixels[i] * 1.09 && pixels[i + 1] > pixels[i + 2] * 0.78;
  for (let z0 = -600; z0 < 1920; z0 += 8) for (let x0 = -635; x0 < 970; x0 += 8) {
    const x = x0 + random() * 6, z = z0 + random() * 6;
    if (occupied[cell(x,z)]) continue;
    const u = Math.floor((a * x + b * z + c) * map.width);
    const v = Math.floor((1 - d * x - e * z - f) * map.height);
    const i = (v * map.width + u) * 4;
    if (!darkCanopy(i) || !darkCanopy(i + 8) || !darkCanopy(i - map.width * 8)) continue;
    const y = sample(x, z);
    if (y === undefined) continue;
    const conifer = random() < 0.56 + 0.28 * Math.sin(x * 0.027 + z * 0.034);
    const height = 13 + 13 * random() + 3.8 * Math.cos(x * 0.04 - z * 0.06);
    additions.push(x, y, z, height, conifer ? random() * 0.45 : 0.47 + random() * 0.53, random());
    if (random() < 0.28) {
      const sx = x - 3.8, sz = z + 2.6, sy = sample(sx, sz);
      if (sy !== undefined && !occupied[cell(sx,sz)]) additions.push(sx, sy, sz, 1.7 + random() * 4, 0.5 + 0.5 * random(), random());
    }
  }
  return new Float32Array(additions);
}

// Project a soft footprint under each canopy. One precomputed mask keeps the
// forest floor grounded without adding a separate decal or draw per tree.
export function canopyMask(data: Float32Array, imagery: Imagery) {
  const mask = document.createElement('canvas');
  mask.width = 1024;
  mask.height = 1460;
  const ctx = mask.getContext('2d')!;
  const spot = document.createElement('canvas');
  spot.width = spot.height = 32;
  const brush = spot.getContext('2d')!;
  const radial = brush.createRadialGradient(16, 16, 0, 16, 16, 16);
  radial.addColorStop(0, 'rgba(0,0,0,0.87)');
  radial.addColorStop(0.52, 'rgba(0,0,0,0.43)');
  radial.addColorStop(1, 'rgba(0,0,0,0)');
  brush.fillStyle = radial;
  brush.fillRect(0, 0, 32, 32);
  const [[a,b,c],[d,e,f]] = imagery.viewToUv;
  for (let i = 0; i < data.length; i += 6) {
    const x = data[i], z = data[i + 2], r = Math.max(0.68, data[i + 3] * 0.24);
    ctx.drawImage(spot, (a*x + b*z + c)*mask.width - r, (1 - d*x - e*z - f)*mask.height - r, r*2, r*2);
  }
  return new T.CanvasTexture(mask);
}

// Concentric strips share the original five-metre perimeter exactly: west, south,
// width and height of the detailed terrain. The outer samples use a 16 m overview.
export function outerTerrain(data: ArrayBuffer, imagery: Imagery, sample: Height, datum: number,
                             inner: number[], village: boolean) {
  const [west, north] = new Uint32Array(data, 0, 2);
  const heights = new Uint16Array(data, 8);
  const [[a,b,c],[d,e,f]] = imagery.viewToUv;
  const [left, bottom, right, top] = imagery.bounds!;
  const det = a * e - b * d;
  const positions: number[] = [], indices: number[] = [];
  function height(x: number, y: number) {
    const u = T.MathUtils.clamp((x - west) / 16 - 0.5, 0, 510.999);
    const v = T.MathUtils.clamp((north - y) / 16 - 0.5, 0, 510.999);
    const i = Math.floor(u), j = Math.floor(v), k = j * 512 + i;
    return T.MathUtils.lerp(T.MathUtils.lerp(heights[k], heights[k + 1], u - i),
      T.MathUtils.lerp(heights[k + 512], heights[k + 513], u - i), v - j) / 10 - datum;
  }
  const perimeter: [number, number][] = [];
  const [x0, y0, wide, high] = inner, across = Math.round(wide / 5), along = Math.round(high / 5);
  for (let i = 0; i < across; i++) perimeter.push([i / across, 0]);
  for (let i = 0; i < along; i++) perimeter.push([1, i / along]);
  for (let i = 0; i < across; i++) perimeter.push([1 - i / across, 1]);
  for (let i = 0; i < along; i++) perimeter.push([0, 1 - i / along]);
  const n = perimeter.length;
  for (const margin of [0,5,12,22,36,55,80,115,160,215,280,360,450,560,680,820,980,1160,
    1360,1580,1820,2090,2380,2720,3120,3600,4200,5000]) {
    const start = positions.length / 3;
    for (const [i,[tx,ty]] of perimeter.entries()) {
      const east = x0 + tx * wide + (2 * tx - 1) * margin;
      const northing = y0 + ty * high + (2 * ty - 1) * margin;
      const u = (east - left) / (right - left) - c, v = (northing - bottom) / (top - bottom) - f;
      const x = (u * e - v * b) / det, z = (v * a - u * d) / det;
      // Sample just inside the boundary to tolerate float32 rounding.
      const original = margin ? undefined : sample(x * 0.99999, z * 0.99999);
      const h = original ?? height(east, northing);
      positions.push(x, h, z);
      if (start) {
        const k = start + i, l = start + (i + 1) % n;
        indices.push(k - n, k, l, k - n, l, l - n);
      }
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));

  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new T.Mesh(geometry, distantMaterial());

  // Plant the woods that the ground map shows, seated on the triangles.
  const random = sequence(922);
  const trees: number[] = [];
  const at = (k: number) => new T.Vector3(positions[k * 3], positions[k * 3 + 1], positions[k * 3 + 2]);
  for (let ring = 1; ring < 18; ring++) for (let i = 0; i < n; i++) {
    const p = at((ring - 1) * n + i), q = at((ring - 1) * n + (i + 1) % n), r = at(ring * n + i), s = at(ring * n + (i + 1) % n);
    if (!Number.isFinite(p.y + q.y + r.y + s.y)) continue;
    const area = Math.abs((s.x - p.x) * (r.z - q.z) - (s.z - p.z) * (r.x - q.x)) / 2;
    let expected = area / (ring < 9 ? 85 : ring < 14 ? 150 : 260) + random();
    while (--expected > 0) {
      const u = random(), v = random();
      const a = p.clone().lerp(q, u), b = r.clone().lerp(s, u);
      a.lerp(b, v);
      if (woods(a.x, a.z) < 0.35 + 0.5 * random()) continue;
      trees.push(a.x, a.y - 0.5, a.z, 14 + 12 * random(), random(), random());
    }
  }
  mesh.name = 'Horizon';
  if (!village) return { mesh, trees: new Float32Array(trees) };
  // Approximate village silhouettes along the NW approach. Reuse a single
  // pitched-roof prism, seating each house on the actual triangulated slope.
  const houses = new T.BufferGeometry();
  const corners = [[-1,-1],[1,-1],[1,0],[0,.54],[-1,0]];
  const facade: number[] = [], tones: number[] = [];
  function face(ids: number[], tone: number) {
    for (const id of ids) {
      facade.push(...corners[id%5],id < 5 ? -1 : 1);
      tones.push(tone,tone*.96,tone*.9);
    }
  }
  for (let i=0;i<5;i++) {
    const j=(i+1)%5;
    face([i,j,j+5,i,j+5,i+5], i===2 || i===3 ? .062 : .34);
  }
  face([0,2,1,0,4,2,2,4,3,5,6,7,5,7,9,7,8,9],.31);
  houses.setAttribute('position',new T.Float32BufferAttribute(facade,3));
  houses.setAttribute('color',new T.Float32BufferAttribute(tones,3));
  houses.computeVertexNormals();
  const hamlet = new T.InstancedMesh(houses,new T.MeshStandardMaterial({vertexColors:true}),120);
  const transform = new T.Object3D();
  const ray = new T.Raycaster(new T.Vector3(),new T.Vector3(0,-1,0));
  let count = 0;
  for (let i=0;i<120;i++) {
    const lane = i%30, row = Math.floor(i/30);
    ray.ray.origin.set(-1370 + lane*26 + random()*7,700,-920 - row*47 + lane*11 + random()*13);
    const ground = ray.intersectObject(mesh,false)[0];
    if (!ground) continue;
    transform.position.copy(ground.point);
    transform.position.y += 4 + random()*2;
    transform.scale.set(4+random()*2,10,5+random()*4);
    transform.rotation.y = -.38 + random()*.24;
    transform.updateMatrix();
    hamlet.setMatrixAt(count++,transform.matrix);
  }
  hamlet.count = count;
  mesh.add(hamlet);
  return { mesh, trees: new Float32Array(trees) };
}
