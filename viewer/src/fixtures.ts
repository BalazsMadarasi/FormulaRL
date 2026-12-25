import * as T from 'three';

const bridges = [587, 1094, 1510, 2945, 3902, 4485];

// Shared between banking configurations. Fine wire fades through the mip
// chain instead of turning into high-contrast lines in the distance.
function meshMaterial() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  ctx.strokeStyle = '#303635';
  ctx.lineWidth = 1.15;
  for (let i = -256; i <= 512; i += 16) {
    ctx.moveTo(i, 0);
    ctx.lineTo(i + 256, 256);
    ctx.moveTo(i, 0);
    ctx.lineTo(i - 256, 256);
  }
  ctx.stroke();
  const map = new T.CanvasTexture(canvas);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  const material = new T.MeshStandardMaterial({
    map, transparent: true, depthWrite: false, opacity: 0.72, side: T.DoubleSide,
  });
  material.forceSinglePass = true;
  return material;
}

function boardMaterial(distance: number) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#eeeadd';
  ctx.fillRect(0, 0, 256, 128);
  ctx.strokeStyle = ctx.fillStyle = '#192029';
  ctx.lineWidth = 6;
  ctx.strokeRect(5, 5, 246, 118);
  ctx.font = 'bold 108px Arial';
  ctx.textAlign = 'center';
  ctx.fillText(String(distance), 128, 102);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  return new T.MeshStandardMaterial({ map, roughness: 0.7 });
}

export function tracksideMaterials() {
  return {
    fence: meshMaterial(),
    boards: [boardMaterial(100), boardMaterial(50)],
    metal: new T.MeshStandardMaterial({ color: '#596161' }),
    rubber: new T.MeshStandardMaterial({ color: '#363638' }),
  };
}

export function fixtures(materials: ReturnType<typeof tracksideMaterials>) {
  const group = new T.Group();
  const wire: number[] = [], uv: number[] = [];
  const posts: T.Matrix4[] = [], tyres: T.Matrix4[] = [];
  const signs: T.Matrix4[][] = [[], []];
  const dummy = new T.Object3D();
  function post(p: T.Vector3, height: number) {
    dummy.position.copy(p);
    dummy.position.y += (height - 0.45) / 2;
    dummy.scale.set(0.085, height + 0.45, 0.085);
    dummy.updateMatrix();
    posts.push(dummy.matrix.clone());
  }

  function fence(run: T.Vector3[]) {
    let distance = 0;
    for (let i = 3; i < run.length - 3; i++) {
      const p = run[i];
      post(p, 3.15);
      if (i === 3) continue;
      const a = run[i - 1], end = distance + a.distanceTo(p);
      for (const [v, h] of [[a, 0], [p, 0], [a, 1], [p, 0], [p, 1], [a, 1]] as const) {
        wire.push(v.x, v.y + 0.68 + h * 2.45, v.z);
        uv.push((v === a ? distance : end) / 2.45, h);
      }
      distance = end;
    }
  }

  // A short stack on the road-facing side of selected steel rail ends.
  function cushion(run: T.Vector3[], side: number) {
    let until = 0;
    for (let i = 3; i < run.length - 3 && i < 7; i++) {
      const a = run[i - 1], b = run[i];
      const length = a.distanceTo(b);
      const normal = new T.Vector3(a.z - b.z, 0, b.x - a.x).normalize().multiplyScalar(side ? -1 : 1);
      while (until < length) {
        dummy.position.lerpVectors(a, b, until / length).addScaledVector(normal, 0.49);
        dummy.position.y -= 0.12;
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        tyres.push(dummy.matrix.clone());
        until += 0.69;
      }
      until -= length;
    }
  }

  // Nominal distance along the exported centre samples to an illustrative
  // turn-in row. These boards are never read by the simulation or replay.
  function boards(data: Float32Array, verge: T.BufferGeometry, rows: number, stride: number, offset: number) {
    const pos = verge.getAttribute('position');
    const center = (i: number) => new T.Vector3().fromArray(data, (i * 7 + 3) * 6);
    for (const [turn, side] of [[226, 0], [1638, 0], [2039, 0], [2568, 1], [3034, 0], [3352, 0], [4534, 1]]) {
      let row = turn, length = 0;
      for (const target of [50, 100]) {
        while (length < target && row > 0) {
          length += center(row).distanceTo(center(row - 1));
          row--;
        }
        const index = (side * rows + row) * stride + offset;
        const p = new T.Vector3().fromBufferAttribute(pos, index);
        post(p, 1.47);
        const board = new T.Object3D();
        board.position.copy(p);
        board.position.y += 1.47;
        const eye = center(row - 18);
        eye.y = board.position.y;
        board.lookAt(eye);
        board.translateZ(0.085); // Keep the entire front face clear of the post.
        board.updateMatrix();
        signs[target === 100 ? 0 : 1].push(board.matrix.clone());
      }
    }
  }

  function finish() {
    if (wire.length) {
      const geometry = new T.BufferGeometry();
      geometry.setAttribute('position', new T.Float32BufferAttribute(wire, 3));
      geometry.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
      group.add(new T.Mesh(geometry, materials.fence));
    }
    function batch(transforms: T.Matrix4[], geometry: T.BufferGeometry, material: T.Material) {
      if (!transforms.length) return;
      const mesh = new T.InstancedMesh(geometry, material, transforms.length);
      transforms.forEach((transform, i) => mesh.setMatrixAt(i, transform));
      group.add(mesh);
    }
    const face = new T.PlaneGeometry(1.55, 0.775);
    signs.forEach((items, i) => batch(items, face, materials.boards[i]));
    batch(posts, new T.BoxGeometry(), materials.metal);
    const profile: T.Vector2[] = [];
    for (let i = 0; i < 5; i++) {
      const y = i * 0.225;
      profile.push(new T.Vector2(0.29, y), new T.Vector2(0.34, y + 0.035),
        new T.Vector2(0.34, y + 0.19), new T.Vector2(0.29, y + 0.225));
    }
    profile.push(new T.Vector2(0.19, 1.125), new T.Vector2(0.19, 0));
    batch(tyres, new T.LatheGeometry(profile, 8), materials.rubber);
    return group;
  }
  return { fence, cushion, boards, finish };
}

// Batch repeated geometry independently of paint colour.
export function instanceBatch(parent: T.Group, name: string, geometry: T.BufferGeometry = new T.BoxGeometry()) {
  const transforms: T.Matrix4[] = [], colors: T.Color[] = [];
  const dummy = new T.Object3D();
  return {
    add(base: T.Matrix4, color: string, x: number, y: number, z: number,
        w: number, h: number, l: number, pitch = 0, roll = 0) {
      dummy.position.set(x, y, z);
      dummy.rotation.set(pitch, 0, roll);
      dummy.scale.set(w, h, l);
      dummy.updateMatrix();
      transforms.push(new T.Matrix4().multiplyMatrices(base, dummy.matrix));
      colors.push(new T.Color(color));
    },
    finish() {
      if (!transforms.length) return;
      const mesh = new T.InstancedMesh(geometry, new T.MeshStandardMaterial(), transforms.length);
      mesh.name = name;
      mesh.receiveShadow = true;
      transforms.forEach((transform, i) => {
        mesh.setMatrixAt(i, transform);
        mesh.setColorAt(i, colors[i]);
      });
      mesh.computeBoundingSphere();
      parent.add(mesh);
      return mesh;
    },
  };
}

// A row is a stable visual landmark in this particular export. Use the
// cross-section to keep furniture beyond the wider of the two road edges.
export interface Furniture { bridges: number[]; posts: number[]; title: string }
export const spaFurniture: Furniture = {
  bridges,
  posts: [203, 510, 735, 1018, 1365, 1612, 1812, 2004, 2213, 2431, 2630,
    2813, 3037, 3216, 3436, 3625, 3805, 4030, 4265, 4543],
  title: 'S P A',
};

export function circuitPosts(parent: T.Group, road: Float32Array,
                             sample: (x: number, z: number) => number | undefined,
                             { bridges, posts, title }: Furniture = spaFurniture) {
  const parts = instanceBatch(parent, 'Marshal posts, cameras and bridges');
  const dark = '#1c262e', alloy = '#899296', concrete = '#b7b6ac', lime = '#c9e744';
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = dark;
  ctx.fillRect(0, 0, 1024, 128);
  ctx.fillStyle = lime;
  ctx.fillRect(0, 118, 1024, 10);
  ctx.font = 'italic 900 88px Arial';
  ctx.fillText('///', 104, 91);
  ctx.fillStyle = '#f2f4ee';
  ctx.fillText('Formula', 205, 91);
  ctx.fillStyle = lime;
  ctx.fillText('RL', 209 + ctx.measureText('Formula').width, 91);
  ctx.font = 'bold 42px Arial';
  ctx.textAlign = 'right';
  ctx.fillText(title, 996, 81);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;

  const panels = new T.InstancedMesh(new T.PlaneGeometry(19.2, 2.4),
    new T.MeshStandardMaterial({ map, roughness: 0.7 }), bridges.length);
  panels.name = 'FormulaRL bridge panels';
  parent.add(panels);
  function station(row: number) {
    const vertex = (i: number) => new T.Vector3().fromArray(road, (row * 7 + i) * 6);
    const center = vertex(3), right = vertex(6).sub(vertex(0)).setY(0).normalize();
    const rotation = new T.Matrix4().makeRotationY(Math.atan2(-right.z, right.x));
    const width = Math.max(vertex(0).distanceTo(center), vertex(6).distanceTo(center));
    function at(offset: number) {
      const p = center.clone().addScaledVector(right, offset);
      const y = sample(p.x, p.z);
      if (y === undefined) return;
      return rotation.clone().setPosition(p.x, y, p.z);
    }
    return { base: rotation.setPosition(center), width, at };
  }
  for (const [i, row] of bridges.entries()) {
    const { base, width, at } = station(row);
    const span = Math.max(12, width + 7);
    const walkway = i === 0 || i === 3;
    for (const side of [-1, 1]) {
      const x = side * span;
      const foot = at(x);
      const ground = foot ? foot.elements[13] - base.elements[13] : -3;
      const low = Math.min(ground, 3) - 1;
      parts.add(base, alloy, x, (low + 7.8) / 2, 0, 0.53, 7.8 - low, 1.2);
      parts.add(base, concrete, x, low + 0.72, 0, 1.42, 2.31, 1.85);
      if (walkway) {
        const climb = 5.94 - ground;
        if (climb < 0.3) continue;
        const steps = Math.ceil(climb / 0.19);
        for (let j = 0; j < steps; j++) {
          parts.add(base, alloy, x + side * 1.52, 5.84 - j * climb / steps, -1.32 - j * 0.29, 1.86, 0.2, 0.3);
        }
        parts.add(base, alloy, x + side * 1.23, 5.79, 0, 2.51, 0.3, 2.42);
        for (const edge of [0.65, 2.36]) {
          for (let j = 0; j < steps; j += 5) {
            parts.add(base, dark, x + side * edge, 6.42 - j * climb / steps, -1.32 - j * 0.29,
              0.06, 1.21, 0.06);
          }
          for (const h of [5.66, 6.93]) parts.add(base, dark, x + side * edge, h - climb / 2, -1.32 - steps * 0.145,
            0.09, h < 6 ? 0.32 : 0.07, Math.hypot(climb, steps * 0.29), -Math.atan2(climb, steps * 0.29));
        }
      }
    }
    const depth = walkway ? 2.4 : 0.74;
    parts.add(base, alloy, 0, 5.79, 0, span * 2 + 0.5, 0.29, depth);
    parts.add(base, dark, 0, 7.07, depth / 2, span * 2 + 0.5, 2.47, 0.11);
    parts.add(base, dark, 0, 8.29, 0, span * 2 + 0.5, 0.14, depth);
    for (let j = -12; j < 12; j++) {
      parts.add(base, alloy, (j + 0.5) * span / 12, 7.01, -depth / 2,
        Math.hypot(span / 12, 2.44), 0.1, 0.13, 0, (j % 2 ? 1 : -1) * Math.atan2(2.44, span / 12));
    }
    panels.setMatrixAt(i, base.clone().multiply(new T.Matrix4().makeTranslation(0, 7.07, depth / 2 + 0.061)));
  }
  for (const [i, row] of posts.entries()) {
    const { width, at } = station(row);
    const side = i % 2 ? 1 : -1;
    const base = at(side * (width + 10));
    if (!base) continue;
    parts.add(base, concrete, 0, -0.55, 0, 3.17, 2.19, 3.9);
    parts.add(base, dark, 0, 1.12, 0, 3, 1.19, 3.68);
    parts.add(base, '#dd6c27', 0, 1.58, 0, 3.02, 0.19, 3.71);
    parts.add(base, '#e1e2d9', 0, 3.04, 0, 3.56, 0.18, 4.12);
    for (const x of [-1.4, 1.4]) for (const z of [-1.76, 1.76])
      parts.add(base, alloy, x, 2.29, z, 0.09, 1.43, 0.09);
    parts.add(base, alloy, -side * 1.75, 2.33, 2.38, 0.11, 6.4, 0.11);
    parts.add(base, dark, -side * 1.75, 2.76, 2.45, 1.31, 1.01, 0.18);
    parts.add(base, dark, -side * 1.75, 5.67, 2.38, 0.38, 0.32, 0.72);
    parts.add(base, concrete, -side * 1.75, 5.86, 2.38, 0.45, 0.08, 0.84);
    parts.add(base, '#6d776e', side * 2.15, 0.36, 0, 0.93, 1.73, 1.26);
    if (i % 4 === 2) {
      // Elevated camera deck beside selected marshal posts.
      const mount = at(side * (width + 15));
      if (!mount) continue;
      for (const x of [-1, 1]) for (const z of [-1, 1]) {
        parts.add(mount, alloy, x, 2.6, z, 0.14, 8.4, 0.14);
        parts.add(mount, alloy, x, 2.8 + z * 1.35, 0, 0.09, 0.1, 3.36, z * 0.93);
      }
      parts.add(mount, dark, 0, 5.61, 0, 2.34, 0.21, 2.34);
      for (const sign of [-1, 1]) {
        parts.add(mount, alloy, sign, 6.78, 0, 0.07, 0.07, 2);
        parts.add(mount, alloy, 0, 6.78, sign, 2, 0.07, 0.07);
      }
      parts.add(mount, dark, 0, 6.41, 0, 0.17, 1.38, 0.17);
      parts.add(mount, '#e0e1dc', 0, 7.19, 0, 1.05, 0.53, 0.64);
      parts.add(mount, dark, -side * 0.66, 7.19, 0, 0.39, 0.37, 0.37);
    }
  }
  parts.finish();
}

