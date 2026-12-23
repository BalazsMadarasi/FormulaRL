import * as T from 'three';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { skyDome } from './materials';
import type { loadScene } from './scene';

const vertexShader = 'varying vec2 st; void main() { st = uv; gl_Position = vec4(position.xy, 0., 1.); }';
const depthTools = `
  uniform sampler2D depthMap;
  uniform vec2 clip;
  uniform mat4 unproject;
  float distanceAt(vec2 uv) {
    float z = texture2D(depthMap, uv).r;
    return clip.x * clip.y / (clip.y - z * (clip.y - clip.x));
  }
  vec3 viewAt(vec2 uv) {
    vec4 ray = unproject * vec4(uv * 2. - 1., 1., 1.);
    return ray.xyz * (-distanceAt(uv) / ray.z);
  }
  float dither(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(.06711056, .00583715)))); }
`;

// Two nested orthographic shadow maps share the sun. The second light supplies
// depth only. Blend in light space so that no seam shows between them.
function cascades(scene: T.Scene, sunDirection: T.Vector3) {
  const sun = new T.DirectionalLight(new T.Color(1, 0.92, 0.8), 6.2);
  sun.castShadow = true;
  const outer = sun.clone();
  outer.intensity = 0;
  outer.target = sun.target;
  for (const [light, radius, size, bias] of [[sun, 24, 2048, 0.022], [outer, 170, 4096, 0.16]] as const) {
    Object.assign(light.shadow.camera, { left: -radius, right: radius, top: radius, bottom: -radius, near: 1, far: 900 });
    light.shadow.mapSize.set(size, size);
    light.shadow.bias = -0.00006;
    light.shadow.normalBias = bias;
  }
  scene.add(sun, sun.target, outer);
  const chunk = T.ShaderChunk.lights_fragment_begin;
  const blend = chunk.replace(/directLight\.color \*= .*directionalShadowMap\[ i \].*;/, line => `
    #if UNROLLED_LOOP_INDEX == 0
      if (directLight.visible && receiveShadow) {
        vec2 boundary = abs(vDirectionalShadowCoord[0].xy - .5);
        float fade = smoothstep(.40, .485, max(boundary.x, boundary.y));
        float occlusion = 1.;
        if (fade < 1.) { ${line.replace('directLight.color *=', 'occlusion =')} }
        if (fade > 0.) {
          DirectionalLightShadow farMap = directionalLightShadows[1];
          vec2 rim = abs(vDirectionalShadowCoord[1].xy - .5);
          float strength = 1. - smoothstep(.38, .49, max(rim.x, rim.y));
          occlusion = mix(occlusion, getShadow(directionalShadowMap[1], farMap.shadowMapSize,
            strength, farMap.shadowBias, farMap.shadowRadius, vDirectionalShadowCoord[1]), fade);
        }
        directLight.color *= occlusion;
      }
    #endif`);
  if (blend === chunk) throw new Error('The shadow shader of this Three.js version is not supported.');
  const patched = new Set<T.Material>();
  scene.traverse(node => {
    if (!(node instanceof T.Mesh) || !node.receiveShadow) return;
    for (const material of [node.material].flat() as T.Material[]) {
      if (patched.has(material)) continue;
      patched.add(material);
      const compile = material.onBeforeCompile;
      const key = compile.toString() + material.uuid;
      material.customProgramCacheKey = () => key;
      material.onBeforeCompile = (shader, renderer) => {
        compile.call(material, shader, renderer);
        shader.fragmentShader = shader.fragmentShader.replace('#include <lights_fragment_begin>', blend);
      };
    }
  });
  const across = new T.Vector3(sunDirection.z, 0, -sunDirection.x).normalize();
  const vertical = new T.Vector3().crossVectors(sunDirection, across);
  // Move the maps in whole texels, otherwise shadow edges crawl.
  return (focus: T.Vector3) => {
    const target = sun.target.position.copy(focus);
    for (const axis of [across, vertical]) {
      const along = target.dot(axis), step = 340 / 4096;
      target.addScaledVector(axis, Math.round(along / step) * step - along);
    }
    sun.position.copy(target).addScaledVector(sunDirection, 420);
    outer.position.copy(sun.position);
    sun.target.updateMatrixWorld();
  };
}

export function pipeline(renderer: T.WebGLRenderer, world: Awaited<ReturnType<typeof loadScene>>, camera: T.PerspectiveCamera) {
  renderer.toneMapping = T.NoToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  renderer.info.autoReset = false;
  const alignSun = cascades(world.scene, world.sunDirection);

  // Light everything with the sky photograph itself.
  const probe = new T.Scene(), dome = skyDome(), generator = new T.PMREMGenerator(renderer);
  dome.material.uniforms.ground.value = 1;
  probe.add(dome);
  world.scene.environmentIntensity = 0.85;
  world.scene.environment = generator.fromScene(probe, 0, 1, 10000).texture;
  generator.dispose();

  const target = (options: T.RenderTargetOptions = {}) => new T.WebGLRenderTarget(1, 1,
    { type: T.HalfFloatType, depthBuffer: false, ...options });
  const picture = target({ depthBuffer: true, samples: 4, depthTexture: new T.DepthTexture(1, 1, T.FloatType) });
  const occlusion = [target({ type: T.UnsignedByteType }), target({ type: T.UnsignedByteType })];
  const lit = target(), moved = target();
  const shared = {
    depthMap: { value: picture.depthTexture }, clip: { value: new T.Vector2() },
    unproject: { value: camera.projectionMatrixInverse }, pixel: { value: new T.Vector2() },
  };
  const pass = (fragmentShader: string, uniforms: Record<string, T.IUniform>) => new FullScreenQuad(new T.ShaderMaterial({
    vertexShader, fragmentShader, uniforms: { ...shared, ...uniforms }, depthTest: false, depthWrite: false,
  }));

  const contact = pass(`${depthTools}
    uniform vec2 pixel;
    uniform mat4 projectionMatrix;
    varying vec2 st;
    void main() {
      vec3 p = viewAt(st);
      float d = -p.z;
      if (d > 220.) { gl_FragColor = vec4(1.); return; }
      vec3 l = viewAt(st - vec2(pixel.x, 0.)), r = viewAt(st + vec2(pixel.x, 0.));
      vec3 b = viewAt(st - vec2(0., pixel.y)), t = viewAt(st + vec2(0., pixel.y));
      vec3 dx = abs(l.z - p.z) < abs(r.z - p.z) ? p - l : r - p;
      vec3 dy = abs(b.z - p.z) < abs(t.z - p.z) ? p - b : t - p;
      vec3 n = normalize(cross(dx, dy));
      float reach = mix(.55, 2.6, smoothstep(6., 60., d));
      vec2 spread = vec2(projection.x, projection.y) * .5 * reach / d;
      float turn = dither(gl_FragCoord.xy) * 6.2831853, sum = 0.;
      for (int i = 0; i < 14; i++) {
        float k = (float(i) + .5) / 14.;
        float a = turn + float(i) * 2.39996;
        vec3 v = viewAt(st + vec2(cos(a), sin(a)) * spread * k) - p;
        float len = length(v);
        sum += max(0., dot(v / max(len, .0001), n) - .09) * (1. - smoothstep(reach * .5, reach * 1.6, len));
      }
      float open = pow(clamp(1. - sum / 14. * 2.1, 0., 1.), 1.35);
      gl_FragColor = vec4(mix(open, 1., smoothstep(130., 220., d)));
    }`.replace('uniform mat4 projectionMatrix;', 'uniform vec2 projection;'), { projection: { value: new T.Vector2() } });
  const soften = pass(`${depthTools}
    uniform sampler2D raw;
    uniform vec2 pixel;
    varying vec2 st;
    void main() {
      float d = distanceAt(st), sum = 0., total = 0.;
      for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) {
        vec2 uv = st + vec2(x, y) * pixel;
        float w = 1. / (1. + 40. * abs(distanceAt(uv) - d) / d);
        sum += w * texture2D(raw, uv).r;
        total += w;
      }
      gl_FragColor = vec4(sum / total);
    }`, { raw: { value: occlusion[0].texture } });

  // Alpha marks the car, which moves with its own velocity.
  const inside = `
    uniform mat4 toWorld, toCar;
    bool onCar(vec3 world, out vec3 local) {
      local = (toCar * vec4(world, 1.)).xyz;
      return abs(local.x) < 1.12 && abs(local.z) < 2.85 && local.y > .035 && local.y < 1.4;
    }`;
  const motion = {
    toWorld: { value: camera.matrixWorld }, toCar: { value: new T.Matrix4() },
    before: { value: new T.Matrix4() }, carBefore: { value: new T.Matrix4() }, shutter: { value: 0 },
  };
  const compose = pass(`${depthTools}${inside}
    uniform sampler2D picture, contact;
    varying vec2 st;
    void main() {
      vec3 color = texture2D(picture, st).rgb;
      float open = texture2D(contact, st).r;
      // Sunlit surfaces keep most of their light. Shade gets the full effect.
      float bright = smoothstep(.05, .5, dot(color, vec3(.3, .6, .1)));
      color *= mix(open, 1., .45 * bright);
      vec3 local;
      gl_FragColor = vec4(min(color, vec3(60.)), onCar((toWorld * vec4(viewAt(st), 1.)).xyz, local) ? 1. : 0.);
    }`, { picture: { value: picture.texture }, contact: { value: occlusion[1].texture }, ...motion });
  const blur = pass(`${depthTools}${inside}
    uniform sampler2D picture;
    uniform mat4 before, carBefore;
    uniform float shutter;
    varying vec2 st;
    void main() {
      vec4 center = texture2D(picture, st);
      vec3 world = (toWorld * vec4(viewAt(st), 1.)).xyz, local;
      if (onCar(world, local)) world = (carBefore * vec4(local, 1.)).xyz;
      vec4 old = before * vec4(world, 1.);
      vec2 step_ = (st - (old.xy / old.w * .5 + .5)) * shutter;
      step_ *= min(1., .035 / max(length(step_), .00001));
      vec3 sum = center.rgb;
      float total = 1., jitter = dither(gl_FragCoord.xy) - .5;
      if (shutter > 0. && old.w > 0.) for (int i = -5; i <= 5; i++) {
        vec4 tap = textureLod(picture, st + step_ * (float(i) + jitter) / 10., 0.);
        float w = 1. - abs(tap.a - center.a);
        sum += min(tap.rgb, vec3(8.)) * w;
        total += w;
      }
      gl_FragColor = vec4(sum / total, 1.);
    }`, { picture: { value: lit.texture }, ...motion });

  const bloom = new UnrealBloomPass(new T.Vector2(256, 256), 0.16, 0.75, 1.25);
  const develop = pass(`
    uniform sampler2D picture;
    uniform vec2 pixel;
    varying vec2 st;
    // AgX base curve by Troy Sobotka, polynomial fit by Benjamin Wrensch.
    vec3 agx(vec3 v) {
      v = mat3(.842479062253094,.0423282422610123,.0423756549057051,.0784335999999992,.878468636469772,.0784336,
        .0792237451477643,.0791661274605434,.879142973793104) * v;
      v = (clamp(log2(max(v, vec3(1e-6))), -12.47393, 4.026069) + 12.47393) / 16.5;
      vec3 a = v * v, b = a * a;
      v = 15.5*b*a - 40.14*b*v + 31.96*b - 6.868*a*v + .4298*a + .1191*v - .00232;
      // A photographic look: a little more contrast and colour.
      v = pow(max(v, 0.), vec3(1.5));
      v = max(mix(vec3(dot(v, vec3(.2126,.7152,.0722))), v, 1.18), 0.);
      v = mat3(1.19687900512017,-.0528968517574562,-.0529716355144438,-.0980208811401368,1.15190312990417,-.0980434501171241,
        -.0990297440797205,-.0989611768448433,1.15107367264116) * v;
      return clamp(v, 0., 1.);
    }
    void main() {
      vec3 color = texture2D(picture, st).rgb;
      vec3 around = .25 * (texture2D(picture, st + vec2(pixel.x, 0.)).rgb + texture2D(picture, st - vec2(pixel.x, 0.)).rgb
        + texture2D(picture, st + vec2(0., pixel.y)).rgb + texture2D(picture, st - vec2(0., pixel.y)).rgb);
      color = max(color + clamp(color - around, -.06, .06) * .4, 0.);
      vec2 edge = st - .5;
      color *= 1. - .55 * dot(edge, edge);
      color = agx(color * 2.15);
      float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5;
      gl_FragColor = vec4(color + grain / 160., 1.);
    }`, { picture: { value: moved.texture } });

  const size = new T.Vector2(), inverse = new T.Matrix4(), projection = new T.Matrix4();
  function resize() {
    renderer.getDrawingBufferSize(size);
    for (const buffer of [picture, lit, moved]) buffer.setSize(size.x, size.y);
    for (const buffer of occlusion) buffer.setSize(Math.ceil(size.x / 2), Math.ceil(size.y / 2));
    bloom.setSize(size.x, size.y);
  }
  function draw(quad: FullScreenQuad, output: T.WebGLRenderTarget | null) {
    renderer.setRenderTarget(output);
    quad.render(renderer);
  }
  return {
    resize,
    render(elapsed: number, cut: boolean) {
      renderer.info.reset();
      alignSun(world.car.root.position);
      world.car.root.updateMatrixWorld();
      motion.toCar.value.copy(inverse.copy(world.car.root.matrixWorld).invert());
      motion.shutter.value = cut || elapsed <= 0 ? 0 : Math.min(1.5, 0.5 / 60 / elapsed);
      shared.clip.value.set(camera.near, camera.far);
      (contact.material as T.ShaderMaterial).uniforms.projection.value
        .set(camera.projectionMatrix.elements[0], camera.projectionMatrix.elements[5]);

      renderer.setRenderTarget(picture);
      renderer.render(world.scene, camera);
      shared.pixel.value.set(2 / size.x, 2 / size.y);
      draw(contact, occlusion[0]);
      draw(soften, occlusion[1]);
      shared.pixel.value.set(1 / size.x, 1 / size.y);
      draw(compose, lit);
      draw(blur, moved);
      bloom.render(renderer, moved, moved, 0, false);
      draw(develop, null);
      motion.before.value.copy(projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
      motion.carBefore.value.copy(world.car.root.matrixWorld);
    },
  };
}
