import * as T from 'three';

const files = import.meta.glob('../assets/*.webp', { eager: true, query: '?url', import: 'default' }) as Record<string, string>;
const cache = new Map<string, T.Texture>();
const pending: Promise<unknown>[] = [];

export function texture(name: string, options: { srgb?: boolean; repeat?: boolean; mipmaps?: boolean; flipY?: boolean } = {}) {
  const found = cache.get(name);
  if (found) return found;
  const { srgb = false, repeat = true, mipmaps = true, flipY = true } = options;
  let map!: T.Texture;
  pending.push(new Promise((resolve, reject) => {
    map = new T.TextureLoader().load(files[`../assets/${name}.webp`], resolve, undefined,
      () => reject(new Error(`Could not load texture ${name}.`)));
  }));
  if (srgb) map.colorSpace = T.SRGBColorSpace;
  if (repeat) map.wrapS = map.wrapT = T.RepeatWrapping;
  map.flipY = flipY;
  map.generateMipmaps = mipmaps;
  map.minFilter = mipmaps ? T.LinearMipmapLinearFilter : T.LinearFilter;
  map.anisotropy = 8;
  cache.set(name, map);
  return map;
}

export const texturesReady = () => Promise.all(pending);

// The sun sits where the sky photograph has it, so that shadows, highlights
// and the visible glare agree. Azimuth is free: turn the panorama instead.
const altitude = 47.9 * Math.PI / 180, azimuth = 215 * Math.PI / 180;
export const sunDirection = new T.Vector3(
  Math.cos(altitude) * Math.sin(azimuth), Math.sin(altitude), -Math.cos(altitude) * Math.cos(azimuth));
const skyTurn = 0.5952 - (Math.atan2(sunDirection.z, sunDirection.x) / (2 * Math.PI) + 0.5);

export function skyDome() {
  return new T.Mesh(new T.SphereGeometry(9000, 48, 24), new T.ShaderMaterial({
    side: T.BackSide, depthWrite: false, fog: false, toneMapped: false,
    uniforms: {
      sky: { value: texture('sky', { mipmaps: false }) }, turn: { value: skyTurn },
      sun: { value: sunDirection }, ground: { value: 0 },
    },
    vertexShader: `
      varying vec3 ray;
      void main() {
        ray = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      uniform sampler2D sky;
      uniform float turn, ground;
      uniform vec3 sun;
      varying vec3 ray;
      void main() {
        vec3 d = normalize(ray);
        // The panorama covers the zenith down to four degrees below the horizon.
        float v = acos(clamp(d.y, -1.0, 1.0)) / (3.14159265 * 2139.0 / 4096.0);
        vec3 light = textureLod(sky, vec2(atan(d.z, d.x) / 6.2831853 + 0.5 + turn, 1.0 - min(v, 0.995)), 0.0).rgb;
        light = 6.0 * pow(light, vec3(2.4)) * vec3(0.96, 1.03, 1.0);
        // Reflected light from grass and asphalt fills the lower hemisphere of
        // the probe. The visible dome keeps the haze colour instead.
        light = mix(light, vec3(0.10, 0.125, 0.075), ground * smoothstep(0.02, -0.12, d.y));
        light += (1.0 - ground) * vec3(60.0, 54.0, 45.0) * smoothstep(0.99988, 0.99996, dot(d, sun));
        gl_FragColor = vec4(light, 1.0);
      }`,
  }));
}

// Foliage, turf and stone scatter light inside themselves and have almost no
// mirror sheen, unlike the smooth dielectric assumed by the standard model.
export function matte(shader: { fragmentShader: string }, specular = 0.2) {
  shader.fragmentShader = shader.fragmentShader.replace('#include <lights_physical_fragment>', `
    #include <lights_physical_fragment>
    material.specularColor *= ${specular.toFixed(2)};
    material.specularF90 = ${specular.toFixed(2)};
  `);
}

// Value noise shared by the ground, road and distant landscape.
export const noise = `
  float hash21(vec2 p) {
    vec3 n = fract(p.xyx * vec3(.1031,.1030,.0973));
    n += dot(n,n.yzx+33.33);
    return fract((n.x+n.y)*n.z);
  }
  float valueNoise(vec2 p) {
    vec2 i = floor(p), f = smoothstep(vec2(0.),vec2(1.),fract(p));
    return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),
               mix(hash21(i+vec2(0,1)),hash21(i+vec2(1)),f.x),f.y);
  }
  // Blend two rotated scales by low-frequency noise to hide tiling.
  vec3 untiled(sampler2D map, vec2 p, float metres) {
    vec3 a = texture2D(map, p / metres).rgb;
    vec3 b = texture2D(map, mat2(.798,-.602,.602,.798) * p / (metres * 2.37) + .37).rgb;
    return mix(a, b, smoothstep(.32,.68,valueNoise(p / (metres * 1.9))));
  }
`;

// Position and normal in world metres for box-built architecture.
function placed(shader: { vertexShader: string; fragmentShader: string }) {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\nvarying vec3 vSite, vOut; varying vec2 vRise;')
    .replace('#include <begin_vertex>', `#include <begin_vertex>
      vSite = (modelMatrix * instanceMatrix * vec4(position, 1.0)).xyz;
      vOut = mat3(modelMatrix) * mat3(instanceMatrix) * (normal / vec3(dot(instanceMatrix[0].xyz, instanceMatrix[0].xyz),
        dot(instanceMatrix[1].xyz, instanceMatrix[1].xyz), dot(instanceMatrix[2].xyz, instanceMatrix[2].xyz)));
      vRise = (position.y + vec2(0.5, 0.0)) * length(instanceMatrix[1].xyz);
      vRise.y = length(instanceMatrix[1].xyz) - vRise.x;`);
  shader.fragmentShader = shader.fragmentShader.replace('#include <common>',
    `#include <common>\nvarying vec3 vSite, vOut; varying vec2 vRise;\n${noise}`);
}

// Cast concrete and render, or coated steel where the colour is dark: panel
// joints, blotches, rain streaks below the top edge and dirt near the foot.
export function weathered(material: T.MeshStandardMaterial, ribbed = false) {
  material.onBeforeCompile = shader => {
    placed(shader);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <roughnessmap_fragment>', `
        vec3 outward = normalize(vOut);
        bool upright = abs(outward.y) < 0.6;
        vec2 p = upright ? vec2(dot(vSite.xz, normalize(vec2(outward.z, -outward.x) + 1e-5)), vSite.y) : vSite.xz;
        float grain = max(fwidth(p.x), fwidth(p.y));
        float pale = smoothstep(0.1, 0.32, dot(vColor.rgb, vec3(0.333)));
        float near = 1.0 - smoothstep(0.02, 0.12, grain);
        float blotch = valueNoise(p * 0.45) * 0.6 + valueNoise(p * 1.9 + 7.0) * 0.4;
        float speck = valueNoise(p * 23.0) - 0.5;
        float tone = 0.86 + 0.22 * blotch + 0.10 * near * speck;
        if (upright) {
          float tall = smoothstep(1.2, 2.6, vRise.x + vRise.y);
          float run = smoothstep(0.45, 0.85, valueNoise(vec2(p.x * 2.6, p.y * 0.16)) * 0.7 + valueNoise(vec2(p.x * 9.0, p.y * 0.3)) * 0.3);
          tone *= 1.0 - tall * pale * run * (0.12 + 0.3 * exp(-vRise.y * 0.8));
          tone *= 1.0 - 0.3 * tall * exp(-vRise.x * 1.6);
          vec2 cell = abs(fract(p / vec2(2.9, 1.45)) - 0.5) * vec2(2.9, 1.45);
          float joint = max(smoothstep(1.45 - 0.012 - grain, 1.45, cell.x), smoothstep(0.725 - 0.012 - grain, 0.725, cell.y));
          tone *= 1.0 - 0.38 * joint * tall * pale * ${ribbed ? '0.0' : '1.0'} * (1.0 - smoothstep(0.03, 0.2, grain));
          ${ribbed ? `float rib = smoothstep(0.0, 0.3, abs(fract(p.x / 0.33) - 0.5)) * (1.0 - smoothstep(0.06, 0.2, grain));
          tone *= mix(1.0, 0.8 + 0.22 * rib, tall * pale);
          tone *= 1.0 - 0.3 * tall * smoothstep(2.4 - 0.03 - grain, 2.4, abs(fract(p.x / 4.8) - 0.5) * 4.8);` : ''}
        }
        diffuseColor.rgb *= tone * mix(vec3(1.0), vec3(1.02, 1.0, 0.95), blotch);
        float roughnessFactor = mix(0.5, 0.86, pale) + 0.12 * (blotch - 0.5);`);
  };
}

// Tinted glazing over furnished rooms. Each pane reflects a slightly different
// piece of sky; behind it a ray is followed into a room of its own.
export function glazing(height: number, base: string) {
  const material = new T.MeshStandardMaterial({ color: '#0a0d0f', roughness: 0.04 });
  material.onBeforeCompile = shader => {
    placed(shader);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <normal_fragment_maps>', `
        vec3 outward = normalize(vOut);
        vec2 tangent = normalize(vec2(outward.z, -outward.x) + 1e-5);
        float across = dot(vSite.xz, tangent), rise = ${base};
        float pane = floor(across / 1.9);
        vec2 warp = vec2(hash21(vec2(pane, 3.0)), hash21(vec2(pane, 11.0))) - 0.5;
        warp += 0.6 * (vec2(valueNoise(vec2(across * 1.3, rise)), valueNoise(vec2(across * 1.1 + 40.0, rise * 1.2))) - 0.5);
        normal = normalize(normal + 0.045 * (viewMatrix * vec4(tangent.x * warp.x, warp.y, tangent.y * warp.x, 0.0)).xyz);`)
      .replace('#include <lights_physical_fragment>', `
        #include <lights_physical_fragment>
        material.specularColor = vec3(0.2, 0.225, 0.23);`)
      .replace('#include <opaque_fragment>', `
        vec3 sight = normalize(vSite - cameraPosition);
        vec3 ray = vec3(dot(sight.xz, tangent), sight.y, max(0.02, -dot(sight, outward)));
        const vec3 room = vec3(5.7, ${height.toFixed(2)}, 5.0);
        float number = floor(across / room.x);
        vec3 start = vec3(across - number * room.x, clamp(rise, 0.0, room.y), 0.0);
        vec3 reach = (mix(vec3(0.0), room, step(0.0, ray)) - start) / (ray + 1e-5 * sign(ray + 1e-6));
        float depth = min(min(reach.x, reach.y), reach.z);
        vec3 hit = start + ray * depth;
        float mood = hash21(vec2(number, 5.0));
        vec3 wall = mix(vec3(0.16, 0.15, 0.135), vec3(0.09, 0.10, 0.12), mood);
        vec3 inside = wall * (0.55 + 0.45 * hit.y / room.y);
        if (depth == reach.y) {
          // Suspended ceiling with light strips above, carpet below.
          float strip = step(abs(fract(hit.x / 1.9) - 0.5), 0.09) * step(abs(fract(hit.z / 2.5) - 0.5), 0.34);
          inside = ray.y > 0.0 ? wall * 0.9 + vec3(1.5, 1.42, 1.25) * strip * step(0.3, mood) : vec3(0.035, 0.036, 0.04);
        } else if (depth == reach.z) {
          float shelf = step(hit.y, 0.9 + 1.1 * hash21(vec2(floor(hit.x / 0.95), number)));
          inside *= mix(1.0, 0.3, shelf);
        }
        inside *= exp(-0.12 * hit.z) * (0.45 + 0.75 * mood);
        // Roller blinds, drawn to a different height behind each pane.
        float drawn = hash21(vec2(pane, 23.0));
        float blind = step(room.y * (1.0 - 0.7 * max(0.0, drawn - 0.62) / 0.38), rise);
        inside = mix(inside, vec3(0.17, 0.165, 0.15) * (0.9 + 0.1 * step(0.5, fract(rise * 16.0))), blind);
        float edge = max(fwidth(across), 0.004);
        float frame = 1.0 - smoothstep(0.03, 0.03 + edge, min(fract(across / 1.9), 1.0 - fract(across / 1.9)) * 1.9);
        outgoingLight = mix(outgoingLight + inside * vec3(0.62, 0.7, 0.68), vec3(0.018, 0.02, 0.022), frame);
        #include <opaque_fragment>`);
  };
  return material;
}
