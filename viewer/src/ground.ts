import * as T from 'three';
import { matte, noise, texture } from './materials';
import { pitCoordinates } from './pit';

// Woodland and fields beyond the survey. One map drives both the ground colour
// and the trees standing on it, so the two always agree.
const coverSize = 1024, coverSpan = 13000;
const fract = (x: number) => x - Math.floor(x);
function hash(x: number, y: number) {
  let a = fract(x * 0.1031), b = fract(y * 0.1030), c = fract(x * 0.0973);
  const d = a * (b + 33.33) + b * (c + 33.33) + c * (a + 33.33);
  a += d; b += d; c += d;
  return fract((a + b) * c);
}
function smoothNoise(x: number, y: number) {
  const i = Math.floor(x), j = Math.floor(y);
  const u = T.MathUtils.smoothstep(x - i, 0, 1), v = T.MathUtils.smoothstep(y - j, 0, 1);
  return T.MathUtils.lerp(T.MathUtils.lerp(hash(i, j), hash(i + 1, j), u),
    T.MathUtils.lerp(hash(i, j + 1), hash(i + 1, j + 1), u), v);
}
export function woods(x: number, z: number) {
  const cover = smoothNoise(x * 0.0021 + 40, z * 0.0021 + 40) * 0.55 + smoothNoise(x * 0.0067 + 90, z * 0.0067 + 90) * 0.3
    + smoothNoise(x * 0.021 + 200, z * 0.021 + 200) * 0.15;
  return T.MathUtils.smoothstep(cover, 0.435, 0.475);
}
let coverMap: T.DataTexture | undefined;
function countrysideMap() {
  if (coverMap) return coverMap;
  const data = new Uint8Array(coverSize ** 2);
  for (let j = 0; j < coverSize; j++) for (let i = 0; i < coverSize; i++) {
    data[j * coverSize + i] = 255 * woods(((i + 0.5) / coverSize - 0.5) * coverSpan, ((j + 0.5) / coverSize - 0.5) * coverSpan);
  }
  coverMap = new T.DataTexture(data, coverSize, coverSize, T.RedFormat);
  coverMap.magFilter = T.LinearFilter;
  coverMap.minFilter = T.LinearMipmapLinearFilter;
  coverMap.generateMipmaps = true;
  coverMap.needsUpdate = true;
  return coverMap;
}

const palette = `
  const vec3 meadow = vec3(.047, .064, .020);
  const vec3 hay = vec3(.118, .103, .050);
  const vec3 litter = vec3(.046, .038, .022);
  const vec3 canopy = vec3(.017, .026, .012);
`;
const countryside = `
  uniform sampler2D coverMap;
  vec3 fields(vec2 p) {
    // Fields: large plots that differ in crop and cut.
    vec2 q = mat2(.83,-.56,.56,.83) * p + 34. * vec2(valueNoise(p*.006), valueNoise(p.yx*.006));
    float plot = hash21(floor(q / vec2(190., 130.)) + 7.);
    vec3 field = mix(meadow * (.8 + .5*plot), hay, .75 * smoothstep(.55, .95, plot));
    return field * (.84 + .32 * valueNoise(p * .045));
  }
  vec3 countryside(vec2 p) {
    float wood = texture2D(coverMap, p / ${coverSpan.toFixed(1)} + .5).r;
    vec3 crowns = canopy * (.6 + .9 * valueNoise(p * .16));
    return mix(fields(p), crowns, wood);
  }
`;

export function distantMaterial() {
  const material = new T.MeshStandardMaterial({ roughness: 1 });
  material.onBeforeCompile = shader => {
    shader.uniforms.coverMap = { value: countrysideMap() };
    shader.vertexShader = 'varying vec2 site;\n' + shader.vertexShader
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nsite = position.xz;');
    shader.fragmentShader = 'varying vec2 site;\n' + noise + palette + countryside + shader.fragmentShader
      .replace('#include <color_fragment>', 'diffuseColor.rgb = countryside(site);');
    matte(shader, 0.1);
  };
  return material;
}

// Aerial photography decides what covers the ground. Close-up photographs of
// turf, stone and asphalt supply how it looks. Without a photograph, a map of the
// land cover does: paved, sand, vegetation (fields, then woods) and dry land.
export function groundMaterial(photo: T.Texture | null, canopy: T.Texture | null, pavement?: T.Texture, mapped = false) {
  const material = new T.MeshStandardMaterial({ roughness: 1, map: photo });
  if (mapped) Object.assign((material as unknown as { defines: object }).defines, { LAND_COVER: '' });
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, {
      coverMap: { value: countrysideMap() }, canopyShade: { value: canopy }, pitMap: { value: pavement },
      grassMap: { value: texture('grass', { srgb: true }) }, grassBump: { value: texture('grass-normal') },
      gravelMap: { value: texture('gravel', { srgb: true }) }, gravelBump: { value: texture('gravel-normal') },
      forestMap: { value: texture('forest', { srgb: true }) }, tarMap: { value: texture('asphalt', { srgb: true }) },
    });
    const varyings = 'varying vec2 site; varying float vergeWidth; varying vec4 zone;\n';
    shader.vertexShader = 'attribute float edgeDistance; attribute vec4 runoff;\n' + varyings + shader.vertexShader
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nsite = position.xz; vergeWidth = edgeDistance; zone = runoff;');
    shader.fragmentShader = varyings + noise + palette + countryside + `
      uniform sampler2D canopyShade, pitMap, grassMap, grassBump, gravelMap, gravelBump, forestMap, tarMap;
      ` + shader.fragmentShader
      .replace('#include <map_fragment>', '')
      .replace('#include <color_fragment>', `
        float away = length(vViewPosition);
        float close = 1. - smoothstep(60., 260., away);
        float broad = valueNoise(site * .021) * .6 + valueNoise(site * .057 + 9.) * .4, patchy = valueNoise(site * .17), fine = valueNoise(site * 1.9);

        // Turf varies slowly between lush and sun-dried.
        vec3 blades = untiled(grassMap, site, 2.6) * 5.;
        blades = pow(max(blades, 0.), vec3(1.7)) * mix(.7, 1.25, valueNoise(site * .9)) * mix(.8, 1.15, valueNoise(site * 3.7));
        float dry = smoothstep(.45, .95, broad * .62 + patchy * .38);
        vec3 aerial = vec3(.08, .1, .04);
        float known = 0., cover = 0., built = 0.;
        #ifdef LAND_COVER
          vec4 mapped = texture2D(map, vMapUv);
          vec2 inside = min(vMapUv, 1. - vMapUv);
          known = smoothstep(0., .03, min(inside.x, inside.y) + patchy * .004);
          cover = max(texture2D(canopyShade, vMapUv).a, smoothstep(.62, .95, mapped.b));
        #elif defined(USE_MAP)
          vec4 photo = texture2D(map, vMapUv);
          vec3 around = texture2D(map, vMapUv, 4.5).rgb;
          vec2 grid = vMapUv * vec2(1830., 2610.) - vec2(125., 70.);
          vec2 inset = min(grid, vec2(1545., 2480.) - grid);
          known = photo.a * smoothstep(0., 90., min(inset.x, inset.y) + patchy * 14.);
          aerial = photo.rgb;
          cover = texture2D(canopyShade, vMapUv).a;
          // Only sizeable neutral areas are pavement. Small pale marks are glare or soil.
          float spread = max(around.r, max(around.g, around.b)) - min(around.r, min(around.g, around.b));
          built = (1. - smoothstep(.07, .14, spread / max(dot(around, vec3(.3, .6, .1)), .02))) * smoothstep(.1, .17, around.g);
        #endif
        float light = dot(aerial, vec3(.3, .6, .1));
        float earth = smoothstep(.02, .09, aerial.r - aerial.b) * smoothstep(.09, .24, light);
        float grey = (1. - smoothstep(.12, .3, (max(aerial.r, max(aerial.g, aerial.b)) - min(aerial.r, min(aerial.g, aerial.b))) / max(light, .02)))
          * smoothstep(.1, .2, light);
        float dark = 1. - smoothstep(.02, .07, light);
        dry = clamp(dry * .55 + earth * .5, 0., 1.);
        vec3 turf = mix(meadow, hay, dry * .72) * mix(vec3(1.), blades, .35 + .65 * close);
        turf *= .62 + .72 * broad;
        vec3 floor_ = litter * untiled(forestMap, site, 3.1) * 5.;
        vec3 tar = vec3(.092) * untiled(tarMap, site, 3.7) * 5. * (.86 + .28 * patchy);
        vec3 stones = vec3(.46, .395, .3) * mix(vec3(1.), untiled(gravelMap, site, 1.7) * 5., .3 + .7 * close) * (.88 + .2 * patchy);

        float slope = 1. - abs((vec4(normalize(vNormal), 0.) * viewMatrix).y);
        vec3 land = mix(turf, floor_, max(cover * .9, dark * .55));
        land = mix(land, tar * clamp(light * 5., .7, 1.7), grey * built * known * (1. - cover) * (1. - smoothstep(.006, .02, slope)));
        float stony = 0., paved = 0.;
        #ifdef LAND_COVER
          // Ragged borders hide the metre cells of the map.
          float wander = .3 * (patchy - .5) + .14 * (fine - .5);
          stony = smoothstep(.42, .58, mapped.g + wander);
          paved = smoothstep(.44, .56, mapped.r + .3 * wander);
          land = mix(turf, fields(site) * mix(vec3(1.), blades, .3 + .5 * close), smoothstep(.2, .45, mapped.b + wander));
          land = mix(land, floor_, cover * .9);
          land = mix(land, stones, stony);
          land = mix(land, tar, paved);
          land = mix(vec3(.018, .034, .042), land, smoothstep(.4, .6, mapped.a));
        #endif

        // The verge: a ragged lip of asphalt, then turf or the surveyed runoff.
        float ragged = vergeWidth + .16 * (fine - .5) + .1 * (patchy - .5);
        float near = 1. - smoothstep(6.4, 9., vergeWidth);
        #ifndef LAND_COVER
          land = mix(land, turf, near);
        #endif
        float total = dot(zone, vec4(1.));
        if (total > 0.) {
          float w = vergeWidth;
          float gravelBed = smoothstep(1.12, 1.3, ragged);
          vec3 enamel = vec3(.02, .13, .075) * (.85 + .3 * fine);
          float stripe = smoothstep(2.42, 2.47, w) * (1. - smoothstep(2.57, 2.62, w));
          vec3 painted = mix(mix(enamel, tar, smoothstep(2.47, 2.55, w)), vec3(.5), stripe * close);
          vec3 surface = (zone.x * tar + zone.y * mix(tar, stones, gravelBed)
            + zone.z * mix(tar, turf, smoothstep(.9, 1.1, ragged)) + zone.w * painted) / total;
          float strength = min(total, 1.) * (1. - smoothstep(6.2, 6.9, w + 1.3 * (patchy - .5)));
          land = mix(land, surface, strength);
          stony = strength * zone.y / total * gravelBed;
          paved = strength * (zone.x + zone.w * .6) / total;
        }
        float lip = 1. - smoothstep(.1, .24, ragged);
        land = mix(land, tar * mix(vec3(.72, .67, .58), vec3(1.), lip), 1. - smoothstep(.16, .42, ragged));
        paved = max(paved, lip);

        float ambient = 1. - .5 * cover;
        ${pavement ? `
        vec2 st = (${pitCoordinates} * site + vec2(112., 480.)) * vec2(6. / 1536., 6. / 4096.);
        st.y = 1. - st.y;
        if (all(greaterThan(st, vec2(0.))) && all(lessThan(st, vec2(1.)))) {
          vec4 drawn = texture2D(pitMap, st);
          float gravel = smoothstep(.06, .19, drawn.r - drawn.b) * smoothstep(.2, .37, drawn.g);
          float lawn = smoothstep(.02, .06, drawn.g - max(drawn.r, drawn.b));
          vec3 top = mix(drawn.rgb * .72 * untiled(tarMap, site, 3.7) * 5., stones, gravel);
          top = mix(top, turf, lawn * step(drawn.b, drawn.r));
          float border = smoothstep(0., .013, min(st.x, min(st.y, 1. - st.y)));
          float strength = drawn.a * border * (total > 0. ? smoothstep(.9, 1.4, vergeWidth) : 1.);
          land = mix(land, top, strength);
          stony = mix(stony, gravel, strength);
          paved = mix(paved, 1. - max(gravel, lawn), strength);
        }` : ''}
        #ifdef USE_MAP
          float edge = vergeWidth < 12. ? 1. : known;
          land = mix(countryside(site), land, edge);
        #endif
        diffuseColor.rgb = max(land, vec3(.003));`)
      .replace('#include <normal_fragment_maps>', `
        vec2 relief = mix(texture2D(grassBump, site / 2.6).xy, texture2D(gravelBump, site / 1.7).xy, stony) * 2. - 1.;
        relief *= close * mix(.8, .15, paved);
        normal = normalize(normal + (viewMatrix * vec4(relief.x, 0., relief.y, 0.)).xyz);`)
      .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= ambient;');
    matte(shader, 0.12);
  };
  return material;
}

// The resurfaced track. Rubber builds up along the line that is driven.
export function trackMaterial(grid: string, labels: T.Texture | null) {
  const material = new T.MeshStandardMaterial({ roughness: 0.9 });
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, {
      tarMap: { value: texture('asphalt', { srgb: true }) }, tarBump: { value: texture('asphalt-normal') },
      gridLabels: { value: labels }, showGrid: { value: Boolean(labels) },
    });
    const varyings = 'varying vec2 site, straight; varying float side, drift;\n';
    shader.vertexShader = 'attribute float lateral, line;\n' + varyings + shader.vertexShader
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        site = position.xz; side = lateral; drift = lateral - line;
        straight = ${pitCoordinates} * position.xz;`);
    shader.fragmentShader = varyings + noise + 'uniform sampler2D tarMap, tarBump, gridLabels; uniform bool showGrid;\n'
      + shader.fragmentShader
        .replace('#include <roughnessmap_fragment>', `
          float roughnessFactor = roughness;
          float away = length(vViewPosition);
          vec3 stone = untiled(tarMap, site, 2.3) * 5.;
          float broad = valueNoise(site * .06), patchy = valueNoise(site * .5);
          vec3 tar = vec3(.083, .083, .084) * mix(vec3(1.), pow(max(stone, 0.), vec3(1.6)), 1. - .5 * smoothstep(20., 160., away));
          tar *= .78 + .4 * broad + .16 * (patchy - .5);
          // Two darker bands left by the tyres, inside one wide polished lane.
          float lane = exp(-drift * drift / 5.5);
          float wheels = exp(-pow(abs(drift) - .82, 2.) / .13);
          float rubber = clamp(.62 * lane + .3 * wheels, 0., 1.) * (.78 + .3 * patchy);
          tar *= 1. - .5 * rubber;
          // Paving seams run along the lanes.
          float seam = abs(fract((side + .35 * broad) / 4.1) - .5) * 4.1;
          tar *= 1. - .22 * (1. - smoothstep(.0, .035 + .0012 * away, seam)) * (1. - smoothstep(60., 200., away));
          roughnessFactor = .93 - .17 * rubber;
          diffuseColor.rgb = tar;
          ${grid}`)
        .replace('#include <normal_fragment_maps>', `
          vec2 relief = texture2D(tarBump, site / 2.3).xy * 2. - 1.;
          relief *= .6 * (1. - smoothstep(15., 90., away)) * (1. - .4 * rubber);
          normal = normalize(normal + (viewMatrix * vec4(relief.x, 0., relief.y, 0.)).xyz);`);
    matte(shader, 0.62);
  };
  return material;
}
