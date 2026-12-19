import * as T from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import type { loadScene } from './scene';
import { graphicsPresets, type GraphicsPreset } from './scenery';

const skies = {
  day: [132, 58, 12, 19, 97],
  cloud: [152, 46, 43, 28, 102],
  grey: [118, 34, 96, 46, 108],
  gold: [236, 12, 31, 39, 111],
};
const controls = [
  ['Azimuth',0,360,'°'], ['Altitude',5,85,'°'], ['Clouds',0,100,'%'],
  ['Haze',0,90,''], ['Exposure',50,160,'%'], ['Tree range',50,150,'%'],
  ['Wind',0,200,'%'], ['Scale',60,150,'%'], ['Sharpness',0,100,'%'],
] as const;

export function lighting(renderer: T.WebGLRenderer, world: Awaited<ReturnType<typeof loadScene>>,
                         camera: T.PerspectiveCamera, refresh: () => void) {
  const panel = document.querySelector<HTMLElement>('.graphics')!;
  const weather = panel.querySelector<HTMLSelectElement>('#weather')!;
  const preset = panel.querySelector<HTMLSelectElement>('#quality')!;
  const shadows = panel.querySelector<HTMLInputElement>('#shadows')!;
  const vegetation = panel.querySelector<HTMLInputElement>('#vegetation')!;
  const key = 'formularl.graphics.1';
  const ranges = controls.map(([label,min,max,unit], i) => {
    const row = document.createElement('label');
    row.innerHTML = label + '<input type="range"><output></output>';
    const input = row.querySelector('input')!;
    input.min = String(min);
    input.max = String(max);
    panel.querySelector('#tuning')!.append(row);
    input.oninput = () => {
      row.querySelector('output')!.textContent = input.value + unit;
      if (i < 5) applySky();
      if (i === 7) renderer.setPixelRatio(input.valueAsNumber / 100);
    };
    return input;
  });
  const val = (i: number) => ranges[i].valueAsNumber;
  const set = (i: number, x: number) => {
    ranges[i].value = String(x);
    ranges[i].dispatchEvent(new Event('input'));
  };
  // Two nested orthographic maps share a direction. The second light supplies
  // depth only. Blend using light-space bounds so cuts never expose a hard rim.
  const outer = world.sun.clone();
  outer.intensity = 0;
  outer.target = world.sun.target;
  world.scene.add(outer);
  const chunk = T.ShaderChunk.lights_fragment_begin;
  const blend = chunk.replace(/directLight\.color \*= .*directionalShadowMap\[ i \].*;/, line => `
    #if NUM_DIR_LIGHT_SHADOWS == 2
      #if UNROLLED_LOOP_INDEX == 0
        if (directLight.visible && receiveShadow) {
          vec2 boundary = abs(vDirectionalShadowCoord[0].xy - .5);
          float fade = smoothstep(.34,.485,max(boundary.x,boundary.y));
          float occlusion = 1.;
          if (fade < 1.) {
            ${line.replace('directLight.color *=','occlusion =')}
          }
          if (fade > 0.) {
            DirectionalLightShadow farMap = directionalLightShadows[1];
            vec2 rim = abs(vDirectionalShadowCoord[1].xy - .5);
            float strength = 1.-smoothstep(.38,.49,max(rim.x,rim.y));
            occlusion = mix(occlusion,getShadow(directionalShadowMap[1],farMap.shadowMapSize,
              strength,farMap.shadowBias,farMap.shadowRadius,vDirectionalShadowCoord[1]),fade);
          }
          directLight.color *= occlusion;
        }
      #endif
    #else
      ${line}
    #endif`);
  const patched = new Set<T.Material>();
  world.scene.traverse(node => {
    if (!(node instanceof T.Mesh) || !node.receiveShadow) return;
    for (const mat of [node.material].flat() as T.Material[]) {
      if (patched.has(mat)) continue;
      patched.add(mat);
      const compile = mat.onBeforeCompile.bind(mat), key = mat.customProgramCacheKey();
      mat.customProgramCacheKey = () => key + '-cascades';
      mat.onBeforeCompile = (shader,r) => {
        compile(shader,r);
        shader.fragmentShader = shader.fragmentShader.replace('#include <lights_fragment_begin>',blend);
      };
    }
  });
  const across = new T.Vector3(), vertical = new T.Vector3();
  function alignSun() {
    const dir = world.sunDirection;
    across.set(dir.z,0,-dir.x).normalize();
    vertical.crossVectors(dir,across);
    const target = world.sun.target.position;
    const step = world.sun.shadow.camera.right/1024;
    for (const axis of [across,vertical]) {
      const along = target.dot(axis);
      target.addScaledVector(axis,Math.round(along/step)*step-along);
    }
    world.sun.position.copy(target).addScaledVector(dir,160);
    outer.position.copy(world.sun.position);
  }
  const pmrem = new T.PMREMGenerator(renderer);
  const probe = new T.Scene();
  const skyCopy = world.sky.clone();
  probe.add(skyCopy);
  let environment: T.WebGLRenderTarget | undefined;
  let probeDirty = true;
  function applySky() {
    const azimuth = T.MathUtils.degToRad(val(0)), altitude = T.MathUtils.degToRad(val(1));
    const cloud = val(2)/100, warm = 1 - T.MathUtils.smoothstep(val(1), 8, 30);
    world.sunDirection.setFromSphericalCoords(1, Math.PI/2-altitude, -azimuth);
    world.sun.position.copy(world.sun.target.position).addScaledVector(world.sunDirection,160);
    world.sun.color.set(0xfff1de).lerp(new T.Color(0xffa05d),warm);
    world.sun.intensity = (3.17 - cloud*cloud*3.1)*(1-.28*warm);
    world.ambient.intensity = 1.08+cloud*.67-.31*warm;
    world.ambient.color.set(0xdbecff).lerp(new T.Color(0xffdbbf),warm*.48);
    const fog = world.scene.fog as T.FogExp2;
    fog.density = val(3)/100000;
    const uniforms = world.sky.material.uniforms;
    uniforms.clouds.value = cloud;
    uniforms.warm.value = warm;
    uniforms.haze.value.set(0xc4d8e2).lerp(new T.Color(0xffc59a),warm)
      .lerp(new T.Color(0xb9c2ca),cloud*cloud);
    fog.color.copy(uniforms.haze.value);
    renderer.toneMappingExposure = val(4)/100;
    renderer.shadowMap.needsUpdate = true;
    probeDirty = true;
  }
  function quality() {
    const settings = graphicsPresets[preset.value as GraphicsPreset];
    const cascades = preset.value==='high' || preset.value==='ultra';
    outer.visible = cascades;
    const radius = cascades ? 17 : 68;
    Object.assign(world.sun.shadow.camera,{left:-radius,right:radius,top:radius,bottom:-radius});
    world.sun.shadow.camera.updateProjectionMatrix();
    world.sun.shadow.normalBias = cascades ? .016 : .049;
    set(7,settings.pixelRatio*100);
    shadows.checked = settings.shadows;
    refresh();
  }
  function defaults() {
    weather.value = 'cloud';
    preset.value = 'high';
    vegetation.checked = !vegetation.disabled || vegetation.checked;
    [...skies.cloud,100,100,100,18].forEach((value,i)=>set(i,value));
    quality();
  }
  defaults();
  try {
    const saved = JSON.parse(localStorage.getItem(key) ?? 'null');
    if (saved && Object.hasOwn(skies,saved.weather) && Object.hasOwn(graphicsPresets,saved.quality)
        && saved.values?.length === ranges.length && saved.values.every(Number.isFinite)) {
      weather.value = saved.weather;
      preset.value = saved.quality;
      quality();
      saved.values.forEach((v: number,i: number)=>set(i,v));
      shadows.checked = saved.shadows;
      vegetation.checked = saved.vegetation && !vegetation.disabled;
    }
  } catch { /* Private sessions can disable storage. */ }
  function save() {
    try {
      localStorage.setItem(key,JSON.stringify({weather:weather.value, quality:preset.value,
        values:ranges.map((_,i)=>val(i)), shadows:shadows.checked, vegetation:vegetation.checked}));
    } catch { /* Keep current session settings. */ }
  }
  weather.onchange = () => skies[weather.value as keyof typeof skies].forEach((v,i)=>set(i,v));
  preset.onchange = quality;
  panel.addEventListener('change',save);
  panel.querySelector<HTMLButtonElement>('#reset-graphics')!.onclick = () => { defaults(); save(); };

  // Resolve MSAA once, then use the same depth buffer for short-range
  // occlusion and valley haze. No temporal history to invalidate at cuts.
  const buffer = new T.WebGLRenderTarget(1,1,{type:T.HalfFloatType, samples: 4,
    depthTexture: new T.DepthTexture(1,1,T.UnsignedIntType)});
  const size = new T.Vector2();
  const u = {
    picture:{value:buffer.texture}, depthMap:{value:buffer.depthTexture},
    pixel:{value:new T.Vector2()}, clip:{value:new T.Vector2()}, sharp:{value:0},
    inverseProjection:{value:camera.projectionMatrixInverse}, eye:{value:camera.matrixWorld},
    mist:{value:world.scene.fog!.color}, density:{value:0}, overcast:{value:0},
  };
  const quad = new FullScreenQuad(new T.ShaderMaterial({
    uniforms:u, depthTest:false,depthWrite:false,
    vertexShader:`varying vec2 st;
      void main(){st=uv; gl_Position=vec4(position.xy,0.,1.);}`,
    fragmentShader:`
      uniform sampler2D picture,depthMap;
      uniform vec2 pixel,clip;
      uniform float sharp,density,overcast;
      uniform mat4 inverseProjection,eye;
      uniform vec3 mist;
      varying vec2 st;
      float distanceAt(vec2 uv) {
        float z=texture2D(depthMap,uv).r;
        return clip.x*clip.y/(clip.y-z*(clip.y-clip.x));
      }
      void main(){
        float d=distanceAt(st);
        vec3 col=texture2D(picture,st).rgb;
        vec3 blur=vec3(0.);
        float occ=0.;
        vec2 axis=vec2(1.,0.);
        for(int i=0;i<4;i++){
          blur+=texture2D(picture,st+axis*pixel).rgb*.25;
          vec2 off=axis*pixel*clamp(125./d,2.,12.);
          float a=d-distanceAt(st+off),b=d-distanceAt(st-off);
          occ+=smoothstep(.015,.23,a+b)*(1.-smoothstep(.2,1.3,abs(a)+abs(b)));
          axis=vec2(axis.y,-axis.x);
        }
        col*=1.-occ*.046*(1.-smoothstep(26.,75.,d));
        col+=clamp(col-blur,-.08,.08)*sharp;
        col+=max(blur-1.,0.)*.022;
        vec4 ray=inverseProjection*vec4(st*2.-1.,1.,1.);
        vec3 pos=(eye*vec4(ray.xyz*(-d/ray.z),1.)).xyz;
        if(d<3700.){
          float shadow=sin(pos.x*.011+pos.z*.008)+sin(pos.z*.014-pos.x*.003);
          col*=1.-.085*smoothstep(.35,1.55,shadow)*overcast;
          float veil=(1.-smoothstep(-52.,38.,pos.y))*smoothstep(100.,1350.,d);
          col=mix(col,mist,veil*density*.17);
        }
        gl_FragColor=vec4(max(col,vec3(0.)),1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }));
  const advanced = renderer.extensions.has('EXT_color_buffer_float');
  return {
    get wind(){ return val(6)/100; },
    get range(){ return val(5)/100; },
    render(quality: GraphicsPreset, inspect: boolean) {
      if (renderer.shadowMap.needsUpdate) alignSun();
      if (probeDirty) {
        environment?.dispose();
        environment = pmrem.fromScene(probe,0,1,10000);
        world.scene.environment = environment.texture;
        world.scene.environmentIntensity = .32;
        probeDirty = false;
      }
      const post = advanced && !inspect && (quality==='high'||quality==='ultra');
      if (post) {
        renderer.getDrawingBufferSize(size);
        buffer.setSize(size.x,size.y);
        u.pixel.value.set(1/size.x,1/size.y);
        u.clip.value.set(camera.near,camera.far);
        u.sharp.value = val(8)/100;
        u.density.value = val(3)/45;
        u.overcast.value = Math.sin(val(2)*Math.PI/100);
        renderer.setRenderTarget(buffer);
      }
      renderer.info.autoReset = false;
      renderer.info.reset();
      renderer.render(world.scene,camera);
      if (post) {
        renderer.setRenderTarget(null);
        quad.render(renderer);
      }
    },
  };
}
