import { bridges } from './fixtures';
import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { ReplayFrame } from './replay';

export type CameraMode = 'orbit' | 'flight' | 'chase' | 'cockpit' | 'tcam' | 'nose' | 'wing'
  | 'rear' | 'wheel' | 'helmet' | 'trackside' | 'broadcast' | 'cinematic' | 'helicopter'
  | 'drone' | 'rail' | 'top' | 'technical' | 'onboard' | 'showcase' | 'intro';

const worldUp = new T.Vector3(0, 1, 0);

export class ViewerCameras {
  readonly camera = new T.PerspectiveCamera(54, 1, 0.06, 11000);
  readonly orbit: OrbitControls;
  mode: CameraMode = 'orbit';
  flightSpeed = 35;
  chaseDistance = 11;
  intro = 0;
  shot = 0;
  settings = { motion:true, eye:0, fov:54, pitch:0, horizon:0, look:0, corner:0, acceleration:0,
    vibration:0, speedFov:0, damping:9 };
  private readonly keys = new Set<string>();
  private readonly overview: T.Vector3;
  private readonly center: T.Vector3;
  private readonly orientation = new T.Euler(0, 0, 0, 'YXZ');
  private readonly forward = new T.Vector3();
  private readonly right = new T.Vector3();
  private readonly motion = new T.Vector3();
  private readonly eye = new T.Vector3();
  private readonly aim = new T.Vector3();
  private readonly up = new T.Vector3();
  private readonly look = new T.Matrix4();
  private readonly rotation = new T.Quaternion();
  private readonly ray = new T.Raycaster();
  private focus: { point: T.Vector3; eye: T.Vector3 } | null = null;
  private snap = false;

  constructor(
    readonly canvas: HTMLCanvasElement,
    bounds: T.Box3,
    readonly path: T.Vector3[],
    private readonly pickable: () => T.Object3D[],
    private readonly onLockChange: () => void,
    private readonly onLockError: (message: string) => void,
  ) {
    this.center = bounds.getCenter(new T.Vector3());
    const span = bounds.getSize(new T.Vector3());
    this.overview = this.center.clone().add(new T.Vector3(span.x * 0.51, span.z * 1.12, span.z * 0.62));
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.enableDamping = true;
    this.orbit.dampingFactor = 0.13;
    this.orbit.zoomToCursor = true;
    this.orbit.minDistance = 0.65;
    this.orbit.maxDistance = 7200;
    this.orbit.maxPolarAngle = Math.PI * 0.49;
    this.orbit.addEventListener('start', () => { this.focus = null; });
    canvas.addEventListener('dblclick', (event) => {
      if (this.mode !== 'orbit') return;
      const rect = canvas.getBoundingClientRect();
      const cursor = new T.Vector2(
        (event.clientX - rect.left) / rect.width * 2 - 1,
        1 - (event.clientY - rect.top) / rect.height * 2,
      );
      this.ray.setFromCamera(cursor, this.camera);
      const hit = this.ray.intersectObjects(this.pickable(), false)[0];
      if (!hit) return;
      const offset = this.camera.position.clone().sub(this.orbit.target);
      offset.setLength(Math.max(2.3, Math.min(offset.length(), hit.distance * 0.66)));
      this.focus = { point: hit.point, eye: hit.point.clone().add(offset) };
    });
    canvas.addEventListener('click', () => {
      if (this.mode === 'flight' && !this.locked) void this.lock();
    });
    document.addEventListener('pointerlockchange', () => {
      if (!this.locked) this.keys.clear();
      this.onLockChange();
    });
    document.addEventListener('mousemove', (event) => {
      if (this.mode !== 'flight' || !this.locked) return;
      this.orientation.y -= event.movementX * 0.0021;
      this.orientation.x = T.MathUtils.clamp(this.orientation.x - event.movementY * 0.0021, -1.55, 1.55);
      this.camera.quaternion.setFromEuler(this.orientation);
    });
    document.addEventListener('keydown', (event) => {
      if (this.mode !== 'flight' || !this.locked) return;
      if (event.code === 'Escape') {
        document.exitPointerLock();
        return;
      }
      this.keys.add(event.code);
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ShiftLeft', 'ShiftRight'].includes(event.code)) {
        event.preventDefault();
      }
    });
    document.addEventListener('keyup', (event) => this.keys.delete(event.code));
    window.addEventListener('blur', () => this.keys.clear());
    this.reset();
  }

  get locked(): boolean {
    return document.pointerLockElement === this.canvas;
  }

  async lock() {
    try {
      await this.canvas.requestPointerLock();
    } catch (error) {
      this.onLockError(error instanceof Error ? error.message : 'Pointer lock was denied.');
    } finally {
      this.onLockChange();
    }
  }

  reset() {
    this.setMode('orbit');
    this.orbit.target.copy(this.center);
    this.camera.position.copy(this.overview);
    this.camera.up.copy(worldUp);
    this.orbit.update();
  }

  setMode(mode: CameraMode) {
    const previous = this.mode;
    this.mode = mode;
    this.focus = null;
    this.keys.clear();
    if (mode !== 'flight' && this.locked) document.exitPointerLock();
    this.orbit.enabled = mode === 'orbit';
    if (mode === 'orbit' && previous !== 'orbit') {
      this.camera.getWorldDirection(this.forward);
      this.orbit.target.copy(this.camera.position).addScaledVector(this.forward, previous === 'flight' ? 45 : 12);
      this.camera.up.copy(worldUp);
      this.orbit.update();
    }
    if (mode === 'flight') {
      this.orientation.setFromQuaternion(this.camera.quaternion, 'YXZ');
      this.orientation.z = 0;
      this.camera.quaternion.setFromEuler(this.orientation);
    }
    this.snap = true;
  }

  snapFollow() {
    this.snap = true;
  }

  private moveFlight(delta: number) {
    this.forward.set(-Math.sin(this.orientation.y), 0, -Math.cos(this.orientation.y));
    this.right.crossVectors(this.forward, worldUp);
    const axis = (plus: string, minus: string) => Number(this.keys.has(plus)) - Number(this.keys.has(minus));
    this.motion.copy(this.forward).multiplyScalar(axis('KeyW', 'KeyS'))
      .addScaledVector(this.right, axis('KeyD', 'KeyA')).setY(axis('KeyE', 'KeyQ'));
    const boost = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? 4 : 1;
    this.camera.position.addScaledVector(this.motion.normalize(), delta * this.flightSpeed * boost);
  }

  private nearestRow(p:T.Vector3) {
    let best = Infinity, row = 0;
    for (let i=0;i<this.path.length;i++) {
      const d = p.distanceToSquared(this.path[i]);
      if (d<best) { best=d; row=i; }
    }
    return row;
  }

  private pathPoint(row:number, out:T.Vector3) {
    const n=this.path.length;
    const index=(Math.floor(row)+n)%n;
    return out.copy(this.path[index]).lerp(this.path[(index+1)%n],row-Math.floor(row));
  }

  private station(row:number, side:number, height:number) {
    this.pathPoint(row+2,this.forward);
    this.forward.sub(this.pathPoint(row-2,this.right)).normalize();
    this.right.crossVectors(this.forward,worldUp).normalize();
    this.pathPoint(row,this.eye).addScaledVector(this.right,side).addScaledVector(worldUp,height);
  }

  private director(frame:ReplayFrame, time:number) {
    const mode = this.mode, s = this.settings;
    // Fixed car mounts have no dependency on the layout or the replay clock.
    const n = this.path.length;
    const row = ['trackside','broadcast','cinematic','rail','onboard'].includes(mode)
      ? this.nearestRow(frame.position) : 0;
    const tangent = this.right.subVectors(this.path[(row+1)%n],this.path[(row+n-1)%n]);
    const fraction = this.eye.subVectors(frame.position,this.path[row]).dot(tangent)*2 /
      Math.max(.001,tangent.lengthSq());
    const station = (row+T.MathUtils.clamp(fraction,-.5,.5)+n)%n;
    const shot = Math.floor(station*32/n);
    this.shot = shot;
    if (mode==='intro') {
      const t = this.intro;
      if (t<5) {
        this.eye.copy(this.center).add(new T.Vector3(-640+t*84,420-t*44,-880+t*91));
        this.aim.copy(this.path[Math.floor(n*.068)]);
      } else if (t<10) {
        const r = n*(.018+(t-5)*.006);
        this.station(r,1,6.8-(t-5)*.7);
        this.pathPoint(r+32,this.aim);
      } else if (t<15) {
        this.eye.copy(frame.position).add(new T.Vector3(5*Math.cos(t),1.25,5*Math.sin(t)));
        this.aim.addScaledVector(worldUp,.57);
      } else {
        this.station(Math.floor(n*.164),-6,32-(t-15)*4);
        this.pathPoint(n*(.18+(t-15)*.003),this.aim);
      }
      this.up.copy(worldUp);
      return 46;
    }
    let view: CameraMode = mode;
    if (mode==='broadcast' || mode==='cinematic') {
      const cuts: CameraMode[] = mode==='broadcast'
        ? ['trackside','trackside','tcam','helicopter','trackside','rail','trackside','chase']
        : ['drone','rail','trackside','nose','helicopter','trackside','wheel','chase'];
      view = cuts[shot%cuts.length];
    }
    this.eye.copy(frame.position);
    this.aim.copy(frame.position);
    const speed = frame.values.speed ?? 0;
    const technical = mode==='technical' || !s.motion;
    const pitch = technical ? 0 : s.pitch/100;
    const fov = s.fov + (technical ? 0 : speed*s.speedFov/1000);
    if (view==='trackside' || view==='rail') {
      const anchor = Math.round(n*(shot+.63)/32);
      const crossing = n===4782 && bridges.find(r => Math.abs(r-anchor)<95);
      const side = shot%2===0 ? -1 : 1;
      const rail = view==='rail';
      const offset = rail ? (station-anchor)*.68 : 0;
      this.station(anchor+offset,side*(rail ? 8.6 : 9.1),shot===0 ? 3.9 : crossing ? 4.5 : rail ? 6.4 : 8+shot%4*1.6);
      // Lift over convex crests between the camera and its subject.
      for (let i=1;i<8;i++) {
        const t=i/8;
        const h=this.pathPoint(T.MathUtils.lerp(station,anchor+offset,t),this.right).y;
        this.eye.y=Math.max(this.eye.y,frame.position.y+(h-frame.position.y+.55)/t);
      }
      if (crossing && Math.abs(row-crossing)<12) {
        this.eye.copy(frame.position).addScaledVector(this.forward,-8).addScaledVector(this.up,3.2);
        this.aim.addScaledVector(this.up,.8);
        return 48;
      }
      this.up.copy(worldUp);
      const range = this.eye.distanceTo(frame.position);
      this.aim.addScaledVector(worldUp,.68).addScaledVector(this.forward,Math.min(3,range*.018));
      return T.MathUtils.clamp(1260/(range+10),12,55);
    }
    if (view==='top' || view==='technical') {
      this.eye.y+=view==='top'?95:25;
      this.up.set(0,0,-1);
      return 42;
    }
    if ((mode==='broadcast'||mode==='cinematic') && n===4782 &&
        (view==='helicopter'||view==='drone') && bridges.some(r=>Math.abs(row-r)<17)) view='tcam';
    if (view==='helicopter' || view==='drone' || view==='showcase') {
      const orbit = view==='showcase';
      const high = view==='helicopter';
      const distance = orbit ? 6.6 : high ? 83 : 25;
      const angle = orbit ? time*.43 : high ? .59 : Math.sin(time*.49)*.53;
      this.right.crossVectors(this.forward,worldUp).normalize();
      this.eye.addScaledVector(this.forward,-Math.cos(angle)*distance)
        .addScaledVector(this.right,Math.sin(angle)*distance);
      this.eye.y = frame.position.y+(orbit ? 1.65 : high ? 78 : 12);
      this.aim.y+=.62;
      this.up.copy(worldUp);
      return orbit ? 41 : high ? 31 : 48;
    }
    if (view==='onboard') view = (['tcam','helmet','nose','rear'] as const)[Math.floor(shot/2)%4];
    this.right.crossVectors(this.forward,this.up).normalize();
    if (view==='chase') {
      this.eye.addScaledVector(this.forward,-this.chaseDistance)
        .addScaledVector(this.up,1.8+this.chaseDistance*.24);
      this.aim.addScaledVector(this.forward,6+s.look).addScaledVector(this.up,.7+pitch);
    } else {
      const mounts = {
        cockpit:[0,.97,.02], helmet:[0,.94,.085], tcam:[0,1.38,-.38],
        nose:[0,.54,1.95], wing:[-.63,.33,2.4], rear:[0,1.19,-2.14], wheel:[.96,.68,.85],
      };
      const [x,y,z] = mounts[view as keyof typeof mounts] ?? mounts.cockpit;
      this.eye.addScaledVector(this.right,x).addScaledVector(this.up,y+s.eye/100)
        .addScaledVector(this.forward,z);
      this.aim.copy(this.eye).addScaledVector(this.forward,view==='rear'?-30:30)
        .addScaledVector(this.up,pitch*3+(view==='tcam'?-3.2:view==='wheel'?-4.1:0));
    }
    if (!technical) {
      this.up.lerp(worldUp,s.horizon/100).normalize();
      this.aim.addScaledVector(this.right,(frame.values.steering??0)*s.corner*.02);
      this.eye.addScaledVector(this.up,Math.sin(time*71)*speed*s.vibration*.000002);
      this.aim.y+=((frame.values.throttle??0)-(frame.values.brake??0))*s.acceleration*.003;
    }
    return fov;
  }

  update(delta: number, frame: ReplayFrame | null, time=0) {
    let fov=54;
    let near = 0.065;
    if (this.mode === 'orbit') {
      if (this.focus) {
        const weight = 1 - Math.exp(-delta * 9);
        this.orbit.target.lerp(this.focus.point, weight);
        this.camera.position.lerp(this.focus.eye, weight);
        if (this.camera.position.distanceToSquared(this.focus.eye) < 0.0001) this.focus = null;
      }
      this.orbit.update(delta);
      near = T.MathUtils.clamp(this.orbit.getDistance() / 1000, 0.045, 3.0);
    } else if (this.mode === 'flight') {
      if (this.locked) this.moveFlight(delta);
    } else if (frame) {
      this.forward.set(0, 0, -1).applyQuaternion(frame.rotation);
      this.up.copy(worldUp).applyQuaternion(frame.rotation);
      fov = this.director(frame,time);
      this.look.lookAt(this.eye, this.aim, this.up);
      this.rotation.setFromRotationMatrix(this.look);
      const weight = this.mode !== 'chase' || this.snap || !this.settings.motion ? 1 : 1 - Math.exp(-delta * this.settings.damping);
      this.camera.position.lerp(this.eye, weight);
      this.camera.quaternion.slerp(this.rotation, weight);
      this.snap = false;
    }
    if (this.camera.fov !== fov || Math.abs(near - this.camera.near) > this.camera.near * 0.04) {
      this.camera.fov = fov;
      this.camera.near = near;
      this.camera.updateProjectionMatrix();
    }
  }
}
