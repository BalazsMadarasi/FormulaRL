import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { ReplayFrame } from './replay';

export type CameraMode = 'orbit' | 'flight' | 'chase' | 'cockpit';

const worldUp = new T.Vector3(0, 1, 0);

export class ViewerCameras {
  readonly camera = new T.PerspectiveCamera(54, 1, 0.06, 11000);
  readonly orbit: OrbitControls;
  mode: CameraMode = 'orbit';
  flightSpeed = 35;
  chaseDistance = 11;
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

  update(delta: number, frame: ReplayFrame | null) {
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
      this.eye.copy(frame.position);
      this.aim.copy(frame.position);
      if (this.mode === 'chase') {
        this.eye.addScaledVector(this.forward, -this.chaseDistance)
          .addScaledVector(this.up, 1.8 + this.chaseDistance * 0.24);
        this.aim.addScaledVector(this.forward, 6).addScaledVector(this.up, 0.7);
      } else {
        this.eye.addScaledVector(this.forward, 0.02).addScaledVector(this.up, 0.97);
        this.aim.copy(this.eye).addScaledVector(this.forward, 30);
      }
      this.look.lookAt(this.eye, this.aim, this.up);
      this.rotation.setFromRotationMatrix(this.look);
      const weight = this.mode === 'cockpit' || this.snap ? 1 : 1 - Math.exp(-delta * 9);
      this.camera.position.lerp(this.eye, weight);
      this.camera.quaternion.slerp(this.rotation, weight);
      this.snap = false;
    }
    if (Math.abs(near - this.camera.near) > this.camera.near * 0.04) {
      this.camera.near = near;
      this.camera.updateProjectionMatrix();
    }
  }
}
