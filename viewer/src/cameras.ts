import * as T from 'three';
import type { ReplayFrame } from './replay';

export const views = ['chase', 'onboard', 'trackside', 'helicopter'] as const;
export type View = typeof views[number];

const worldUp = new T.Vector3(0, 1, 0);
const stations = 34;

export class Cameras {
  readonly camera = new T.PerspectiveCamera(50, 1, 0.12, 12000);
  view: View = 'chase';
  // Set for one frame when the picture jumps, so nothing smears across a cut.
  cut = true;
  private station = -1;
  private readonly forward = new T.Vector3();
  private readonly right = new T.Vector3();
  private readonly up = new T.Vector3();
  private readonly eye = new T.Vector3();
  private readonly aim = new T.Vector3();
  private readonly heading = new T.Vector3();
  private readonly point = new T.Vector3();

  constructor(private readonly path: T.Vector3[], private readonly bridges: number[]) {}

  set(view: View) {
    this.view = view;
    this.cut = true;
  }

  private nearest(p: T.Vector3) {
    let best = Infinity, row = 0;
    for (const [i, q] of this.path.entries()) {
      const d = p.distanceToSquared(q);
      if (d < best) { best = d; row = i; }
    }
    return row;
  }

  private trackside(frame: ReplayFrame) {
    const n = this.path.length, row = this.nearest(frame.position);
    const station = Math.floor(row * stations / n);
    if (station !== this.station) {
      this.station = station;
      this.cut = true;
    }
    let anchor = Math.round(n * (station + 0.66) / stations);
    // Stand clear of bridge legs.
    if (this.bridges.some(bridge => Math.abs(bridge - anchor) < 14)) anchor -= 30;
    const base = this.path[(anchor + n) % n];
    this.right.subVectors(this.path[(anchor + 2) % n], this.path[(anchor + n - 2) % n]).cross(worldUp).normalize();
    // The outside of a bend sees the car for longest.
    const ahead = this.point.subVectors(this.path[(anchor + 45) % n], base).dot(this.right);
    this.eye.copy(base).addScaledVector(this.right, (ahead > 0 ? -1 : 1) * 10.2);
    this.eye.y += 2.6 + 1.5 * (station % 3);
    // Rise above any crest between the camera and the car.
    const distance = (anchor - row + n) % n;
    for (let i = 1; i < 8; i++) {
      const crest = this.path[(row + Math.round(distance * i / 8)) % n].y;
      if (distance < n / 2) this.eye.y = Math.max(this.eye.y, frame.position.y + (crest - frame.position.y + 0.7) * 8 / i);
    }
    this.aim.copy(frame.position).addScaledVector(worldUp, 0.5).addScaledVector(this.forward, 0.6);
    this.up.copy(worldUp);
    return T.MathUtils.clamp(1000 / (this.eye.distanceTo(frame.position) + 12), 7, 44);
  }

  update(elapsed: number, frame: ReplayFrame, time: number) {
    const { camera } = this;
    this.forward.set(0, 0, -1).applyQuaternion(frame.rotation);
    this.up.copy(worldUp).applyQuaternion(frame.rotation);
    const speed = frame.values.speed ?? 0;
    let fov: number;
    if (this.view === 'trackside') {
      fov = this.trackside(frame);
    } else {
      // Follow the direction with a slight lag, so that the car leads the turn.
      if (this.cut) this.heading.copy(this.forward);
      else this.heading.lerp(this.forward, 1 - Math.exp(-elapsed * 7)).normalize();
      this.eye.copy(frame.position);
      if (this.view === 'chase') {
        this.up.lerp(worldUp, 0.6).normalize();
        this.eye.addScaledVector(this.heading, -6.1 - speed * 0.009).addScaledVector(this.up, 1.72);
        this.aim.copy(frame.position).addScaledVector(this.heading, 9).addScaledVector(this.up, 0.55);
        fov = 46 + speed * 0.13;
      } else if (this.view === 'onboard') {
        this.eye.addScaledVector(this.forward, -0.42).addScaledVector(this.up, 1.33);
        const shake = speed * 0.000028;
        this.eye.addScaledVector(this.up, shake * (Math.sin(time * 67) + 0.6 * Math.sin(time * 41)));
        this.aim.copy(this.eye).addScaledVector(this.forward, 30).addScaledVector(this.up, -2.7);
        fov = 62;
      } else {
        this.right.crossVectors(this.heading, worldUp).normalize();
        const swing = 0.5 * Math.sin(time * 0.12);
        this.eye.addScaledVector(this.heading, -34 * Math.cos(swing)).addScaledVector(this.right, 34 * Math.sin(swing));
        this.eye.y += 19;
        this.aim.copy(frame.position).addScaledVector(this.heading, 7);
        this.up.copy(worldUp);
        fov = 38;
      }
    }
    camera.position.copy(this.eye);
    camera.up.copy(this.up);
    camera.lookAt(this.aim);
    camera.fov = fov;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  }
}
