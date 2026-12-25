import { Matrix4, Quaternion, Vector3 } from 'three';

const telemetry = {
  speed: ['speed_xyz_mps', 'speed_mps'],
  progress: ['progress_m'],
  throttle: ['throttle'],
  brake: ['brake'],
  drs: ['drs'],
  steering: ['steering_rad'],
  frontUse: ['front_utilization'],
  rearUse: ['rear_utilization'],
  frontLoad: ['front_normal_n', 'min_front_normal_n'],
  rearLoad: ['rear_normal_n', 'min_rear_normal_n'],
  left: ['left_clearance_m'],
  right: ['right_clearance_m'],
  realSpeed: ['measured_speed_mps'],
  realDelta: ['measured_delta_s'],
} as const;

type Channel = keyof typeof telemetry;
const channels = Object.keys(telemetry) as Channel[];
type Values = Record<Channel, number | null>;

interface Sample {
  time: number;
  pose: { position: Vector3; rotation: Quaternion } | null;
  values: Values;
  distance: number;
}

export interface Replay {
  name: string;
  samples: Sample[];
  duration: number;
  lapTime: number | null;
  outcome: string;
  detail: string;
  minimumLoads: boolean;
}

export interface ReplayFrame {
  position: Vector3;
  rotation: Quaternion;
  values: Values;
  hasPose: boolean;
  distance: number;
}

function csvRows(csv: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < csv.length; i++) {
    const character = csv[i];
    if (quoted) {
      if (character !== '"') {
        field += character;
      } else if (csv[i + 1] === '"') {
        field += '"';
        i++;
      } else {
        quoted = false;
      }
    } else if (character === '"' && !field) {
      quoted = true;
    } else if (character === ',' || character === '\n' || character === '\r') {
      row.push(field);
      field = '';
      if (character === ',') continue;
      if (row.some(Boolean)) rows.push(row);
      row = [];
      if (character === '\r' && csv[i + 1] === '\n') i++;
    } else {
      field += character;
    }
  }
  if (quoted) throw new Error('The CSV contains an unclosed quoted field.');
  row.push(field);
  if (row.some(Boolean)) rows.push(row);
  return rows;
}

/** A replay that grows by one CSV record at a time, for files and live laps alike. */
export function replayBuilder(
  header: string[], name: string, origin: number[], elevation: [number, number], lapTime: number | null = null,
) {
  const columns = new Map(header.map((label, index) => [label.trim(), index]));
  const has = (names: readonly string[]) => names.every((key) => columns.has(key));
  const timeKey = has(['time_s']) ? 'time_s' : 'elapsed_s';
  const fullForward = has(['body_forward_x', 'body_forward_y', 'body_forward_z']);
  const normals = has(['surface_normal_x', 'surface_normal_y', 'surface_normal_z'])
    ? ['surface_normal_x', 'surface_normal_y', 'surface_normal_z']
    : ['normal_x', 'normal_y', 'normal_z'];
  if (!has([timeKey, 'x_m', 'y_m', 'z_m', ...normals]) ||
      (!fullForward && !has(['heading_rad', 'body_forward_z']))) {
    throw new Error('Choose a trajectory CSV containing time, XYZ, forward direction and surface normals.');
  }

  const samples: Sample[] = [];
  const replay: Replay = {
    name, samples, duration: 0, lapTime, outcome: '', detail: '',
    minimumLoads: !has(['front_normal_n', 'rear_normal_n']) && has(['min_front_normal_n', 'min_rear_normal_n']),
  };
  let row = 1, start = 0;
  function push(record: string[]) {
    row++;
    if (record.length !== header.length) throw new Error(`Row ${row} has the wrong number of columns.`);
    const value = (key: string) => record[columns.get(key) ?? -1]?.trim() ?? '';
    const number = (key: string): number | null => {
      const field = value(key);
      const numeric = Number(field);
      return field && Number.isFinite(numeric) ? numeric : null;
    };
    const required = (key: string): number => {
      const numeric = number(key);
      if (numeric === null) throw new Error(`Row ${row} needs a finite ${key}.`);
      return numeric;
    };
    if (!samples.length) start = required(timeKey);
    const time = required(timeKey) - start;
    if (time < 0 || time < (samples.at(-1)?.time ?? 0)) {
      throw new Error(`Replay timestamps must be nonnegative and ordered (row ${row}).`);
    }
    const values = {} as Values;
    for (const channel of channels) {
      const key = telemetry[channel].find((candidate) => columns.has(candidate));
      values[channel] = key ? number(key) : null;
    }
    let pose: Sample['pose'] = null;
    if (value('projection_valid').toLowerCase() !== 'false') {
      const position = new Vector3(
        required('x_m') - origin[0], required('z_m') - origin[2], origin[1] - required('y_m'),
      );
      if (position.y < elevation[0] - 25 || position.y > elevation[1] + 25) {
        throw new Error(`Row ${row} has an elevation outside the circuit's range.`);
      }
      const up = new Vector3(required(normals[0]), required(normals[2]), -required(normals[1]));
      const forwardZ = required('body_forward_z');
      const forward = fullForward
        ? new Vector3(required('body_forward_x'), forwardZ, -required('body_forward_y'))
        : new Vector3().set(Math.cos(required('heading_rad')), 0, -Math.sin(required('heading_rad')))
          .multiplyScalar(Math.sqrt(Math.max(0, 1 - forwardZ ** 2))).setY(forwardZ);
      const right = new Vector3().crossVectors(forward, up);
      if (up.y <= 0 || right.lengthSq() < 0.01) throw new Error(`Invalid orientation at row ${row}.`);
      up.normalize();
      right.normalize();
      forward.crossVectors(up, right);
      const rotation = new Quaternion().setFromRotationMatrix(
        new Matrix4().makeBasis(right, up, forward.negate()),
      );
      pose = { position, rotation };
    }
    if (!samples.length && !pose) throw new Error('The replay needs a valid initial surface pose.');
    const last = samples.at(-1);
    if (last && time === last.time) samples.pop();
    const before = samples.at(-1);
    const sample = { time, pose: pose ?? (last?.time === time ? last.pose : null), values, distance: before?.distance ?? 0 };
    if (before?.pose && sample.pose) {
      const forward = new Vector3(0, 0, -1).applyQuaternion(before.pose.rotation);
      sample.distance += forward.dot(new Vector3().subVectors(sample.pose.position, before.pose.position));
    }
    samples.push(sample);
    replay.duration = time;
    const rowOutcome = value('outcome');
    if (rowOutcome || [value('terminated'), value('truncated')].some((v) => v.toLowerCase() === 'true')) {
      replay.outcome = rowOutcome || (value('truncated').toLowerCase() === 'true' ? 'truncated' : 'terminated');
      replay.detail = [value('physics_status'), value('projection_status')]
        .filter((status) => status && status !== 'ok').join(' · ');
    }
  }
  return { replay, push };
}

export function readReplay(
  csv: string, name: string, origin: number[], elevation: [number, number], lapTime: number | null = null,
): Replay {
  const [header, ...records] = csvRows(csv.replace(/^\uFEFF/, ''));
  if (!header || !records.length) throw new Error('The replay CSV has no samples.');
  const { replay, push } = replayBuilder(header, name, origin, elevation, lapTime);
  for (const record of records) push(record);
  return replay;
}

export function lowerSample(replay: Replay, time: number): number {
  let start = 0;
  let end = replay.samples.length;
  while (start + 1 < end) {
    const middle = Math.floor((start + end) / 2);
    if (replay.samples[middle].time <= time + 1e-10) start = middle;
    else end = middle;
  }
  return start;
}

export function sampleReplay(replay: Replay, time: number, frame: ReplayFrame): void {
  const index = lowerSample(replay, time);
  const a = replay.samples[index];
  const b = replay.samples[index + 1];
  const fraction = b ? Math.max(0, (time - a.time) / (b.time - a.time)) : 0;
  frame.hasPose = a.pose !== null;
  frame.distance = a.distance + (b ? (b.distance - a.distance) * fraction : 0);
  let poseIndex = index;
  while (poseIndex > 0 && !replay.samples[poseIndex].pose) poseIndex--;
  const pose = replay.samples[poseIndex].pose!;
  frame.position.copy(pose.position);
  frame.rotation.copy(pose.rotation);
  if (a.pose && b?.pose && fraction > 0) {
    frame.position.lerp(b.pose.position, fraction);
    frame.rotation.slerp(b.pose.rotation, fraction);
  }
  for (const channel of channels) {
    const first = a.values[channel];
    const next = b?.values[channel];
    frame.values[channel] = first !== null && next != null ? first + (next - first) * fraction : first;
  }
}

/** When the car first covered this distance from the start of its lap. */
export function timeAtProgress(replay: Replay, progress: number): number | null {
  const { samples } = replay;
  let low = 0, high = samples.length - 1;
  if ((samples[high].values.progress ?? -1) < progress) return null;
  while (low + 1 < high) {
    const middle = (low + high) >> 1;
    if ((samples[middle].values.progress ?? 0) <= progress) low = middle;
    else high = middle;
  }
  const a = samples[low], b = samples[high];
  const from = a.values.progress ?? 0, to = b.values.progress ?? 0;
  return a.time + (b.time - a.time) * (to > from ? (progress - from) / (to - from) : 0);
}

export function makeFrame(): ReplayFrame {
  return {
    position: new Vector3(), rotation: new Quaternion(),
    values: Object.fromEntries(channels.map((channel) => [channel, null])) as Values,
    hasPose: false, distance: 0,
  };
}
