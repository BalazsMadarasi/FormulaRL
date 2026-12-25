import { replayBuilder, type Replay } from './replay';

export interface LiveOptions { circuits: Record<string, { id: string; name: string }[]>; grips: number[] }

/** What the local simulation server offers, or null for a page without one. */
export async function liveOptions(): Promise<LiveOptions | null> {
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}api/options`);
    return response.ok && response.headers.get('content-type')?.includes('json') ? await response.json() : null;
  } catch {
    return null;
  }
}

/** Start a simulation and grow a replay with every decision that the server sends. */
export function startLive(
  query: { circuit: string; driver: string; grip: string }, name: string, origin: number[], elevation: [number, number],
  on: { start(replay: Replay): void; end(outcome: string): void; fail(message: string): void },
) {
  const source = new EventSource(`${import.meta.env.BASE_URL}api/live?${new URLSearchParams(query)}`);
  let builder: ReturnType<typeof replayBuilder> | null = null;
  const stop = () => source.close();
  const guard = (work: () => void) => {
    try { work(); } catch (error) { stop(); on.fail(error instanceof Error ? error.message : String(error)); }
  };
  source.addEventListener('header', event => guard(() => {
    builder = replayBuilder(JSON.parse(event.data), name, origin, elevation);
  }));
  source.addEventListener('row', event => guard(() => {
    const first = !builder!.replay.samples.length;
    builder!.push(JSON.parse(event.data));
    if (first) on.start(builder!.replay);
  }));
  source.addEventListener('end', event => { stop(); on.end(JSON.parse(event.data).outcome); });
  source.addEventListener('refused', event => { stop(); on.fail(JSON.parse((event as MessageEvent).data)); });
  source.onerror = () => { stop(); on.fail('The connection to the simulation was lost.'); };
  return stop;
}
