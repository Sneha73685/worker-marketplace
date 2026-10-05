/**
 * The one envelope every lib/api loader returns, live or fixture, so a
 * stage renders a single code path for loading / ready / error and always
 * knows where the data came from. Fixture loaders resolve synchronously;
 * live loaders return a Promise — `useResource` treats both the same.
 */

export type DataSourceKind = 'live' | 'fixture' | 'unavailable'

export type ResourceStatus = 'loading' | 'ready' | 'error'

export interface ResourceMeta {
  worldId?: string
  seed?: number
  /** Live: the HTTP route. Fixture: the fixture module it was authored in. */
  endpoint?: string
  /** One short provenance qualifier, e.g. "static copy of config/zones.yaml". */
  note?: string
}

export interface Resource<T> {
  data: T | undefined
  source: DataSourceKind
  meta: ResourceMeta
  status: ResourceStatus
  error?: string
}

export type Loader<T> = (signal: AbortSignal) => Resource<T> | Promise<Resource<T>>

export function fixtureResource<T>(data: T, meta: ResourceMeta): Resource<T> {
  return { data, source: 'fixture', meta, status: 'ready' }
}

export function liveResource<T>(data: T, meta: ResourceMeta): Resource<T> {
  return { data, source: 'live', meta, status: 'ready' }
}

export function failedResource<T>(source: DataSourceKind, meta: ResourceMeta, error: string): Resource<T> {
  return { data: undefined, source, meta, status: 'error', error }
}

// ---------------------------------------------------------------------------
// Live transport — demo/app.py only. The base URL comes from
// VITE_DEMO_API_BASE (frontend/.env); it is never hard-coded here.
// ---------------------------------------------------------------------------

export const DEMO_API_BASE: string | undefined = import.meta.env.VITE_DEMO_API_BASE?.replace(/\/+$/, '') || undefined

export class LiveRequestError extends Error {
  readonly status: number | null
  constructor(message: string, status: number | null) {
    super(message)
    this.name = 'LiveRequestError'
    this.status = status
  }
}

/** GET a demo/app.py route as JSON. Rejects with LiveRequestError — never
 * falls back to fixture data (no fixture is ever presented as live). */
export async function liveGet<T>(path: string, signal: AbortSignal): Promise<T> {
  if (!DEMO_API_BASE) {
    throw new LiveRequestError('VITE_DEMO_API_BASE is not set, so the demo backend cannot be reached.', null)
  }
  let response: Response
  try {
    response = await fetch(`${DEMO_API_BASE}${path}`, { signal })
  } catch (error) {
    if (signal.aborted) throw error
    throw new LiveRequestError(`The demo backend at ${DEMO_API_BASE} did not respond. Start it with “python -m demo.app”.`, null)
  }
  if (!response.ok) {
    let message = `GET ${path} returned ${response.status}.`
    try {
      const body = (await response.json()) as { message?: string }
      if (body.message) message = `${message} ${body.message}`
    } catch {
      // non-JSON error body: keep the status-only message
    }
    throw new LiveRequestError(message, response.status)
  }
  return (await response.json()) as T
}

/** Runs a live request and wraps the outcome in a Resource — the shared
 * success/failure shape for every live loader. */
export async function liveLoad<Raw, T>(
  path: string,
  signal: AbortSignal,
  map: (raw: Raw) => { data: T; meta?: ResourceMeta },
): Promise<Resource<T>> {
  const baseMeta: ResourceMeta = { endpoint: `GET ${path}` }
  try {
    const raw = await liveGet<Raw>(path, signal)
    const { data, meta } = map(raw)
    return liveResource(data, { ...baseMeta, ...meta })
  } catch (error) {
    if (signal.aborted) throw error
    return failedResource<T>('live', baseMeta, error instanceof Error ? error.message : 'The demo backend request failed.')
  }
}

// ---------------------------------------------------------------------------
// Session cache for SUCCESSFUL live reads only. The demo backend is
// read-only over one fixed, cached world, so a ready response cannot go
// stale within a session; failures are never cached, so Retry always
// re-requests. A cached hit is returned synchronously (no loading frame).
// ---------------------------------------------------------------------------

const liveCache = new Map<string, Resource<unknown>>()
const LIVE_CACHE_LIMIT = 64

export function cachedLive<T>(key: string, signal: AbortSignal, load: (signal: AbortSignal) => Promise<Resource<T>>): Resource<T> | Promise<Resource<T>> {
  const hit = liveCache.get(key) as Resource<T> | undefined
  if (hit) return hit
  return load(signal).then((res) => {
    if (res.status === 'ready') {
      if (liveCache.size >= LIVE_CACHE_LIMIT) liveCache.delete(liveCache.keys().next().value as string)
      liveCache.set(key, res)
    }
    return res
  })
}
