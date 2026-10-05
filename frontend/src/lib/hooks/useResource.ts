import { useCallback, useLayoutEffect, useRef, useState } from 'react'
import type { Loader, Resource } from '../api'

export type ResourceState<T> = Resource<T> & {
  /** Re-run the loader (a no-op difference for fixtures; a real retry for live). */
  retry: () => void
}

const LOADING_META = {}

/**
 * The one loading/error/ready path for every stage, live or fixture.
 *
 * - `loader` may return a Resource synchronously (fixtures) or a Promise
 *   (live). Synchronous results are committed in a layout effect, before
 *   paint, so fixture selections never flash a loading state.
 * - Every run gets its own AbortController; changing `deps`, retrying or
 *   unmounting aborts the in-flight live request (cancellation).
 * - A failure becomes `status: 'error'` on the Resource — it never throws
 *   into the tree, so a live failure degrades one panel, never the stage.
 */
export function useResource<T>(loader: Loader<T>, deps: readonly unknown[]): ResourceState<T> {
  const [attempt, setAttempt] = useState(0)
  const [resource, setResource] = useState<Resource<T>>({ data: undefined, source: 'live', meta: LOADING_META, status: 'loading' })
  const loaderRef = useRef(loader)
  loaderRef.current = loader

  useLayoutEffect(() => {
    const controller = new AbortController()
    let outcome: Resource<T> | Promise<Resource<T>>
    try {
      outcome = loaderRef.current(controller.signal)
    } catch (error) {
      setResource({ data: undefined, source: 'unavailable', meta: {}, status: 'error', error: error instanceof Error ? error.message : 'Loading failed.' })
      return () => controller.abort()
    }
    if (outcome instanceof Promise) {
      setResource((prev) => ({ data: undefined, source: prev.source, meta: prev.meta, status: 'loading' }))
      outcome.then(
        (next) => {
          if (!controller.signal.aborted) setResource(next)
        },
        (error: unknown) => {
          if (controller.signal.aborted) return
          setResource({ data: undefined, source: 'live', meta: {}, status: 'error', error: error instanceof Error ? error.message : 'Loading failed.' })
        },
      )
    } else {
      setResource(outcome)
    }
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, attempt])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  return { ...resource, retry }
}
