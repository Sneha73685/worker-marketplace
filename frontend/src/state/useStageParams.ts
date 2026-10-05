import { useCallback, useMemo } from 'react'
import { useSearchParams } from 'react-router-dom'

/**
 * Typed URL search-param state — the URL is the source of truth for every
 * stage selection (task, worker, model, estimator, view, ...), so it
 * survives reload, back/forward, direct links and sharing. No global store.
 */

// Method syntax (not arrow properties) so codecs of different value types
// fit one Schema record — method parameters are checked bivariantly.
export interface ParamCodec<V> {
  parse(raw: string | null): V
  /** `null` removes the param from the URL. */
  serialize(value: V): string | null
}

export const stringParam: ParamCodec<string | null> = {
  parse: (raw) => (raw && raw.trim() ? raw : null),
  serialize: (value) => value,
}

export function enumParam<T extends string>(allowed: readonly T[], fallback: T): ParamCodec<T> {
  return {
    parse: (raw) => (raw && (allowed as readonly string[]).includes(raw) ? (raw as T) : fallback),
    serialize: (value) => value,
  }
}

/** Like enumParam, but an absent param stays `null` (lets a stage tell
 * "user chose" from "not specified" — e.g. inferring a view from a task). */
export function optionalEnumParam<T extends string>(allowed: readonly T[]): ParamCodec<T | null> {
  return {
    parse: (raw) => (raw && (allowed as readonly string[]).includes(raw) ? (raw as T) : null),
    serialize: (value) => value,
  }
}

export const boolParam: ParamCodec<boolean> = {
  parse: (raw) => raw === '1',
  serialize: (value) => (value ? '1' : null),
}

type Schema = Record<string, ParamCodec<unknown>>
type Values<S extends Schema> = { [K in keyof S]: S[K] extends ParamCodec<infer V> ? V : never }

export interface SetParamsOptions {
  /** Replace the current history entry instead of pushing a new one —
   * used for high-frequency selection (worker) and for writing defaults. */
  replace?: boolean
}

export function useStageParams<S extends Schema>(schema: S): [Values<S>, (next: Partial<Values<S>>, options?: SetParamsOptions) => void] {
  const [searchParams, setSearchParams] = useSearchParams()

  const values = useMemo(() => {
    const out: Record<string, unknown> = {}
    for (const key of Object.keys(schema)) out[key] = schema[key].parse(searchParams.get(key))
    return out as Values<S>
    // schema objects are module-level constants at every call site
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams])

  const set = useCallback(
    (next: Partial<Values<S>>, options?: SetParamsOptions) => {
      setSearchParams(
        (prev) => {
          const params = new URLSearchParams(prev)
          for (const [key, value] of Object.entries(next)) {
            const codec = schema[key]
            if (!codec) continue
            const raw = codec.serialize(value)
            if (raw === null || raw === undefined) params.delete(key)
            else params.set(key, raw)
          }
          return params
        },
        { replace: options?.replace ?? false },
      )
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [setSearchParams],
  )

  return [values, set]
}
