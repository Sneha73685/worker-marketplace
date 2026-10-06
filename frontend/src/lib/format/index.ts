/** Shared number/ID formatting — one implementation per convention. */

export function pad(n: number | null | undefined, width = 2): string {
  return n === null || n === undefined ? '—' : String(n).padStart(width, '0')
}

export function fixed(value: number | null | undefined, digits = 3): string {
  return value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(digits)
}

export function signed(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)}`
}

export function pct(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined || !Number.isFinite(value) ? '—' : `${(value * 100).toFixed(digits)}%`
}

export function rupees(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value) ? 'not declared' : `₹${Math.round(value).toLocaleString('en-IN')}`
}

export function shortDate(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' })
}

export function dateTime(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleString('en-IN', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
}

/** A task's split as a reader-facing word (train / validation / test). */
export function splitLabel(split: 'train' | 'val' | 'test' | null | undefined): string {
  return split === 'val' ? 'validation' : (split ?? 'unknown split')
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`
}

/** First 8 characters of a content hash, for compact display (full value kept in titles/KeyValueLists). */
export function shortHash(hash: string): string {
  return hash.slice(0, 8)
}
