import { useId } from 'react'
import type { DataSourceKind } from '../lib/api'
import styles from './Provenance.module.css'

/** Chip vocabulary: the three data sources plus a neutral CONNECTING
 * state shown before a live endpoint's first response — a stage is never
 * labelled LIVE merely because it is configured for a live route. */
export type ProvenanceKind = DataSourceKind | 'connecting'

const KIND_LABEL: Record<ProvenanceKind, string> = { live: 'Live', fixture: 'Fixture', unavailable: 'Unavailable', connecting: 'Connecting' }

/**
 * The provenance glyph. Shape carries the meaning, color only reinforces:
 * LIVE = filled square · FIXTURE = hatched square · UNAVAILABLE = dashed,
 * empty square · CONNECTING = thin hollow square (neutral, pre-response).
 * Pass `label` when the glyph stands alone (it becomes the
 * accessible name); omit it when visible text sits beside the glyph.
 */
export function SourceMarker({ kind, label, size = 10 }: { kind: ProvenanceKind; label?: string; size?: number }) {
  const patternId = useId()
  return (
    <svg
      className={styles.marker}
      data-kind={kind}
      viewBox="0 0 10 10"
      width={size}
      height={size}
      role={label ? 'img' : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
    >
      {kind === 'live' ? <rect x="0.5" y="0.5" width="9" height="9" fill="currentColor" /> : null}
      {kind === 'fixture' ? (
        <>
          <defs>
            <pattern id={patternId} width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="3" stroke="currentColor" strokeWidth="1.3" />
            </pattern>
          </defs>
          <rect x="0.75" y="0.75" width="8.5" height="8.5" fill={`url(#${patternId})`} stroke="currentColor" strokeWidth="1" />
        </>
      ) : null}
      {kind === 'connecting' ? <rect x="1.5" y="1.5" width="7" height="7" fill="none" stroke="currentColor" strokeWidth="0.8" /> : null}
      {kind === 'unavailable' ? (
        <rect x="1" y="1" width="8" height="8" fill="none" stroke="currentColor" strokeWidth="1.2" strokeDasharray="2 1.5" />
      ) : null}
    </svg>
  )
}

export interface ProvenanceField {
  key: string
  value: string
  title?: string
}

interface ProvenanceChipProps {
  kind: ProvenanceKind
  /** e.g. "demo/app.py" or "lib/mock-data/exposure.ts" */
  source?: string
  fields?: ProvenanceField[]
  /** A short qualifier, e.g. "static copy of config/zones.yaml". */
  note?: string
  compact?: boolean
}

/**
 * LIVE / FIXTURE / UNAVAILABLE identity strip. Uppercase mono is used
 * here — and only here — for provenance keys (SOURCE, WORLD, SEED).
 */
export function ProvenanceChip({ kind, source, fields = [], note, compact = false }: ProvenanceChipProps) {
  return (
    <div className={styles.chip} data-kind={kind} data-compact={compact} role="group" aria-label={`Data source: ${KIND_LABEL[kind]}`}>
      <span className={styles.kind}>
        <SourceMarker kind={kind} />
        <span className="prov-key">{KIND_LABEL[kind]}</span>
      </span>
      {source ? (
        <span className={styles.field}>
          <span className={`prov-key ${styles.key}`}>Source</span>
          <span className={styles.value}>{source}</span>
        </span>
      ) : null}
      {fields.map((f) => (
        <span className={styles.field} key={f.key}>
          <span className={`prov-key ${styles.key}`}>{f.key}</span>
          <span className={styles.value} title={f.title}>
            {f.value}
          </span>
        </span>
      ))}
      {note && !compact ? <span className={styles.note}>{note}</span> : null}
    </div>
  )
}

/** The one standardized scope note for B0/B1-only fixture stages. */
export const SCOPE_NOTE_TEXT = 'Primary recommender M10HistoryLGBMRanker is not evaluated on this fixture. Comparison shown: B0 vs B1.'

export function ScopeNote() {
  return (
    <p className={styles.scope}>
      <SourceMarker kind="fixture" />
      <span>{SCOPE_NOTE_TEXT}</span>
    </p>
  )
}
