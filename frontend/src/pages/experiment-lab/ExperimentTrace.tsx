import { useState, type CSSProperties } from 'react'
import { SegmentedControl } from '../../components/instrument/SegmentedControl'
import type { ExperimentRun } from '../../lib/types'
import styles from './ExperimentTrace.module.css'

interface ExperimentTraceProps {
  runsBySeed: { worldSeed: number; runs: ExperimentRun[] }[]
}

type TraceMode = 'pool' | 'score'

const MODE_OPTIONS: { value: TraceMode; label: string }[] = [
  { value: 'pool', label: 'Candidate pool size' },
  { value: 'score', label: 'Mean test score' },
]

function scoreBarStyle(value: number, scoreAbsMax: number): CSSProperties {
  const heightPct = (Math.abs(value) / scoreAbsMax) * 42
  return value >= 0 ? { height: `${heightPct}%`, bottom: '50%' } : { height: `${heightPct}%`, top: '50%' }
}

/**
 * World seed → observed metric — the one comparison the real backend
 * shape actually supports (see lib/mock-data/experimentLab.ts). Candidate
 * pool size is a single, model-independent series (never split by
 * model_type, because `compute_candidate_pool` never takes a model as
 * input). Mean test score is two SEPARATE series, b0 and b1, distinguished
 * by marker shape (filled vs. hollow) rather than a second hue — this
 * console's color system has no "second model" color, and a shared bar
 * scale between b0's and b1's non-commensurable raw scores would imply a
 * comparison that does not hold.
 */
export function ExperimentTrace({ runsBySeed }: ExperimentTraceProps) {
  const [mode, setMode] = useState<TraceMode>('pool')

  const poolValues = runsBySeed.map((s) => s.runs[0].meanTestCandidatePoolSize)
  const poolMax = Math.max(...poolValues)

  const b0Values = runsBySeed.map((s) => s.runs.find((r) => r.modelType === 'b0')?.meanTestScore ?? null)
  const b1Values = runsBySeed.map((s) => s.runs.find((r) => r.modelType === 'b1')?.meanTestScore ?? null)
  const scoreValues = [...b0Values, ...b1Values].filter((v): v is number => v !== null)
  const scoreAbsMax = Math.max(...scoreValues.map(Math.abs), 0.001)

  return (
    <div className={styles.wrap}>
      <SegmentedControl ariaLabel="Trace metric" options={MODE_OPTIONS} value={mode} onChange={setMode} />

      {mode === 'pool' ? (
        <div className={styles.poolTrace}>
          {runsBySeed.map((s, i) => (
            <div key={s.worldSeed} className={styles.poolColumn}>
              <span className={`${styles.seedTick} mono`}>{s.worldSeed}</span>
              <div className={styles.poolBarTrack}>
                <span className={styles.poolBar} style={{ height: `${(poolValues[i] / poolMax) * 100}%` }} />
              </div>
              <span className={`${styles.poolValue} mono tabular-nums`}>{poolValues[i].toFixed(2)}</span>
            </div>
          ))}
        </div>
      ) : (
        <div className={styles.scoreTrace}>
          {runsBySeed.map((s, i) => (
            <div key={s.worldSeed} className={styles.scoreColumn}>
              <span className={`${styles.seedTick} mono`}>{s.worldSeed}</span>
              <div className={styles.scoreBarTrack} aria-hidden="true">
                <span className={styles.scoreZero} />
                {b0Values[i] !== null ? <span className={styles.scoreBarB0} style={scoreBarStyle(b0Values[i]!, scoreAbsMax)} /> : null}
                {b1Values[i] !== null ? <span className={styles.scoreBarB1} style={scoreBarStyle(b1Values[i]!, scoreAbsMax)} /> : null}
              </div>
              <div className={styles.scoreReadout}>
                <span className={`${styles.scoreValue} mono tabular-nums`} data-model="b0">
                  <span className={styles.markerHollow} aria-hidden="true" /> {b0Values[i]?.toFixed(3) ?? '—'}
                </span>
                <span className={`${styles.scoreValue} mono tabular-nums`} data-model="b1">
                  <span className={styles.markerFilled} aria-hidden="true" />{' '}
                  {b1Values[i] !== null ? `${b1Values[i]! >= 0 ? '+' : ''}${b1Values[i]!.toFixed(3)}` : '—'}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      <p className={styles.caption}>
        {mode === 'pool'
          ? 'Mean candidate pool size per test task — comparable across model types, since candidate-pool computation never depends on which model scores it.'
          : "Mean test-split score, B0 (hollow) vs. B1 (filled) — each model's OWN raw scale. Not comparable between models: B0 scores -distance_ratio, B1 a differently-scaled weighted sum."}
      </p>
    </div>
  )
}
