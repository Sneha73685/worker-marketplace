import { Fragment, useLayoutEffect, useRef, useState } from 'react'
import type { ExposureCandidate, ExposureState } from '../../lib/types'
import { EXPOSURE_STATE_LABEL, exposureState } from '../../lib/api'
import styles from './ExposureLadder.module.css'

interface ExposureLadderProps {
  /** Every candidate in the pool, any order — sorted internally by model rank. */
  candidates: ExposureCandidate[]
  topN: number
  modelLabel: string
  policyId: string
  selectedWorkerId: string | null
  onSelectWorker: (workerId: string) => void
}

function modelRowId(workerId: string): string {
  return `exposure-model-row-${workerId}`
}

function actualRowId(workerId: string): string {
  return `exposure-actual-row-${workerId}`
}

export function pad(n: number): string {
  return String(n).padStart(2, '0')
}

function describe(candidate: ExposureCandidate): string {
  const modelPart = `model rank ${candidate.modelRank}, ${candidate.modelShown ? 'model shown' : 'not model shown'}`
  const exposurePart = candidate.exposed ? `exposure rank ${candidate.exposureRank}, exposed` : 'not exposed'
  return `Worker ${candidate.workerId}, ${modelPart}, ${exposurePart}, ${EXPOSURE_STATE_LABEL[exposureState(candidate)].toLowerCase()}.`
}

/** The marker's shape carries the four-way partition, not its color alone:
 * filled disc (aligned), hollow ring (model wanted, wasn't shown), a
 * heavier double-ring (shown outside model intent — the "especially
 * important" case), a faint dot (neither). Aligned state uses signal;
 * both divergence states use bias; neither uses structural — never green/red. */
export function ExposureMarker({ state }: { state: ExposureState }) {
  return (
    <svg className={styles.marker} data-state={state} viewBox="0 0 12 12" width="12" height="12" aria-hidden="true">
      {state === 'model_shown_and_exposed' ? <circle cx="6" cy="6" r="3.6" /> : null}
      {state === 'model_shown_not_exposed' ? <circle cx="6" cy="6" r="3.2" fill="none" strokeWidth="1.4" /> : null}
      {state === 'exposed_outside_model_shown' ? (
        <>
          <circle cx="6" cy="6" r="4.6" fill="none" strokeWidth="1.3" />
          <circle cx="6" cy="6" r="1.9" />
        </>
      ) : null}
      {state === 'neither' ? <circle cx="6" cy="6" r="1.6" /> : null}
    </svg>
  )
}

interface ConnectorLine {
  x0: number
  y0: number
  x1: number
  y1: number
}

/**
 * The evolution of Ranking Lab's ladder: not two peer models, but a
 * model's full ranking against what the epsilon-mixture policy actually
 * exposed. Left column holds every candidate at its real model rank, with
 * a structural boundary after the model's top-N; right column holds only
 * exposure's own ordering (exposure_rank, never inferred). A candidate's
 * marker is identical wherever it appears — the same four-way state, seen
 * from two angles.
 */
export function ExposureLadder({ candidates, topN, modelLabel, policyId, selectedWorkerId, onSelectWorker }: ExposureLadderProps) {
  const modelRows = [...candidates].sort((a, b) => a.modelRank - b.modelRank)
  const exposureRows = candidates
    .filter((c) => c.exposed && c.exposureRank !== null)
    .sort((a, b) => (a.exposureRank as number) - (b.exposureRank as number))

  const containerRef = useRef<HTMLDivElement>(null)
  const [line, setLine] = useState<ConnectorLine | null>(null)

  useLayoutEffect(() => {
    const container = containerRef.current
    if (!container || !selectedWorkerId) {
      setLine(null)
      return
    }
    const measure = () => {
      const containerEl = containerRef.current
      if (!containerEl || !selectedWorkerId) return
      const left = document.getElementById(modelRowId(selectedWorkerId))
      const right = document.getElementById(actualRowId(selectedWorkerId))
      if (!left || !right) {
        setLine(null)
        return
      }
      const containerRect = containerEl.getBoundingClientRect()
      const leftRect = left.getBoundingClientRect()
      const rightRect = right.getBoundingClientRect()
      setLine({
        x0: leftRect.right - containerRect.left,
        y0: leftRect.top + leftRect.height / 2 - containerRect.top,
        x1: rightRect.left - containerRect.left,
        y1: rightRect.top + rightRect.height / 2 - containerRect.top,
      })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(container)
    window.addEventListener('resize', measure)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [selectedWorkerId, candidates])

  return (
    <div className={styles.wrap}>
      <div className={styles.pair} ref={containerRef}>
        <div className={styles.column}>
          <div className={styles.header}>
            <span className={styles.columnLabel}>Model ranking</span>
            <span className={styles.columnSub}>{modelLabel}</span>
          </div>
          <ol className={styles.rows}>
            {modelRows.map((candidate, i) => {
              const state = exposureState(candidate)
              const selected = candidate.workerId === selectedWorkerId
              const showBoundary = i === topN && topN < modelRows.length
              return (
                <Fragment key={candidate.workerId}>
                  {showBoundary ? (
                    <li className={styles.boundary} aria-hidden="true">
                      <span>Model shown — top {topN}</span>
                    </li>
                  ) : null}
                  <li>
                    <button
                      type="button"
                      id={modelRowId(candidate.workerId)}
                      className={styles.row}
                      data-selected={selected}
                      onClick={() => onSelectWorker(candidate.workerId)}
                      aria-pressed={selected}
                      aria-label={describe(candidate)}
                    >
                      <ExposureMarker state={state} />
                      <span className="mono tabular-nums">{pad(candidate.modelRank)}</span>
                      <span className="mono">{candidate.workerId}</span>
                      {candidate.exposed ? (
                        <span className={styles.crossRef}>exposed · rank {pad(candidate.exposureRank as number)}</span>
                      ) : (
                        <span className={styles.crossRefMuted}>not exposed</span>
                      )}
                    </button>
                  </li>
                </Fragment>
              )
            })}
          </ol>
        </div>

        <svg className={styles.connector} aria-hidden="true">
          {line ? (
            <line key={selectedWorkerId} x1={line.x0} y1={line.y0} x2={line.x1} y2={line.y1} className={styles.connectorLine} />
          ) : null}
        </svg>

        <div className={styles.column}>
          <div className={styles.header}>
            <span className={styles.columnLabel}>Actual exposure</span>
            <span className={styles.columnSub}>{policyId}</span>
          </div>
          {exposureRows.length ? (
            <ol className={styles.rows}>
              {exposureRows.map((candidate) => {
                const state = exposureState(candidate)
                const selected = candidate.workerId === selectedWorkerId
                return (
                  <li key={candidate.workerId}>
                    <button
                      type="button"
                      id={actualRowId(candidate.workerId)}
                      className={styles.row}
                      data-selected={selected}
                      onClick={() => onSelectWorker(candidate.workerId)}
                      aria-pressed={selected}
                      aria-label={describe(candidate)}
                    >
                      <ExposureMarker state={state} />
                      <span className="mono tabular-nums">{pad(candidate.exposureRank as number)}</span>
                      <span className="mono">{candidate.workerId}</span>
                      <span className={styles.propensity}>π = {(candidate.propensity as number).toFixed(3)}</span>
                    </button>
                  </li>
                )
              })}
            </ol>
          ) : (
            <p className={styles.empty}>No candidates were exposed for this task.</p>
          )}
        </div>
      </div>

      <p className={styles.legend}>
        <span className={styles.legendItem}>
          <ExposureMarker state="model_shown_and_exposed" /> model-shown, exposed
        </span>
        <span className={styles.legendItem}>
          <ExposureMarker state="model_shown_not_exposed" /> model-shown, not exposed
        </span>
        <span className={styles.legendItem}>
          <ExposureMarker state="exposed_outside_model_shown" /> exposed outside model-shown
        </span>
        <span className={styles.legendItem}>
          <ExposureMarker state="neither" /> neither
        </span>
      </p>
    </div>
  )
}
