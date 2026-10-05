import { useLayoutEffect, useRef, useState } from 'react'
import { SelectableList } from '../ui/SelectableList'
import { EXPOSURE_STATE_LABEL, exposureState } from '../lib/api'
import { pad } from '../lib/format'
import type { ExposureCandidate } from '../lib/types'
import { ExposureLegend, ExposureMarker } from './ExposureMarker'
import styles from './ExposureLadder.module.css'

interface ExposureLadderProps {
  candidates: ExposureCandidate[]
  topN: number
  modelLabel: string
  policyId: string
  selectedWorkerId: string | null
  onSelect: (workerId: string | null) => void
}

const modelRowId = (w: string) => `exp-model-${w}`
const actualRowId = (w: string) => `exp-actual-${w}`

function describe(c: ExposureCandidate): string {
  return `${c.workerId}, model rank ${c.modelRank}${c.modelShown ? ' (model-shown)' : ''}, ${c.exposed ? `exposed at rank ${c.exposureRank}` : 'not exposed'}; ${EXPOSURE_STATE_LABEL[exposureState(c)].toLowerCase()}`
}

/**
 * A model's full ranking (left, with its top-N boundary) beside what the
 * baseline_v1 logging policy actually exposed (right — exposure_rank order,
 * never inferred from the model). The same four-way marker appears on both
 * sides; a measured connector links the selected worker's two rows. The
 * legend is persistent, above both columns.
 */
export function ExposureLadder({ candidates, topN, modelLabel, policyId, selectedWorkerId, onSelect }: ExposureLadderProps) {
  const modelRows = [...candidates].sort((a, b) => a.modelRank - b.modelRank)
  const exposureRows = candidates.filter((c) => c.exposed && c.exposureRank !== null).sort((a, b) => (a.exposureRank as number) - (b.exposureRank as number))
  const ref = useRef<HTMLDivElement>(null)
  const [line, setLine] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null)

  useLayoutEffect(() => {
    const container = ref.current
    if (!container || !selectedWorkerId) {
      setLine(null)
      return
    }
    const measure = () => {
      const l = document.getElementById(modelRowId(selectedWorkerId))
      const r = document.getElementById(actualRowId(selectedWorkerId))
      if (!l || !r) {
        setLine(null)
        return
      }
      const c = container.getBoundingClientRect()
      const a = l.getBoundingClientRect()
      const b = r.getBoundingClientRect()
      if (b.left <= a.right) {
        setLine(null) // stacked columns: no meaningful connector
        return
      }
      setLine({ x0: a.right - c.left, y0: a.top + a.height / 2 - c.top, x1: b.left - c.left, y1: b.top + b.height / 2 - c.top })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(container)
    return () => observer.disconnect()
  }, [selectedWorkerId, candidates])

  return (
    <div className={styles.wrap}>
      <ExposureLegend labels={EXPOSURE_STATE_LABEL} />
      <div className={styles.pair} ref={ref}>
        <div className={styles.column}>
          <div className={styles.header}>
            <span className={styles.title}>Model ranking</span>
            <span className={styles.sub}>{modelLabel}</span>
          </div>
          <SelectableList
            label={`Model ranking, ${modelLabel}`}
            items={modelRows}
            getId={(c) => c.workerId}
            getDomId={(c) => modelRowId(c.workerId)}
            selectedId={selectedWorkerId}
            onSelect={onSelect}
            getItemLabel={describe}
            renderBefore={(_c, i) =>
              i === topN && topN < modelRows.length ? (
                <div className={styles.boundary} aria-hidden="true">
                  <span>model-shown · top {topN}</span>
                </div>
              ) : null
            }
            renderItem={(c) => (
              <span className={styles.row}>
                <ExposureMarker state={exposureState(c)} />
                <span className={styles.rank}>{pad(c.modelRank)}</span>
                <span className={styles.worker}>{c.workerId}</span>
                <span className={styles.aside}>{c.exposed ? `exposed · ${pad(c.exposureRank)}` : 'not exposed'}</span>
              </span>
            )}
          />
        </div>
        <svg className={styles.connector} aria-hidden="true">
          {line ? <line key={selectedWorkerId} x1={line.x0} y1={line.y0} x2={line.x1} y2={line.y1} className={styles.line} pathLength={1} /> : null}
        </svg>
        <div className={styles.column}>
          <div className={styles.header}>
            <span className={styles.title}>Actual exposure</span>
            <span className={styles.sub}>{policyId} · logged order</span>
          </div>
          {exposureRows.length ? (
            <SelectableList
              label={`Actual exposure order, ${policyId}`}
              items={exposureRows}
              getId={(c) => c.workerId}
              getDomId={(c) => actualRowId(c.workerId)}
              selectedId={selectedWorkerId}
              onSelect={onSelect}
              getItemLabel={describe}
              renderItem={(c) => (
                <span className={styles.row}>
                  <ExposureMarker state={exposureState(c)} />
                  <span className={styles.rank}>{pad(c.exposureRank)}</span>
                  <span className={styles.worker}>{c.workerId}</span>
                  <span className={styles.aside}>
                    π = <span className={styles.prop}>{(c.propensity as number).toFixed(3)}</span>
                  </span>
                </span>
              )}
            />
          ) : (
            <p className={styles.empty}>No candidates were exposed for this task.</p>
          )}
        </div>
      </div>
    </div>
  )
}
