import { useLayoutEffect, useRef, useState } from 'react'
import { Ladder, ladderRowId } from './Ladder'
import type { LadderCandidate } from './Ladder'
import styles from './LadderPair.module.css'

interface LadderSide {
  modelId: string
  modelLabel: string
  candidates: LadderCandidate[]
}

interface LadderPairProps {
  primary: LadderSide
  secondary: LadderSide
  selectedWorkerId: string | null
  onSelectWorker: (workerId: string) => void
  scoreLabel?: string
}

interface ConnectorLine {
  x0: number
  y0: number
  x1: number
  y1: number
}

/**
 * Two Ladders side by side on desktop/tablet, a model segmented control
 * plus one visible Ladder on mobile (both stay mounted always — model
 * switching never loses the selection, since selectedWorkerId lives in
 * the parent, not in either Ladder). When a worker is selected in both,
 * a single restrained connector line links its row in one ladder to its
 * row in the other — measured from the real DOM via ResizeObserver
 * rather than assumed from a hardcoded row-height constant, so it stays
 * correct under any font-size, zoom, or content change.
 *
 * This is the shape "model intent vs. actual exposure" will reuse later:
 * two ordered lists over the same pool, one connector for the thing
 * you're inspecting.
 */
export function LadderPair({ primary, secondary, selectedWorkerId, onSelectWorker, scoreLabel }: LadderPairProps) {
  const [activeModel, setActiveModel] = useState<string>(primary.modelId)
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
      const leftRow = document.getElementById(ladderRowId(primary.modelId, selectedWorkerId))
      const rightRow = document.getElementById(ladderRowId(secondary.modelId, selectedWorkerId))
      if (!leftRow || !rightRow) {
        setLine(null)
        return
      }
      const containerRect = containerEl.getBoundingClientRect()
      const leftRect = leftRow.getBoundingClientRect()
      const rightRect = rightRow.getBoundingClientRect()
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
  }, [selectedWorkerId, primary.modelId, secondary.modelId, primary.candidates, secondary.candidates])

  return (
    <div className={styles.wrap}>
      <div className={styles.tabs} role="tablist" aria-label="Model">
        {[primary, secondary].map((side) => (
          <button
            key={side.modelId}
            type="button"
            role="tab"
            id={`model-tab-${side.modelId}`}
            aria-selected={activeModel === side.modelId}
            aria-controls={`model-panel-${side.modelId}`}
            className={styles.tab}
            data-active={activeModel === side.modelId}
            onClick={() => setActiveModel(side.modelId)}
          >
            {side.modelLabel}
          </button>
        ))}
      </div>

      <div className={styles.pair} data-active-model={activeModel} ref={containerRef}>
        <div
          className={styles.slot}
          data-hidden={activeModel !== primary.modelId}
          role="tabpanel"
          id={`model-panel-${primary.modelId}`}
          aria-labelledby={`model-tab-${primary.modelId}`}
        >
          <Ladder
            modelId={primary.modelId}
            modelLabel={primary.modelLabel}
            candidates={primary.candidates}
            selectedWorkerId={selectedWorkerId}
            onSelectWorker={onSelectWorker}
            scoreLabel={scoreLabel}
          />
        </div>

        <svg className={styles.connector} aria-hidden="true">
          {line ? (
            <line key={selectedWorkerId} x1={line.x0} y1={line.y0} x2={line.x1} y2={line.y1} className={styles.connectorLine} />
          ) : null}
        </svg>

        <div
          className={styles.slot}
          data-hidden={activeModel !== secondary.modelId}
          role="tabpanel"
          id={`model-panel-${secondary.modelId}`}
          aria-labelledby={`model-tab-${secondary.modelId}`}
        >
          <Ladder
            modelId={secondary.modelId}
            modelLabel={secondary.modelLabel}
            candidates={secondary.candidates}
            selectedWorkerId={selectedWorkerId}
            onSelectWorker={onSelectWorker}
            scoreLabel={scoreLabel}
          />
        </div>
      </div>
    </div>
  )
}
