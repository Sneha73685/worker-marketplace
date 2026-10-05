import { useLayoutEffect, useRef, useState } from 'react'
import type { ComponentProps } from 'react'
import { useMediaQuery } from '../lib/hooks/useMediaQuery'
import { RankLadder } from './RankLadder'
import { ladderRowDomId } from './helpers'
import { Tabs, TabPanel } from '../ui/Tabs'
import styles from './LadderPair.module.css'

type LadderSpec = Omit<ComponentProps<typeof RankLadder>, 'selectedWorkerId' | 'onSelect'>

interface LadderPairProps {
  idBase: string
  left: LadderSpec
  right: LadderSpec
  selectedWorkerId: string | null
  onSelect: (workerId: string | null) => void
}

interface Line {
  x0: number
  y0: number
  x1: number
  y1: number
}

/**
 * Two rankings of the same pool, side by side, with one measured connector
 * linking the selected worker's two rows (ResizeObserver on the real DOM —
 * correct under any zoom or font size). Under 600px the pair becomes APG
 * tabs showing one ladder at a time; the selection is owned by the parent,
 * so switching never loses it.
 */
export function LadderPair({ idBase, left, right, selectedWorkerId, onSelect }: LadderPairProps) {
  const [active, setActive] = useState<'left' | 'right'>('left')
  const containerRef = useRef<HTMLDivElement>(null)
  const [line, setLine] = useState<Line | null>(null)

  useLayoutEffect(() => {
    const container = containerRef.current
    if (!container || !selectedWorkerId) {
      setLine(null)
      return
    }
    const measure = () => {
      const l = document.getElementById(ladderRowDomId(left.ladderId, selectedWorkerId))
      const r = document.getElementById(ladderRowDomId(right.ladderId, selectedWorkerId))
      if (!l || !r || !l.offsetParent || !r.offsetParent) {
        setLine(null)
        return
      }
      const c = container.getBoundingClientRect()
      const a = l.getBoundingClientRect()
      const b = r.getBoundingClientRect()
      setLine({ x0: a.right - c.left, y0: a.top + a.height / 2 - c.top, x1: b.left - c.left, y1: b.top + b.height / 2 - c.top })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(container)
    return () => observer.disconnect()
  }, [selectedWorkerId, left.ladderId, right.ladderId, left.rows, right.rows])

  const asTabs = useMediaQuery('(max-width: 599px)')

  const leftLadder = <RankLadder {...left} selectedWorkerId={selectedWorkerId} onSelect={onSelect} />
  const rightLadder = <RankLadder {...right} selectedWorkerId={selectedWorkerId} onSelect={onSelect} />

  if (asTabs) {
    return (
      <div className={styles.wrap}>
        <Tabs
          idBase={idBase}
          label="Ranking shown"
          tabs={[
            { value: 'left', label: left.modelLabel },
            { value: 'right', label: right.modelLabel },
          ]}
          value={active}
          onChange={setActive}
        />
        <TabPanel idBase={idBase} value="left" active={active === 'left'}>
          {leftLadder}
        </TabPanel>
        <TabPanel idBase={idBase} value="right" active={active === 'right'}>
          {rightLadder}
        </TabPanel>
      </div>
    )
  }

  return (
    <div className={styles.pair} ref={containerRef}>
      <div className={styles.slot}>{leftLadder}</div>
      <svg className={styles.connector} aria-hidden="true">
        {line ? (
          <line key={selectedWorkerId} x1={line.x0} y1={line.y0} x2={line.x1} y2={line.y1} className={styles.line} pathLength={1} />
        ) : null}
      </svg>
      <div className={styles.slot}>{rightLadder}</div>
    </div>
  )
}
