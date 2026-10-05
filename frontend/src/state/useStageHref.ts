import { useCallback } from 'react'
import type { StageInfo } from '../lib/types'
import { useStageContext } from './StageContext'
import { stageHref } from './stageHref'

/** Link builder for rail / top bar / stepper links. */
export function useStageHref(): (stage: StageInfo) => string {
  const { lastSeen, task } = useStageContext()
  return useCallback((stage: StageInfo) => stageHref(stage, lastSeen[stage.id], task), [lastSeen, task])
}
