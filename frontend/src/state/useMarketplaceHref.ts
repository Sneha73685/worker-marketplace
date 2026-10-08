import { MARKETPLACE } from '../app/stages'
import { useStageContext } from './StageContext'

/** Link to the Marketplace view: it reopens on the carried LIVE task (the
 * Marketplace only ever shows live recommendations), else its own default. */
export function useMarketplaceHref(): string {
  const { task } = useStageContext()
  return task?.source === 'live' ? `${MARKETPLACE.path}?task=${encodeURIComponent(task.taskId)}` : MARKETPLACE.path
}
