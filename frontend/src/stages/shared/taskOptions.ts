import { categoryLabel, zoneName } from '../../lib/derive'
import { splitLabel } from '../../lib/format'
import type { Category, LiveTask, RankingTaskSummary, Zone } from '../../lib/types'
import type { PickerOption } from '../../ui/EntityPicker'

export function taskMeta(t: { declaredCategory: string | null; zoneId: string; urgency: string }, zones: Zone[], categories: Category[]): string {
  return `${categoryLabel(categories, t.declaredCategory) ?? 'no declared category'} · ${zoneName(zones, t.zoneId)} · ${t.urgency}`
}

export function liveTaskOption(t: LiveTask, zones: Zone[], categories: Category[]): PickerOption {
  return {
    id: t.taskId,
    label: t.taskId,
    meta: `${taskMeta(t, zones, categories)} · ${splitLabel(t.split)}`,
    aside: t.candidatePoolSize === 0 ? 'empty pool' : `${t.candidatePoolSize} candidates`,
    keywords: `${t.declaredCategory ?? ''} ${t.zoneId} ${t.split ?? ''}`,
  }
}

export function fixtureTaskOption(t: RankingTaskSummary, zones: Zone[], categories: Category[]): PickerOption {
  return {
    id: t.taskId,
    label: t.taskId,
    meta: taskMeta(t, zones, categories),
    aside: `${t.candidateCount} candidates`,
    keywords: `${t.declaredCategory ?? ''} ${t.zoneId}`,
  }
}
