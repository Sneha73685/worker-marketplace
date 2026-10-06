import { useEffect, useMemo } from 'react'
import { loadFixtureRankingTaskList } from '../../lib/api'
import { useStageParams, optionalEnumParam, stringParam } from '../../state/useStageParams'
import { useStageContext } from '../../state/StageContext'

export type DataSourceTab = 'live' | 'fixture'

export const SOURCES = ['live', 'fixture'] as const

const PARAMS = {
  source: optionalEnumParam(SOURCES),
  task: stringParam,
  worker: stringParam,
  model: stringParam,
}

/**
 * The explicit Live / Fixture choice for Exposure and Behavior, held in the
 * `source` URL param (their `view` param is Per task / Pooled). Live is the
 * default. With no `source` in the URL, the tab follows an explicit fixture
 * choice made upstream: a URL naming a fixture task (a pre-milestone link
 * such as /exposure?task=t_05204), or — with no task in the URL — a carried
 * fixture task, which exists only after the reviewer chose a Fixture tab.
 * The inferred tab is written to the URL. A live task always opens Live.
 */
export function useSourceTab(): [DataSourceTab, (next: DataSourceTab) => void] {
  const [params, setParams] = useStageParams(PARAMS)
  const fixtureIds = useMemo(() => new Set((loadFixtureRankingTaskList().data ?? []).map((t) => t.taskId)), [])
  const carried = useStageContext()
  const inferFixture =
    !params.source &&
    (params.task !== null ? fixtureIds.has(params.task) : carried.task?.source === 'fixture' && fixtureIds.has(carried.task.taskId))
  const source: DataSourceTab = params.source ?? (inferFixture ? 'fixture' : 'live')

  useEffect(() => {
    if (inferFixture) setParams({ source: 'fixture' }, { replace: true })
  }, [inferFixture, setParams])

  return [source, (next) => setParams({ source: next, task: null, worker: null, model: null })]
}
