import { MOCK_CATEGORIES } from '../mock-data/taxonomy'
import { MOCK_MODELS, RANKING_MODEL_OPTIONS } from '../mock-data/models'
import { MOCK_TASKS } from '../mock-data/tasks'
import { MOCK_WORKERS } from '../mock-data/workers'
import { MOCK_ZONES } from '../mock-data/zones'
import {
  MOCK_WORLD_PROVENANCE,
  MOCK_WORLD_SUMMARY,
  PIPELINE_STATUS,
  RESEARCH_FLOW_STAGES,
  RESEARCH_FOCUS_STATEMENT,
} from '../mock-data/world'
import type {
  Category,
  ModelInfo,
  PipelineStage,
  RankingModelId,
  ResearchFlowStage,
  Task,
  Worker,
  WorldProvenance,
  Zone,
} from '../types'

/**
 * Mock-backed data seam for the Overview page. See lib/api/README.md —
 * pages must call these functions rather than importing lib/mock-data
 * directly, so a later swap to a real API only touches this file.
 */

export function getWorldProvenance(): WorldProvenance {
  return MOCK_WORLD_PROVENANCE
}

export function getWorldSummary(): {
  workerCount: number
  taskCount: number
  avgCandidatePoolSize: number
  zoneCount: number
} {
  return MOCK_WORLD_SUMMARY
}

export function getResearchFocusStatement(): string {
  return RESEARCH_FOCUS_STATEMENT
}

export function getModelRoster(): ModelInfo[] {
  return MOCK_MODELS
}

/** The shared {value, label} options every model-select control across
 * the console renders — see lib/mock-data/models.ts for why this lives
 * in one place instead of being re-typed per page. */
export function getRankingModelOptions(): { value: RankingModelId; label: string }[] {
  return RANKING_MODEL_OPTIONS
}

export function getPipelineStatus(): PipelineStage[] {
  return PIPELINE_STATUS
}

export function getResearchFlowStages(): ResearchFlowStage[] {
  return RESEARCH_FLOW_STAGES
}

export function getZones(): Zone[] {
  return MOCK_ZONES
}

export function getCategories(): Category[] {
  return MOCK_CATEGORIES
}

export function getRecentTasks(): Task[] {
  return MOCK_TASKS
}

export function getSampleWorkers(): Worker[] {
  return MOCK_WORKERS
}
