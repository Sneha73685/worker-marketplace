import { Link } from 'react-router-dom'
import { PageHeader } from '../../components/page-header/PageHeader'
import { ProvenanceBar } from '../../components/provenance-bar/ProvenanceBar'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import { StructuralFlow } from '../../components/instrument/StructuralFlow'
import { StatusList } from '../../components/status-list/StatusList'
import { Section } from '../../components/section/Section'
import { ModelRosterPreview } from './ModelRosterPreview'
import { WorldReadoutTable } from './WorldReadoutTable'
import { NAV_GROUPS } from '../../app/navigation'
import {
  getCategories,
  getModelRoster,
  getPipelineStatus,
  getRecentTasks,
  getResearchFlowStages,
  getResearchFocusStatement,
  getWorldProvenance,
  getWorldSummary,
  getZones,
} from '../../lib/api'
import styles from './OverviewPage.module.css'

export function OverviewPage() {
  const provenance = getWorldProvenance()
  const summary = getWorldSummary()
  const focusStatement = getResearchFocusStatement()
  const models = getModelRoster()
  const pipelineStatus = getPipelineStatus()
  const flowStages = getResearchFlowStages()
  const zones = getZones()
  const categories = getCategories()
  const recentTasks = getRecentTasks()

  return (
    <>
      <title>Overview — Worker Marketplace Research Console</title>

      <PageHeader title="Overview" questionLabel="Question this project studies" question={focusStatement} size="lg" showMockBadge={false} />

      <ProvenanceBar provenance={provenance} />

      <Section
        id="snapshot"
        index="01"
        title="Marketplace snapshot"
        description="Scale of the mock world currently loaded. These are fixture totals, not the output of a real generation run."
      >
        <div className={styles.snapshot}>
          <MetricReadout label="Workers" value={summary.workerCount} />
          <MetricReadout label="Tasks" value={summary.taskCount} />
          <MetricReadout label="Candidate pools" value={summary.avgCandidatePoolSize} detail="avg |W(q)|" />
          <MetricReadout label="Zones" value={summary.zoneCount} />
        </div>
      </Section>

      <Section
        id="research-flow"
        index="02"
        title="Research flow"
        description="The causal structure this project studies: a ranking decision becomes exposure, exposure meets stochastic customer behavior, and behavior produces the outcome the funnel metrics measure."
      >
        <StructuralFlow stages={flowStages} />
      </Section>

      <Section
        id="model-roster"
        index="03"
        title="Model comparison"
        description="The ranking-model ladder this project evaluates, in build order."
      >
        <ModelRosterPreview models={models} />
      </Section>

      <Section
        id="world-readout"
        index="04"
        title="Recent world activity"
        description="A representative sample of tasks from the mock world, not the full population."
      >
        <WorldReadoutTable tasks={recentTasks} zones={zones} categories={categories} />
      </Section>

      <Section
        id="research-status"
        index="05"
        title="Research status"
        description="What’s actually implemented in the research pipeline right now."
      >
        <StatusList stages={pipelineStatus} />
      </Section>

      <Section
        id="explore"
        index="06"
        title="Explore the console"
        description="Every screen this project is organized around, grouped by stage in the research flow above."
      >
        <div className={styles.exploreGrid}>
          {NAV_GROUPS.map((group) => (
            <div className={styles.exploreGroup} key={group.id}>
              <span className={styles.exploreGroupLabel}>{group.label}</span>
              <ul className={styles.exploreList}>
                {group.items.map((item) => (
                  <li key={item.id}>
                    <Link to={item.to} className={styles.exploreLink}>
                      <span className={styles.exploreLinkLabel}>{item.label}</span>
                      <span className={styles.exploreLinkDetail}>{item.description}</span>
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </Section>
    </>
  )
}
