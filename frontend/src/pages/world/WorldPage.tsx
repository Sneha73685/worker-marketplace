import { PageHeader } from '../../components/page-header/PageHeader'
import { Section } from '../../components/section/Section'
import { ReadoutStrip } from '../../components/instrument/ReadoutStrip'
import type { ReadoutField } from '../../components/instrument/ReadoutStrip'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import { ZoneTable } from './ZoneTable'
import { WorkerSampleTable } from './WorkerSampleTable'
import { getCategories, getSampleWorkers, getWorldProvenance, getWorldSummary, getZones } from '../../lib/api'
import styles from './WorldPage.module.css'

/**
 * The generated world's own record: identity, zone composition, taxonomy,
 * and a worker sample — the same world Overview's snapshot summarizes,
 * viewed here in full rather than as four aggregate counts. No map: zones
 * are hand-picked centroids compared by haversine distance
 * (simulator/candidate_filter.py), not a real geographic simulation.
 */
export function WorldPage() {
  const provenance = getWorldProvenance()
  const summary = getWorldSummary()
  const zones = getZones()
  const categories = getCategories()
  const workers = getSampleWorkers()

  const identityFields: ReadoutField[] = [
    { label: 'World', value: provenance.worldId },
    { label: 'Seed', value: String(provenance.worldSeed) },
    { label: 'Policy', value: provenance.policyId },
    { label: 'Split', value: provenance.split },
  ]

  return (
    <>
      <title>World — Worker Marketplace Research Console</title>

      <PageHeader
        title="World"
        questionLabel="Question this screen answers"
        question="What does this synthetic marketplace actually contain — zones, taxonomy, and population?"
      >
        <ReadoutStrip fields={identityFields} aria-label="World identity" />
      </PageHeader>

      <Section
        id="population"
        index="01"
        title="Population scale"
        description="Notional totals for the mock world — the fixture sample shown below is smaller than this."
      >
        <div className={styles.snapshot}>
          <MetricReadout label="Workers" value={summary.workerCount} />
          <MetricReadout label="Tasks" value={summary.taskCount} />
          <MetricReadout label="Zones" value={summary.zoneCount} />
          <MetricReadout label="Candidate pools" value={summary.avgCandidatePoolSize} detail="avg |W(q)|" />
        </div>
      </Section>

      <Section
        id="zones"
        index="02"
        title="Zone composition"
        description="Zones are hand-picked centroids compared by haversine distance, not a geocoded simulation — density tier is the only spatial signal the model actually uses."
      >
        <ZoneTable zones={zones} sampleWorkers={workers} />
      </Section>

      <Section id="taxonomy" index="03" title="Taxonomy" description="The declared task categories workers and tasks are classified into.">
        <ul className={styles.categoryList}>
          {categories.map((category) => (
            <li key={category.categoryId} className={styles.categoryItem}>
              <span className={styles.categoryLabel}>{category.label}</span>
              <span className="mono">{category.categoryId}</span>
            </li>
          ))}
        </ul>
      </Section>

      <Section
        id="worker-sample"
        index="04"
        title="Worker sample"
        description={`${workers.length} of ${summary.workerCount} workers — every field is declared/observable, never hidden competence or reliability.`}
      >
        <WorkerSampleTable workers={workers} zones={zones} categories={categories} />
      </Section>
    </>
  )
}
