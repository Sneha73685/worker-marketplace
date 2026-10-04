import { MockBadge } from '../mock-badge/MockBadge'
import type { WorldProvenance } from '../../lib/types'
import styles from './ProvenanceBar.module.css'

interface ProvenanceBarProps {
  provenance: WorldProvenance
}

/**
 * Persistent, quiet strip of run identity: which world, seed, policy,
 * and split the data on screen came from. This is a first-class concept
 * in the research console, not an afterthought — every data view should
 * be traceable back to exactly what produced it. Today every field is a
 * mock placeholder and is labeled as such.
 */
export function ProvenanceBar({ provenance }: ProvenanceBarProps) {
  const fields: Array<{ label: string; value: string }> = [
    { label: 'World', value: provenance.worldId },
    { label: 'Seed', value: String(provenance.worldSeed) },
    { label: 'Policy', value: provenance.policyId },
    { label: 'Split', value: provenance.split },
    { label: 'Data', value: provenance.dataSource },
    { label: 'Status', value: provenance.status },
  ]

  return (
    <div className={styles.bar} role="group" aria-label="World provenance">
      {fields.map((field) => (
        <span className={styles.field} key={field.label}>
          <span className={styles.label}>{field.label}</span>
          <span className={`${styles.value} mono tabular-nums`}>{field.value}</span>
        </span>
      ))}
      <span className={styles.spacer} />
      <MockBadge />
    </div>
  )
}
