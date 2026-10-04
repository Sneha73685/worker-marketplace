import type { Category, Worker, Zone } from '../../lib/types'
import styles from './WorkerSampleTable.module.css'

interface WorkerSampleTableProps {
  workers: Worker[]
  zones: Zone[]
  categories: Category[]
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' })
}

/**
 * Every field here is directly observable/declared (canonical-
 * architecture.md's OBSERVABLE table shape) — never a hidden
 * true_competence/true_reliability value. This is the same ten-worker
 * sample Overview's own summary counts (48 workers) describe the notional
 * population around; the sample itself, not a claim that these ten are
 * representative of all 48.
 */
export function WorkerSampleTable({ workers, zones, categories }: WorkerSampleTableProps) {
  const zoneName = (zoneId: string) => zones.find((z) => z.zoneId === zoneId)?.name ?? zoneId
  const categoryLabel = (categoryId: string) => categories.find((c) => c.categoryId === categoryId)?.label ?? categoryId

  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <caption className="visually-hidden">Worker sample — declared attributes for ten workers from the mock population</caption>
        <thead>
          <tr>
            <th scope="col">Worker</th>
            <th scope="col">Zone</th>
            <th scope="col">Category</th>
            <th scope="col" className={styles.numCell}>
              Experience
            </th>
            <th scope="col" className={styles.numCell}>
              Declared price
            </th>
            <th scope="col">Verified</th>
            <th scope="col">Joined</th>
          </tr>
        </thead>
        <tbody>
          {workers.map((worker) => (
            <tr key={worker.workerId}>
              <td className="mono tabular-nums">{worker.workerId}</td>
              <td>{zoneName(worker.zoneId)}</td>
              <td>{categoryLabel(worker.declaredCategory)}</td>
              <td className={`${styles.numCell} mono tabular-nums`}>{worker.yearsExperience}y</td>
              <td className={`${styles.numCell} mono tabular-nums`}>₹{worker.declaredPrice}</td>
              <td>{worker.verificationFlag ? 'Yes' : 'No'}</td>
              <td className="mono tabular-nums">{formatDate(worker.joinedAt)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
