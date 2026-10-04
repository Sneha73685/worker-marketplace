import type { TaskComparisonRow, SnipsTaskComparisonRow } from '../../lib/types'
import styles from './TaskComparisonTable.module.css'

type TaskComparisonTableProps =
  | { estimator: 'ips' | 'dr'; rows: TaskComparisonRow[]; policyALabel: string; policyBLabel: string }
  | { estimator: 'snips'; rows: SnipsTaskComparisonRow[]; policyALabel: string; policyBLabel: string }

function fmt(v: number | null): string {
  return v === null ? '—' : v.toFixed(3)
}

function exclusionReason(row: TaskComparisonRow, policyALabel: string, policyBLabel: string): string {
  const sides: string[] = []
  if (row.aRewardUndefined) sides.push(`Policy A (${policyALabel})`)
  if (row.bRewardUndefined) sides.push(`Policy B (${policyBLabel})`)
  if (sides.length === 0) return 'undefined contribution on at least one side'
  return `undefined contribution for ${sides.join(' and ')} — reward undefined for a supported target`
}

/**
 * The task-level detail behind the aggregate Δ — TASK / A CONTRIBUTION /
 * B CONTRIBUTION / DIFFERENCE / STATE for IPS and DR (a paired scalar
 * comparison); TASK / A NUMERATOR / A WEIGHT / B NUMERATOR / B WEIGHT /
 * STATE for SNIPS, whose per-task unit is a (numerator, weight) pair, not
 * a scalar contribution (evaluation/significance.py module docstring
 * section 4 — SNIPS's aggregate is ratio-of-sums, never a mean of
 * per-task ratios, so no "per-task SNIPS value" column is shown here).
 * Excluded rows never render as a zero difference — they render "—" plus
 * an explicit reason, and are visually and semantically distinct
 * (data-state="excluded") from a genuine zero-contribution task.
 */
export function TaskComparisonTable(props: TaskComparisonTableProps) {
  const { estimator, policyALabel, policyBLabel } = props

  if (estimator === 'snips') {
    const rows = props.rows
    return (
      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">Task</th>
              <th scope="col" className={styles.num}>
                A numerator
              </th>
              <th scope="col" className={styles.num}>
                A weight
              </th>
              <th scope="col" className={styles.num}>
                B numerator
              </th>
              <th scope="col" className={styles.num}>
                B weight
              </th>
              <th scope="col">State</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr
                key={r.taskId}
                aria-label={
                  r.included
                    ? `Task ${r.taskId}. Policy A numerator ${fmt(r.aNumerator)}, weight ${fmt(r.aWeight)}. Policy B numerator ${fmt(r.bNumerator)}, weight ${fmt(r.bWeight)}. Included.`
                    : `Task ${r.taskId}. Excluded from paired comparison because no identifiable target action existed on at least one side.`
                }
              >
                <td className="mono">{r.taskId}</td>
                <td className={`${styles.num} mono tabular-nums`}>{fmt(r.aNumerator)}</td>
                <td className={`${styles.num} mono tabular-nums`}>{fmt(r.aWeight)}</td>
                <td className={`${styles.num} mono tabular-nums`}>{fmt(r.bNumerator)}</td>
                <td className={`${styles.num} mono tabular-nums`}>{fmt(r.bWeight)}</td>
                <td>
                  <span className={styles.stateTag} data-state={r.included ? 'included' : 'excluded'}>
                    {r.included ? 'Included' : 'Excluded'}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className={styles.footnote}>
          SNIPS's aggregate Δ is (ΣA numerator / ΣA weight) − (ΣB numerator / ΣB weight) over all included tasks — never a mean of
          per-task ratios, so no per-task SNIPS "value" column is shown here.
        </p>
      </div>
    )
  }

  const rows = props.rows
  return (
    <div className={styles.tableWrap}>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col">Task</th>
            <th scope="col" className={styles.num}>
              A contribution
            </th>
            <th scope="col" className={styles.num}>
              B contribution
            </th>
            <th scope="col" className={styles.num}>
              Difference
            </th>
            <th scope="col">State</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.taskId}
              aria-label={
                r.included
                  ? `Task ${r.taskId}. Policy A contribution ${fmt(r.aContribution)}. Policy B contribution ${fmt(r.bContribution)}. Difference ${fmt(r.difference)}. Included.`
                  : `Task ${r.taskId}. Excluded from paired comparison because ${exclusionReason(r, policyALabel, policyBLabel)}.`
              }
            >
              <td className="mono">{r.taskId}</td>
              <td className={`${styles.num} mono tabular-nums`}>{fmt(r.aContribution)}</td>
              <td className={`${styles.num} mono tabular-nums`}>{fmt(r.bContribution)}</td>
              <td className={`${styles.num} mono tabular-nums`}>{fmt(r.difference)}</td>
              <td>
                <span className={styles.stateTag} data-state={r.included ? 'included' : 'excluded'}>
                  {r.included ? 'Included' : 'Excluded'}
                </span>
                {!r.included ? <span className={styles.reason}>{exclusionReason(r, policyALabel, policyBLabel)}</span> : null}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
