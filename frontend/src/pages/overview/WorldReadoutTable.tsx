import type { Category, Task, Zone } from '../../lib/types'
import styles from './WorldReadoutTable.module.css'

interface WorldReadoutTableProps {
  tasks: Task[]
  zones: Zone[]
  categories: Category[]
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleString('en-IN', {
    day: '2-digit',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function WorldReadoutTable({ tasks, zones, categories }: WorldReadoutTableProps) {
  const zoneName = (zoneId: string) => zones.find((z) => z.zoneId === zoneId)?.name ?? zoneId
  const categoryLabel = (categoryId: string | null) =>
    categories.find((c) => c.categoryId === categoryId)?.label ?? null

  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <caption className="visually-hidden">
          Sample of recent tasks from the mock world, with zone and candidate pool size
        </caption>
        <thead>
          <tr>
            <th scope="col">Task</th>
            <th scope="col">Category</th>
            <th scope="col">Zone</th>
            <th scope="col">Urgency</th>
            <th scope="col" className={styles.numCell}>
              |W(q)|
            </th>
            <th scope="col">Posted</th>
          </tr>
        </thead>
        <tbody>
          {tasks.map((task) => {
            const label = categoryLabel(task.declaredCategory)
            return (
              <tr key={task.taskId}>
                <td className="mono tabular-nums">{task.taskId}</td>
                <td className={label ? undefined : styles.mutedCell}>
                  {label ?? 'declared_category = null'}
                </td>
                <td>{zoneName(task.zoneId)}</td>
                <td>{task.urgency}</td>
                <td className={`${styles.numCell} mono tabular-nums`}>{task.candidatePoolSize}</td>
                <td className="mono tabular-nums">{formatDate(task.postedAt)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
