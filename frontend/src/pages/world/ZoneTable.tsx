import type { Worker, Zone } from '../../lib/types'
import styles from './ZoneTable.module.css'

interface ZoneTableProps {
  zones: Zone[]
  sampleWorkers: Worker[]
}

const DENSITY_LABEL: Record<Zone['densityTier'], string> = { high: 'High', medium: 'Medium', low: 'Low' }

/**
 * Zone composition as a plain reference table — never a map. The backend
 * places zones by hand-picked centroid + haversine distance
 * (simulator/candidate_filter.py), not a real geographic simulation, so a
 * literal map here would claim more geographic fidelity than the model
 * actually has (canonical-architecture.md's own framing, "Rejected
 * dominant direction: literal GIS/map metaphors").
 */
export function ZoneTable({ zones, sampleWorkers }: ZoneTableProps) {
  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <caption className="visually-hidden">Zone composition — density tier and worker-sample count per zone</caption>
        <thead>
          <tr>
            <th scope="col">Zone</th>
            <th scope="col">Zone ID</th>
            <th scope="col">Density tier</th>
            <th scope="col" className={styles.numCell}>
              Sample workers
            </th>
          </tr>
        </thead>
        <tbody>
          {zones.map((zone) => (
            <tr key={zone.zoneId}>
              <td>{zone.name}</td>
              <td className="mono">{zone.zoneId}</td>
              <td>{DENSITY_LABEL[zone.densityTier]}</td>
              <td className={`${styles.numCell} mono tabular-nums`}>
                {sampleWorkers.filter((w) => w.zoneId === zone.zoneId).length}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
