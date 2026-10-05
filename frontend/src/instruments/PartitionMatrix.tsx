import type { ExposureCounts } from '../lib/types'
import { ExposureMarker } from './ExposureMarker'
import { ScrollArea } from '../ui/ScrollArea'
import styles from './PartitionMatrix.module.css'

/**
 * The shown × exposed partition (evaluation/exposure_metrics.py) as the
 * 2×2 contingency table it is — replacing a wall of separate readouts.
 * A real <table>: row = model-shown, column = exposed, with margins.
 */
export function PartitionMatrix({ counts, topN, scopeLabel }: { counts: ExposureCounts; topN: number; scopeLabel: string }) {
  const neither = counts.candidateCount - counts.modelShownAndExposedCount - counts.modelShownButUnexposedCount - counts.exposedButNotModelShownCount
  const pct = (n: number) => (counts.candidateCount ? `${((n / counts.candidateCount) * 100).toFixed(0)}%` : '—')
  return (
    <ScrollArea label="Partition matrix" className={styles.wrap}>
      <table className={styles.table}>
        <caption className={styles.caption}>
          {scopeLabel}: {counts.candidateCount} candidates. Model-shown = inside the model’s top {topN}.
        </caption>
        <thead>
          <tr>
            <td className={styles.corner} />
            <th scope="col">Exposed</th>
            <th scope="col">Not exposed</th>
            <th scope="col" className={styles.margin}>
              Total
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Model-shown</th>
            <td className={styles.cell} data-state="model_shown_and_exposed">
              <ExposureMarker state="model_shown_and_exposed" />
              <span className={styles.n}>{counts.modelShownAndExposedCount}</span>
              <span className={styles.p}>{pct(counts.modelShownAndExposedCount)}</span>
            </td>
            <td className={styles.cell} data-state="model_shown_not_exposed">
              <ExposureMarker state="model_shown_not_exposed" />
              <span className={styles.n}>{counts.modelShownButUnexposedCount}</span>
              <span className={styles.p}>{pct(counts.modelShownButUnexposedCount)}</span>
            </td>
            <td className={styles.margin}>{counts.modelShownCount}</td>
          </tr>
          <tr>
            <th scope="row">Not model-shown</th>
            <td className={styles.cell} data-state="exposed_outside_model_shown">
              <ExposureMarker state="exposed_outside_model_shown" />
              <span className={styles.n}>{counts.exposedButNotModelShownCount}</span>
              <span className={styles.p}>{pct(counts.exposedButNotModelShownCount)}</span>
            </td>
            <td className={styles.cell} data-state="neither">
              <ExposureMarker state="neither" />
              <span className={styles.n}>{neither}</span>
              <span className={styles.p}>{pct(neither)}</span>
            </td>
            <td className={styles.margin}>{counts.notModelShownCount}</td>
          </tr>
        </tbody>
        <tfoot>
          <tr>
            <th scope="row" className={styles.margin}>
              Total
            </th>
            <td className={styles.margin}>{counts.exposedCount}</td>
            <td className={styles.margin}>{counts.unexposedCount}</td>
            <td className={styles.margin}>{counts.candidateCount}</td>
          </tr>
        </tfoot>
      </table>
    </ScrollArea>
  )
}
