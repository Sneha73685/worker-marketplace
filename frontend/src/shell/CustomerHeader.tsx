import { Link } from 'react-router-dom'
import { MARKETPLACE } from '../app/stages'
import { ThemeToggle } from './ThemeToggle'
import styles from './CustomerHeader.module.css'

/**
 * The customer-facing Marketplace's header, used in place of the research
 * rail / stage top bar on /marketplace only: the product name and the
 * theme control, nothing from the research chain. The Marketplace page
 * itself carries the one quiet "Research Workbench →" link.
 */
export function CustomerHeader() {
  return (
    <header className={styles.header}>
      <Link to={MARKETPLACE.path} className={styles.brand}>
        Worker Marketplace
      </Link>
      <div className={styles.toggle}>
        <ThemeToggle />
      </div>
    </header>
  )
}
