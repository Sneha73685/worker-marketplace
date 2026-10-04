import { NavLink } from 'react-router-dom'
import { useTheme } from '../../app/theme'
import { NAV_GROUPS, OVERVIEW_ITEM } from '../../app/navigation'
import styles from './NavRail.module.css'

const THEME_LABEL: Record<string, string> = {
  system: 'System',
  light: 'Light',
  dark: 'Dark',
}

/**
 * Left rail on desktop, a horizontally-scrolling strip on narrow
 * viewports (pure CSS axis flip, no JS breakpoint logic, no drawer).
 * Grouped by the causal pipeline (app/navigation.ts), not alphabetically —
 * NavLink's own aria-current="page" drives the active-state styling below.
 */
export function NavRail() {
  const { preference, cyclePreference } = useTheme()

  return (
    <div className={styles.rail}>
      <div className={styles.brand}>
        <span className={styles.brandName}>Worker Marketplace</span>
        <span className={styles.brandKind}>Research console</span>
      </div>

      <nav className={styles.nav} aria-label="Primary">
        <ul className={styles.overviewList}>
          <li>
            <NavLink to={OVERVIEW_ITEM.to} end className={styles.overviewLink}>
              {OVERVIEW_ITEM.label}
            </NavLink>
          </li>
        </ul>

        {NAV_GROUPS.map((group) => {
          const labelId = `nav-group-${group.id}`
          return (
            <div className={styles.group} key={group.id}>
              <span className={styles.groupLabel} id={labelId}>
                {group.label}
              </span>
              <ul className={styles.groupList} aria-labelledby={labelId}>
                {group.items.map((item) => (
                  <li key={item.id}>
                    <NavLink to={item.to} className={styles.navLink} title={item.description}>
                      {item.label}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </div>
          )
        })}
      </nav>

      <button
        type="button"
        className={styles.themeToggle}
        onClick={cyclePreference}
        aria-label={`Theme: ${THEME_LABEL[preference]}. Activate to switch theme.`}
      >
        <span className={styles.themeDot} aria-hidden="true" />
        {THEME_LABEL[preference]}
      </button>
    </div>
  )
}
