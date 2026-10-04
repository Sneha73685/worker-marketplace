import styles from './NotYetBuilt.module.css'

interface NotYetBuiltProps {
  title: string
  explanation: string
  milestone?: string
  tag?: string
}

/**
 * Honest placeholder for a section that has a route but no content yet.
 * Never renders a fake chart, a fake metric, or a "coming soon" teaser
 * dressed up as a preview — just a plain, specific explanation of why
 * this page is empty right now.
 */
export function NotYetBuilt({ title, explanation, milestone, tag = 'Not yet built' }: NotYetBuiltProps) {
  return (
    <div className={styles.wrap}>
      <span className={styles.tag}>{tag}</span>
      <h1 className={styles.title}>{title}</h1>
      <p className={styles.body}>{explanation}</p>
      {milestone ? <p className={styles.milestone}>{milestone}</p> : null}
    </div>
  )
}
