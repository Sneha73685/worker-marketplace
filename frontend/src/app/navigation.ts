/**
 * Application routing/navigation configuration — grouped by the causal
 * pipeline this project studies (canonical-architecture.md §29), not
 * alphabetically. This is UI routing structure, not domain data, so it
 * lives here rather than behind lib/api: NavRail and the Overview page's
 * "explore next" list both read from this single source so the two never
 * drift apart.
 */

export interface NavItem {
  id: string
  label: string
  to: string
  /** One line: what this screen answers. Used for nav affordances and aria-description. */
  description: string
}

export interface NavGroup {
  id: string
  /** Small mono group label shown in the rail; also used as the group's accessible name. */
  label: string
  items: NavItem[]
}

export const OVERVIEW_ITEM: NavItem = {
  id: 'overview',
  label: 'Overview',
  to: '/overview',
  description: 'Is the system alive, and what can I trust right now?',
}

export const NAV_GROUPS: NavGroup[] = [
  {
    id: 'world',
    label: 'World',
    items: [
      {
        id: 'world',
        label: 'World',
        to: '/world',
        description: 'Inspect the generated marketplace: zones, taxonomy, population.',
      },
    ],
  },
  {
    id: 'ranking',
    label: 'Ranking',
    items: [
      {
        id: 'ranking-lab',
        label: 'Ranking Lab',
        to: '/ranking-lab',
        description: 'Compare model rankings for one task, worker by worker.',
      },
    ],
  },
  {
    id: 'dynamics',
    label: 'Marketplace dynamics',
    items: [
      {
        id: 'exposure-observatory',
        label: 'Exposure Observatory',
        to: '/exposure-observatory',
        description: 'Model intent vs. actual logged marketplace exposure.',
      },
      {
        id: 'behavior-lab',
        label: 'Behavior Lab',
        to: '/behavior-lab',
        description: 'The observed customer-behavior funnel, stage by stage.',
      },
    ],
  },
  {
    id: 'evaluation',
    label: 'Evaluation',
    items: [
      {
        id: 'policy-evaluation',
        label: 'Policy Evaluation',
        to: '/policy-evaluation',
        description: 'IPS, SNIPS and DR estimates — target policy vs. logging policy.',
      },
      {
        id: 'statistical-inference',
        label: 'Statistical Inference',
        to: '/statistical-inference',
        description: 'Bootstrap and paired significance around each comparison.',
      },
    ],
  },
  {
    id: 'experiments',
    label: 'Experiments',
    items: [
      {
        id: 'experiment-lab',
        label: 'Experiment Lab',
        to: '/experiment-lab',
        description: 'Repeated runs across world seeds — reproducible configuration, not yet sweeps or ablations.',
      },
    ],
  },
]

export const ALL_NAV_ITEMS: NavItem[] = [OVERVIEW_ITEM, ...NAV_GROUPS.flatMap((group) => group.items)]
