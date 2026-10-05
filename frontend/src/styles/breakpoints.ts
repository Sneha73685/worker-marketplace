/**
 * Named breakpoint tiers — mirrors the contract documented in tokens.css
 * (CSS media queries cannot read custom properties, so both state it).
 */
export const BREAKPOINTS = {
  phoneMax: 599,
  tabletMin: 600,
  laptopMin: 900,
  desktopMin: 1200,
  wideMin: 1600,
} as const

/** The inspector is a drawer or sheet (not a fixed column) below this width. */
export const INSPECTOR_COLUMN_MIN = BREAKPOINTS.desktopMin
