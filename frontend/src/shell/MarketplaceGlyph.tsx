/** The Marketplace entry's mark in the rail and stage menu — a small
 * storefront outline, standing in for the research stages' mono index. */
export function MarketplaceGlyph({ size = 12 }: { size?: number }) {
  return (
    <svg viewBox="0 0 12 12" width={size} height={size} aria-hidden="true">
      <path d="M1.5 4.5 2.5 1.5h7l1 3" fill="none" stroke="currentColor" strokeWidth="1.1" strokeLinejoin="round" />
      <path d="M1.5 4.5h9M2.25 4.5v6h7.5v-6" fill="none" stroke="currentColor" strokeWidth="1.1" strokeLinejoin="round" />
      <rect x="4.75" y="7" width="2.5" height="3.5" fill="currentColor" />
    </svg>
  )
}
