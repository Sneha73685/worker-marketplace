import type { MarketplaceServiceRequest, PublicWorkerProfile } from '../lib/types'

/**
 * Plain facts about how a worker's public profile lines up with the
 * customer's request — read from the two records only. They describe the
 * worker, not the recommender: the backend returns no scores or feature
 * values, so nothing here claims to be the reason for the ranking.
 */
export function matchFacts(worker: PublicWorkerProfile, request: MarketplaceServiceRequest, serviceLabel: string | null): string[] {
  const facts: string[] = []
  if (request.categoryId !== null) {
    // A recommended worker outside the requested service qualified through
    // a related (bridge) skill.
    facts.push(worker.categoryId === request.categoryId ? `Offers ${(serviceLabel ?? 'this service').toLowerCase()}` : 'Has related skills for this job')
  }
  facts.push(worker.zoneId === request.zoneId ? 'Based in your area' : 'Covers your area')
  if (request.budget !== null && worker.price <= request.budget) facts.push('Within your budget')
  if (worker.verificationStatus === 'verified') facts.push('Verified profile')
  if (worker.yearsExperience >= 5) facts.push(`${worker.yearsExperience} years’ experience`)
  return facts.slice(0, 3)
}

/** "appliance_microwave" → "Appliance microwave" — the skill id, de-snake-cased
 * ("bridge_basic_electrical_fault_finding" → "Basic electrical fault finding"). */
export function tagLabel(tag: string): string {
  const words = tag.replace(/^bridge_/, '').split('_').join(' ')
  return words.charAt(0).toUpperCase() + words.slice(1)
}
