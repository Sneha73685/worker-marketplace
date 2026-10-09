import { MARKETPLACE } from '../app/stages'

/** Link to the Marketplace view. It works on real marketplace records, so
 * no research task is carried into it (it reads no `task` parameter). */
export function useMarketplaceHref(): string {
  return MARKETPLACE.path
}
