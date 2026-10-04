import type { Category } from '../types'

/**
 * Real category set from config/taxonomy.yaml, reproduced as typed mock
 * data. The frontend does not read the YAML file directly (see the
 * boundary rule in lib/api).
 */
export const MOCK_CATEGORIES: Category[] = [
  { categoryId: 'plumbing', label: 'Plumbing' },
  { categoryId: 'electrical', label: 'Electrical' },
  { categoryId: 'carpentry', label: 'Carpentry' },
  { categoryId: 'appliance_repair', label: 'Appliance repair' },
  { categoryId: 'cleaning', label: 'Cleaning' },
  { categoryId: 'painting', label: 'Painting' },
]
