import type { ServiceRequestStatus, ServiceRequestUrgency } from '../lib/types'

/** Customer-facing words for the marketplace's request fields, shared by
 * the customer Marketplace and the Worker Inbox. */

export const URGENCY_OPTIONS: Array<{ value: ServiceRequestUrgency; label: string }> = [
  { value: 'flexible', label: 'No rush' },
  { value: 'soon', label: 'Soon' },
  { value: 'urgent', label: 'Urgently' },
]

export const STATUS_LABEL: Record<ServiceRequestStatus, string> = {
  OPEN: 'Open',
  REQUESTED: 'Worker requested',
  ACCEPTED: 'Accepted',
  COMPLETED: 'Completed',
  CANCELLED: 'Cancelled',
}
