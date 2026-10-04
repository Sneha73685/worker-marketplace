import type { BookingOutcome, FunnelDepth, ObservedInteraction } from '../types'

/**
 * MOCK DATA for Behavior Lab — logged interaction outcomes for the exact
 * same exposed population lib/mock-data/exposure.ts already computed.
 * This file never re-derives who was exposed; it only attaches an
 * observed cascade result (or none) to each already-exposed worker.
 *
 * A worker absent from a task's list here means EXPOSED — NO OBSERVED
 * INTERACTION (evaluation/harness.py's `CandidateEvaluationRow.interaction
 * is None` case) — a real, valid, deliberately-included state, not an
 * omission. `funnelDepth`/`bookingOutcome`/`rating` follow
 * canonical-architecture.md §5 exactly: booking_outcome only at depth>=3,
 * rating only when booking_outcome=='completed' (and even then, one
 * candidate below is deliberately completed-without-rating — a real,
 * distinct case evaluation/funnel_metrics.py tracks via
 * completed_rating_count != completed_count).
 *
 * Chosen deliberately, not randomly, to cover every case Phase 4 asks
 * for: a full cascade to a high rating (w_5105), a low rating (w_5304),
 * view/contact with no booking (w_5106, w_5502, w_5207, w_5403), a
 * booked-then-not-completed cancellation (w_5301, w_5602), a completed
 * booking with no rating (w_5201), an impression that never converts to
 * a view (w_5203, w_5503), and exposure with no observed interaction at
 * all (w_5104, w_5307, w_5603).
 */

interface RawInteraction {
  workerId: string
  funnelDepth: FunnelDepth
  bookingOutcome: BookingOutcome
  rating: number | null
}

const TASK_INTERACTIONS: Record<string, RawInteraction[]> = {
  t_05201: [
    { workerId: 'w_5105', funnelDepth: 4, bookingOutcome: 'completed', rating: 5 },
    { workerId: 'w_5106', funnelDepth: 2, bookingOutcome: null, rating: null },
    // w_5104: exposed, no observed interaction.
  ],
  t_05202: [
    { workerId: 'w_5203', funnelDepth: 0, bookingOutcome: null, rating: null },
    { workerId: 'w_5201', funnelDepth: 4, bookingOutcome: 'completed', rating: null },
    { workerId: 'w_5207', funnelDepth: 1, bookingOutcome: null, rating: null },
  ],
  t_05203: [
    { workerId: 'w_5304', funnelDepth: 4, bookingOutcome: 'completed', rating: 2 },
    { workerId: 'w_5301', funnelDepth: 3, bookingOutcome: 'not_completed', rating: null },
    // w_5307: exposed, no observed interaction.
  ],
  t_05204: [
    { workerId: 'w_5401', funnelDepth: 4, bookingOutcome: 'completed', rating: 4 },
    { workerId: 'w_5403', funnelDepth: 1, bookingOutcome: null, rating: null },
    { workerId: 'w_5402', funnelDepth: 4, bookingOutcome: 'completed', rating: 3 },
  ],
  t_05205: [
    { workerId: 'w_5503', funnelDepth: 0, bookingOutcome: null, rating: null },
    { workerId: 'w_5501', funnelDepth: 4, bookingOutcome: 'completed', rating: 5 },
    { workerId: 'w_5502', funnelDepth: 2, bookingOutcome: null, rating: null },
  ],
  t_05206: [
    // w_5603: exposed, no observed interaction.
    { workerId: 'w_5601', funnelDepth: 4, bookingOutcome: 'completed', rating: 4 },
    { workerId: 'w_5602', funnelDepth: 3, bookingOutcome: 'not_completed', rating: null },
  ],
}

export function getObservedInteraction(taskId: string, workerId: string): ObservedInteraction | null {
  const record = TASK_INTERACTIONS[taskId]?.find((r) => r.workerId === workerId)
  if (!record) return null
  return { funnelDepth: record.funnelDepth, bookingOutcome: record.bookingOutcome, rating: record.rating }
}
