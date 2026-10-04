import type { Interaction } from '../types'

/** MOCK DATA — representative sample, see workers.ts for the same caveat. */
export const MOCK_INTERACTIONS: Interaction[] = [
  {
    interactionId: 'i_88301',
    taskId: 't_04182',
    workerId: 'w_2291',
    rankPosition: 1,
    funnelDepth: 3,
    bookingOutcome: 'completed',
    policyId: 'baseline_v1',
  },
  {
    interactionId: 'i_88302',
    taskId: 't_04182',
    workerId: 'w_0847',
    rankPosition: 2,
    funnelDepth: 1,
    bookingOutcome: null,
    policyId: 'baseline_v1',
  },
  {
    interactionId: 'i_88318',
    taskId: 't_04183',
    workerId: 'w_1655',
    rankPosition: 1,
    funnelDepth: 2,
    bookingOutcome: null,
    policyId: 'baseline_v1',
  },
  {
    interactionId: 'i_88319',
    taskId: 't_04183',
    workerId: 'w_1183',
    rankPosition: 2,
    funnelDepth: 0,
    bookingOutcome: null,
    policyId: 'baseline_v1',
  },
  {
    interactionId: 'i_88341',
    taskId: 't_04188',
    workerId: 'w_3390',
    rankPosition: 1,
    funnelDepth: 4,
    bookingOutcome: 'completed',
    policyId: 'baseline_v1',
  },
  {
    interactionId: 'i_88356',
    taskId: 't_04190',
    workerId: 'w_4108',
    rankPosition: 1,
    funnelDepth: 3,
    bookingOutcome: 'not_completed',
    policyId: 'baseline_v1',
  },
]
