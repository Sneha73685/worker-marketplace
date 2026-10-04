/**
 * MOCK DATA for Policy Evaluation's DR estimator — a fixture-authored
 * stand-in for `models.reward_booking.BookingRewardModel.predict_proba`,
 * NOT a trained model. The frontend never fits or runs a reward model
 * (that would be a second, competing implementation); these are plausible
 * booking-probability values, hand-picked by eyeballing each worker's own
 * observable feature quality already established in lib/mock-data/ranking.ts
 * (a verified, unverified worker with low experience and low reputation
 * gets a low r_hat; a verified, senior, well-reputed worker gets a high
 * one) — the same qualitative signal `models/reward_booking.py`'s real
 * logistic regression would weigh, without pretending to compute its
 * exact coefficients.
 *
 * Scoped to exactly the twelve workers that ever become a target action
 * under model_top1_at_rank1 for B0/B1 across the six fixture tasks — DR
 * needs r̂ only for the target it is evaluating (evaluation/dr.py's own
 * `_lookup_target_features` does a single-row lookup, never a whole-pool
 * one). Extending target-rank support beyond rank 1 would need more
 * entries; not added now (YAGNI) since only model_top1_at_rank1 is
 * exposed in this milestone.
 */
export const REWARD_MODEL_PREDICTIONS: Record<string, number> = {
  w_5101: 0.22, // t_05201 B0 target — unverified, 1yr experience, low reputation
  w_5105: 0.78, // t_05201 B1 target — verified, 9yrs, high reputation
  w_5203: 0.2, // t_05202 B0 target — unverified, 1yr, low reputation
  w_5201: 0.7, // t_05202 B1 target — verified, 6yrs, strong reputation
  w_5304: 0.75, // t_05203 B0 target — verified, 9yrs, strong reputation
  w_5301: 0.55, // t_05203 B1 target — bridge-skill match only, mid reputation
  w_5401: 0.62, // t_05204 B0 target — verified, decent reputation
  w_5402: 0.58, // t_05204 B1 target — verified, decent reputation
  w_5503: 0.22, // t_05205 B0 target — unverified, 1yr, low reputation
  w_5505: 0.72, // t_05205 B1 target — verified, strong reputation
  w_5603: 0.18, // t_05206 B0 target — unverified, category-ambiguous task
  w_5604: 0.2, // t_05206 B1 target — unverified, category-ambiguous task
}

export function getRewardModelPrediction(workerId: string): number | undefined {
  return REWARD_MODEL_PREDICTIONS[workerId]
}
