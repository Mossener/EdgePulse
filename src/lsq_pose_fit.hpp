// The refinement driver: project at the current pose, accumulate the normal equations, solve for the step,
// apply it, and converge. Built from docs/reverse.md section 31:
//
//   "project the model points through the current pose ... form the error components; accumulate a 3-, 4- or
//    5-parameter normal system with vfmadd231sd and vfmadd231pd; factorise with row-normalisation, symmetric
//    rank updates and pivoted row swaps; solve; take atan2; update the candidate in place; and converge when
//    |dt_x|, |dt_y| and |dtheta| all fall below epsilon ... The kernel is inlined eleven times: a fixed number
//    of rounds, unrolled."
//
// The driver takes the projection as a callback, so it can be unit-tested against a synthetic objective whose
// minimum is known. That is the point: a test derived from the problem's definition, not from whether the
// engine's output moved. Wiring it into `refine_field_gn` is a separate change with the engine's own criteria.

#ifndef SM_LSQ_POSE_FIT_HPP
#define SM_LSQ_POSE_FIT_HPP

#include "lsq_solver.hpp"

namespace sm {

/// A pose increment. The refinement in section 31 converges on these three together.
struct PoseStep {
  double tx = 0.0;
  double ty = 0.0;
  double theta = 0.0;  ///< radians
};

/// Fills `out` with the normal-equation sums for the model points projected through `pose`.
/// Returns false when the projection cannot be formed (out of range, too few points).
using ProjectFn = bool (*)(void* ctx, const PoseStep& pose, NormalAccumulator& out);

/// Applies `step` to `pose` in place. Kept separate so the caller owns the convention (order of rotation and
/// translation, sign of theta) rather than the driver assuming one.
using ApplyFn = void (*)(void* ctx, PoseStep& pose, const double step[3]);

/// Runs at most `max_rounds` of the iterate and stops early when |step| is below `eps` on all three
/// components, which is the convergence test section 31 records.
///
/// Returns the number of rounds that ran, or -1 when a projection or factorisation failed. `pose` is updated
/// in place. `max_rounds` defaults to the eleven the document counts in the inlined copies.
int fit_pose(ProjectFn project, ApplyFn apply, void* ctx, PoseStep& pose, int max_rounds = 11,
             double eps = 1e-6, PoseStep* last_step = nullptr);

}  // namespace sm

#endif  // SM_LSQ_POSE_FIT_HPP
