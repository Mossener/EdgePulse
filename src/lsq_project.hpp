// The projection: model points through the current pose, then the signed offset along their rotated normals.
//
// This is the step between "we know a pose" and "we can form the normal equations". docs/reverse.md section 8
// says the model's per-point data is walked as six parallel float arrays -- that is the model's side. Section 38
// says the observation is "six float values ... combined by difference, not by a search", weighted by the
// projected normal.
//
// **What this unit deliberately does NOT decide is the Jacobian.** Section 8 lists the six sums the normal
// equations are built from, but it does not state which per-point quantities populate them, and for a pose fit
// the three columns are the derivatives of the residual with respect to the three parameters -- position terms
// from the normal, and a rotation term that pairs the point's position with its normal. Writing a specific
// convention here would be a guess, and section 32's habit of reading the actual arithmetic is the reason not to
// make one in source. So the caller supplies the three per-point values; this unit owns only the structure:
// rotate, ask the scene, accumulate, abort on failure.
//
// Off the engine path on purpose, like the two units beside it.

#ifndef SM_LSQ_PROJECT_HPP
#define SM_LSQ_PROJECT_HPP

#include "lsq_pose_fit.hpp"
#include "lsq_solver.hpp"

namespace sm {

/// One model point, in model coordinates: where it is, and which way its edge normal points.
struct LsqModelPoint {
  float mx = 0.0f;  ///< model-frame column
  float my = 0.0f;  ///< model-frame row
  float nx = 0.0f;  ///< model-frame normal x (column component)
  float ny = 0.0f;  ///< model-frame normal y (row component)
};

/// The scene's answer at a projected point. **It carries the normal-equation columns as well as the offset, and
/// that structure is the whole point of this file.**
///
/// The finite-difference test showed why the columns cannot be derived from the normal: the residual's derivative
/// with respect to a translation is the scene's own gradient projected on the movement direction, and that equals
/// the normal only when the scene is a distance field whose gradient is the model normal -- which is exactly the
/// precomputed-array formulation in docs/reverse.md section 38, not a general property. An earlier version of this
/// code assumed `-n` and derived the columns itself; the finite differences refuted it, and the shared abstraction
/// (`Jacobian`) was deleted rather than patched.
///
/// So the rule is: whatever knows the field supplies its derivative. The caller fills `col[3]` in the
/// accumulator's parameter order, meaning the residual is modelled as `col[0]*a + col[1]*b + col[2]*c`.
///
/// Returns false when the point cannot be answered, which aborts the projection.
struct SceneAnswer {
  double offset = 0.0;
  double col[3] = {0.0, 0.0, 0.0};
};

using OffsetFn = bool (*)(void* ctx, double scene_row, double scene_col, double scene_nx, double scene_ny,
                          SceneAnswer* out);

/// Fills `out` with the normal-equation sums over `points`, projected through `pose`.
/// The accumulator is reset first. Returns false if the projection cannot be formed at all.
///
/// `drop_out_of_range` selects what happens to a point the scene refuses:
///
///   * **false (strict)** -- any refusal aborts the whole projection. This is what a self-consistency test wants:
///     one bad point means the pose is not being evaluated where the test intends.
///   * **true (drop)** -- the refused point is skipped and the rest are accumulated; the projection fails only if
///     **no** point could be sampled. This is what the engine wants, and the reason is an asymmetry found by
///     wiring: the engine's own scoring kernel masks out-of-range lanes and hands the pose back to its scalar
///     path, so it TOLERATES partial out-of-range. The units refused outright, `fit_pose` treats a refusal as
///     fatal, and on a real pair with 1610 model points the chain aborted at round -1 because one or two fell
///     outside the image. **A robust fit should drop outliers, which is also what HALCON's MAD cull does.**
bool project_pose(const LsqModelPoint* points, int count, const PoseStep& pose, OffsetFn offset, void* offset_ctx,
                  NormalAccumulator& out, bool drop_out_of_range = false);

}  // namespace sm

#endif  // SM_LSQ_PROJECT_HPP
