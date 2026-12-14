// Normal-equation accumulation and a pivoted 3x3 solve, built from docs/reverse.md sections 8 and 31.
//
// Standalone on purpose. It is not on any engine path, so building or testing it cannot move the guard
// pose or any gate. Wiring it into `refine_field_gn` is a separate change with its own criteria.

#ifndef SM_LSQ_SOLVER_HPP
#define SM_LSQ_SOLVER_HPP

namespace sm {

/// The six model-side sums section 8 lists, plus the three that involve the residual, plus the point count.
///
/// **Section 8 lists six sums and those six are all model-side** -- "Six parallel float arrays are walked per
/// point -- that is the model's point data". A 3-parameter fit needs NINE: the three on the right-hand side
/// carry the observation `d`, which the document assigns to the residual kernel (phase E) in a separate array.
/// The three here are named with an `_r` suffix to keep them distinct from the model-side pair that shares a
/// name with them (`sxd_r = sum dx*d` against `sxd = sum dx*dmod`).
struct NormalAccumulator {
  double sxx = 0.0;    ///< sum dx*dx          model-side, matrix
  double sxy = 0.0;    ///< sum dx*dy          model-side, matrix
  double syy = 0.0;    ///< sum dy*dy          model-side, matrix
  double sxd = 0.0;    ///< sum dx*dmod        model-side, matrix
  double syd = 0.0;    ///< sum dy*dmod        model-side, matrix
  double sdd = 0.0;    ///< sum dmod*dmod      model-side, matrix
  double sxd_r = 0.0;  ///< sum dx*d           residual-side, right-hand side
  double syd_r = 0.0;  ///< sum dy*d           residual-side, right-hand side
  double sdd_r = 0.0;  ///< sum dmod*d         residual-side, right-hand side
  long points = 0;

  void reset();
  /// Widens the four float inputs to double and accumulates, matching section 8's float-in/double-out.
  /// `d` is the per-point residual: the signed offset along the projected normal.
  void add(float dx, float dy, float dmod, float d);
};

/// Solves the 3-parameter normal system for a pose step, with pivoted row swaps as at 0x182888ac0.
/// Returns false on a zero pivot or too few points; on success `out` is (a, b, c) in the parameter order of
/// the accumulator, i.e. the least-squares step for sum (d - a*dx - b*dy - c*dmod)^2.
bool solve_pose_step(const NormalAccumulator& n, double out[3]);

}  // namespace sm

#endif  // SM_LSQ_SOLVER_HPP
