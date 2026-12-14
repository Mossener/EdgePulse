// Normal-equation accumulation and a pivoted dense solve, built from docs/reverse.md sections 8 and 31.
//
// Section 8: HALCON's refinement accumulates six parallel sums over the model points --
//     Sxx = sum dx*dx   Sxy = sum dx*dy   Syy = sum dy*dy
//     Sxd = sum dx*dmod Syd = sum dy*dmod Sdd = sum dmod*dmod
// from float inputs into DOUBLE accumulators, walking six contiguous float arrays at stride 4.
// Section 31: the resulting symmetric system is factorised with row normalisation, symmetric rank
// updates and PIVOTED ROW SWAPS, a zero pivot is an error (HALCON returns 0x23f5), and the pose
// increment is solved from it.
//
// This file is deliberately standalone. It does not touch the refinement path, so it cannot move any
// result and no gate can break because of it. It exists to be unit-tested first and wired in second --
// the wiring is a separate change with its own criteria (254-pair detections, 15 same-object angles,
// per-pair milliseconds, and a recorded new guard pose).
//
// The system it solves, for the 3-parameter case (t_x, t_y, theta):
//     [ Sxx  Sxy  Sxd ] [ a ]   [ Sxd ]
//     [ Sxy  Syy  Syd ] [ b ] = [ Syd ]
//     [ Sxd  Syd  Sdd ] [ c ]   [ Sdd ]
// which is the linearised least-squares step minimising sum (d_i - a*dx_i - b*dy_i - c*dmod_i)^2.

#include "lsq_solver.hpp"

#include <cmath>
#include <cstddef>

namespace sm {

void NormalAccumulator::reset() {
  sxx = sxy = syy = sxd = syd = sdd = 0.0;
  sxd_r = syd_r = sdd_r = 0.0;
  points = 0;
}

void NormalAccumulator::add(float dx, float dy, float dmod, float d) {
  // Widen the float inputs the way section 8 describes (vcvtps2pd from float), then accumulate in double.
  const double x = static_cast<double>(dx);
  const double y = static_cast<double>(dy);
  const double m = static_cast<double>(dmod);
  const double v = static_cast<double>(d);
  sxx += x * x;
  sxy += x * y;
  syy += y * y;
  sxd += x * m;
  syd += y * m;
  sdd += m * m;
  // Right-hand side: the three sums that carry the observation.
  sxd_r += x * v;
  syd_r += y * v;
  sdd_r += m * v;
  ++points;
}

namespace {

/// LDLT of a symmetric 3x3 with pivoted row swaps, written the way section 31 describes it: normalise a
/// row, update the trailing submatrix symmetrically, and treat a zero pivot as an error.
///
/// A is row-major 3x3 and is overwritten with L and D; perm records the row swaps so the solution can be
/// un-permuted afterwards. Returns false on a zero pivot.
bool factor_pivoted(double a[3][3], int perm[3]) {
  for (int i = 0; i < 3; ++i) perm[i] = i;
  const double eps = 1e-300;

  for (int k = 0; k < 3; ++k) {
    // Pivot on the largest diagonal magnitude at or below k. HALCON does row swaps, so this is the
    // closest faithful step; the choice of criterion is an inference, not something section 31 states.
    int best = k;
    for (int i = k + 1; i < 3; ++i) {
      if (std::fabs(a[i][i]) > std::fabs(a[best][best])) best = i;
    }
    if (best != k) {
      for (int j = 0; j < 3; ++j) {
        const double t = a[k][j];
        a[k][j] = a[best][j];
        a[best][j] = t;
      }
      // Swap the columns too, to keep the matrix symmetric.
      for (int i = 0; i < 3; ++i) {
        const double t = a[i][k];
        a[i][k] = a[i][best];
        a[i][best] = t;
      }
      const int t = perm[k];
      perm[k] = perm[best];
      perm[best] = t;
    }

    if (std::fabs(a[k][k]) < eps) return false;  // a zero pivot is an error, as at 0x182888ac0

    for (int i = k + 1; i < 3; ++i) {
      const double lik = a[i][k] / a[k][k];
      a[i][k] = lik;
      for (int j = k + 1; j < 3; ++j) a[i][j] -= lik * a[k][j];
    }
  }
  return true;
}

}  // namespace

bool solve_pose_step(const NormalAccumulator& n, double out[3]) {
  if (n.points < 3) return false;

  double a[3][3] = {{n.sxx, n.sxy, n.sxd}, {n.sxy, n.syy, n.syd}, {n.sxd, n.syd, n.sdd}};
  int perm[3];
  if (!factor_pivoted(a, perm)) return false;

  // The factorisation produced P*A*P^T = L*D*L^T. To solve A*x = b, first form P*b, then solve
  // L*z = P*b, scale by D, solve L^T*w = z, and finally undo the permutation as x[perm[i]] = w[i].
  //
  // Two indexing mistakes were made here and both were caught by the test: b was left unpermuted while `a`
  // was permuted, and the back substitution read a[k][i] for i < k, which is L[k][i] in the lower triangle,
  // rather than L[i][k] for i > k. The normal-equations residual check is what made the second one visible.
  double bp[3] = {n.sxd_r, n.syd_r, n.sdd_r};
  double rhs[3];
  for (int i = 0; i < 3; ++i) rhs[i] = bp[perm[i]];

  // Forward: L * z = rhs, with L unit lower triangular and its multipliers in a[i][k] for i > k.
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < i; ++k) rhs[i] -= a[i][k] * rhs[k];
  }

  // Diagonal: D * y = z.
  for (int i = 0; i < 3; ++i) rhs[i] /= a[i][i];

  // Back: L^T * w = y, reading L[i][k] from the lower triangle at a[i][k].
  for (int i = 2; i >= 0; --i) {
    for (int k = i + 1; k < 3; ++k) rhs[i] -= a[k][i] * rhs[k];
  }

  // Undo the permutation.
  for (int i = 0; i < 3; ++i) out[perm[i]] = rhs[i];
  return true;
}

}  // namespace sm
