#include "lsq_pose_fit.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace sm {

namespace {

/// SM_LSQ_TRACE=1 prints one line per round. Whether the corrections FALL is the difference between "slow" and
/// "the objective or the sign is wrong", and that cannot be told from the total after eleven rounds.
bool trace_on() {
  static const bool on = [] {
    const char* env = std::getenv("SM_LSQ_TRACE");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return on;
}

}  // namespace

int fit_pose(ProjectFn project, ApplyFn apply, void* ctx, PoseStep& pose, int max_rounds, double eps,
             PoseStep* last_step) {
  if (project == nullptr || apply == nullptr || max_rounds <= 0) return -1;

  for (int round = 0; round < max_rounds; ++round) {
    NormalAccumulator acc;
    if (!project(ctx, pose, acc)) return -1;

    double step[3];
    if (!solve_pose_step(acc, step)) return -1;

    if (trace_on()) {
      std::fprintf(stderr, "  lsq_trace round=%d points=%ld step=(%+.6f, %+.6f, %+.6f)\n", round, acc.points,
                   step[0], step[1], step[2]);
    }

    apply(ctx, pose, step);

    if (last_step != nullptr) {
      last_step->tx = step[0];
      last_step->ty = step[1];
      last_step->theta = step[2];
    }

    // Section 31's convergence test: all three increments below epsilon.
    if (std::fabs(step[0]) < eps && std::fabs(step[1]) < eps && std::fabs(step[2]) < eps) {
      return round + 1;
    }
  }
  return max_rounds;
}

}  // namespace sm
