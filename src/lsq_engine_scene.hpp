// The wiring adapter: the engine's distance field wrapped as the scene the refinement units expect.
//
// Compiled into the engine only when `SM_LSQ_CHAIN=1` selects it; the branch is a single `if` in `refine_best`,
// so with the variable unset the path is dead and the guard pose is bit-identical.
//
// ## Why the names carry an `lsq_` prefix
//
// An earlier version of this adapter defined `sm::ModelPoint`, and compiling it against the engine's headers
// found `src/model.hpp:21:8: error: redefinition of 'struct sm::ModelPoint'`. The engine already has one
// (`x` = column offset, `y` = row offset, `nx`, `ny`, `weight`). The off-path struct was renamed
// `LsqModelPoint` and every entry point here carries the same prefix, because the collision cost nothing to
// find the first time and would have cost a broken build the second.
//
// ## What the wiring still has to decide, and none of it is an interface question
//
//   1. **The pose convention.** The candidate carries `(row, column, angle)`; the chain carries
//      `(t_x, t_y, theta)`. Whether the candidate's row and column are absolute positions or offsets from the
//      model origin is a question about `search.cpp`, and it cannot be answered by compiling. The chain is
//      arranged to solve for the CORRECTION to the seed -- that is the arrangement verified off-path, which
//      converges from a perturbed pose to the true one -- and `refine_lsq_chain` prints both the seed and the
//      result so the measurement can confirm or refute it on a real image.
//   2. **The cap.** The engine's own sub-pixel objective bounds the field; the wiring has to use the same bound
//      or the two objectives will disagree about distant points.
//   3. **Which field.** `nn_distance` is a Euclidean transform of the edge mask, so its gradient IS the normal
//      direction -- the one case where the discarded `-n` shortcut would have been valid. This adapter samples
//      the gradient anyway and says so here: the assumption is true here and false in general.

#ifndef SM_LSQ_ENGINE_SCENE_HPP
#define SM_LSQ_ENGINE_SCENE_HPP

#include <vector>

#include "lsq_field_scene.hpp"
#include "lsq_pose_fit.hpp"
#include "lsq_project.hpp"
#include "model.hpp"

namespace sm {

/// The engine's field, the model points it is scored against, and the pose the projection is about to use.
///
/// The field is a VIEW of `ScenePyramid::nn_distance`, whose dimensions are those of `fields[0]`. The caller must
/// have run `ensure_nn_distance` first and must keep the scene alive.
///
/// **`seed_tx` and `seed_ty` are not optional and not a detail.** The engine's model points are offsets from the
/// reference point -- `model.hpp:22` says so: "column offset from the reference point, level coordinates". The
/// chain solves for a CORRECTION to the seed, so the absolute position of a projected point is
/// `seed_position + chain_translation + model_offset`. An earlier version of this adapter omitted the seed and
/// projected the offsets as if they were absolute coordinates; the points landed in the wrong place, the adapter
/// refused them, the chain returned the seed unchanged, and **the only visible symptom was the diagnostics
/// printing identical start and end poses.** The guard pose could not see any of it, because the branch is off by
/// default.
struct LsqEngineScene {
  FieldSceneCtx ctx;
  const LsqModelPoint* points = nullptr;
  int count = 0;
  double seed_tx = 0.0;  ///< the seed's column
  double seed_ty = 0.0;  ///< the seed's row
};

/// The model points of one level, in the form `project_pose` takes. Converts the engine's `ModelPoint`
/// (`x`, `y`, `nx`, `ny`) to the off-path `LsqModelPoint` (`mx`, `my`, `nx`, `ny`); the two are the same
/// quantities under different names, and this is the only place that needs to know both.
std::vector<LsqModelPoint> lsq_model_points_of(const ModelLevel& level);

/// Binds the engine's field. Does NOT call `ensure_nn_distance`; the caller does, so the lazily built field
/// exists before the view is taken. `tx`/`ty` are the seed's translation, needed because the rotation column
/// requires `R*p` and the projection only supplies the rotated and translated point.
LsqEngineScene lsq_bind_engine_scene(ScenePyramid& scene, const LsqModelPoint* points, int count, double tx,
                                     double ty);

/// The `ProjectFn`. Reads the pose's translation into the context first, then projects.
bool lsq_engine_project(void* raw, const PoseStep& pose, NormalAccumulator& out);

/// The `ApplyFn`, which **subtracts**: for `r = offset(p(pose))` the Gauss-Newton step is
/// `delta = -(J^T J)^-1 J^T r`, so the update is `pose -= step`. The two off-path tests use opposite signs and
/// both are correct, each for its own residual.
void lsq_engine_apply(void* raw, PoseStep& pose, const double step[3]);

}  // namespace sm

#endif  // SM_LSQ_ENGINE_SCENE_HPP
