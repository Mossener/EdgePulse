// A scene adapter over a distance field: the offset from a bilinear sample, and the columns from the field's own
// gradient.
//
// This is the last off-path piece before wiring. The engine already builds a Euclidean distance field
// (`ScenePyramid::nn_distance`, section 8's "six parallel float arrays" era in docs/reverse.md, and the DT path in
// model.cpp). A distance field is the one case where the gradient IS the normal -- which is why the first
// Jacobian design's `-n` worked there and failed in general. So a distance field can supply both the offset and
// its own derivative, and that is exactly what the columns need.
//
// The three columns, for the residual r(t) = offset(R*p + t, R*n) where offset is the field sample:
//     dr/dt_x = d(offset)/d(col)
//     dr/dt_y = d(offset)/d(row)
//     dr/dtheta = d(offset)/d(col) * dcol/dtheta + d(offset)/d(row) * drow/dtheta
// where dcol/dtheta, drow/dtheta are the components of R'(theta)*p. And R*p is the sampled point less the
// translation, which is why this context carries the pose.
//
// The rotation column therefore needs the pose, and the adapter is told it. An earlier abstraction tried to
// supply columns without knowing the field; it was refuted by finite differences and deleted. This one knows the
// field and is told the pose, so it can supply all three.

#ifndef SM_LSQ_FIELD_SCENE_HPP
#define SM_LSQ_FIELD_SCENE_HPP

#include "lsq_project.hpp"

namespace sm {

/// A read-only view of a distance field. `dt` is row-major, `width * height`, and holds distances in scene units.
/// It is the caller's job to keep it alive.
struct DistanceFieldView {
  const float* dt = nullptr;
  int width = 0;
  int height = 0;
};

/// The adapter context. `tx` and `ty` must be set to the pose the projection is about to use, because the rotation
/// column needs `R*p` and `p` is the sampled point less the translation.
struct FieldSceneCtx {
  DistanceFieldView field;
  double tx = 0.0;
  double ty = 0.0;
  double cap = 1e30;  ///< distances at or above this are reported as the cap
};

/// The `OffsetFn` for a distance field. Bilinear in the offset; central differences for the gradient.
/// Returns false when the sample point falls outside the field.
bool field_scene(void* ctx, double scene_row, double scene_col, double scene_nx, double scene_ny,
                 SceneAnswer* out);

}  // namespace sm

#endif  // SM_LSQ_FIELD_SCENE_HPP
