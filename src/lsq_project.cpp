#include "lsq_project.hpp"

#include <cmath>

namespace sm {

namespace {

/// Rotate a model-frame vector into the scene frame: x' = c*x - s*y, y' = s*x + c*y.
inline void rotate(double x, double y, double c, double s, double* ox, double* oy) {
  *ox = c * x - s * y;
  *oy = s * x + c * y;
}

}  // namespace

bool project_pose(const LsqModelPoint* points, int count, const PoseStep& pose, OffsetFn offset, void* offset_ctx,
                  NormalAccumulator& out, bool drop_out_of_range) {
  out.reset();
  if (points == nullptr || count <= 0 || offset == nullptr) return false;

  const double c = std::cos(pose.theta);
  const double s = std::sin(pose.theta);
  int dropped = 0;

  for (int i = 0; i < count; ++i) {
    // The point rotates and then translates.
    double rx = 0.0, ry = 0.0;
    rotate(static_cast<double>(points[i].mx), static_cast<double>(points[i].my), c, s, &rx, &ry);
    const double scene_col = rx + pose.tx;
    const double scene_row = ry + pose.ty;

    // The normal only rotates, and is renormalised because the model's normals need not be unit.
    double nx = 0.0, ny = 0.0;
    rotate(static_cast<double>(points[i].nx), static_cast<double>(points[i].ny), c, s, &nx, &ny);
    const double len = std::sqrt(nx * nx + ny * ny);
    if (len > 1e-12) {
      nx /= len;
      ny /= len;
    }

    SceneAnswer ans;
    if (!offset(offset_ctx, scene_row, scene_col, nx, ny, &ans)) {
      if (drop_out_of_range) {
        ++dropped;
        continue;
      }
      return false;
    }

    out.add(static_cast<float>(ans.col[0]), static_cast<float>(ans.col[1]), static_cast<float>(ans.col[2]),
            static_cast<float>(ans.offset));
  }
  // Under the drop policy, a projection with nothing left is not a projection.
  if (drop_out_of_range && out.points == 0) return false;
  (void)dropped;
  return true;
}

}  // namespace sm
