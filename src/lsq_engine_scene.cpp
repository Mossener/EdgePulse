#include "lsq_engine_scene.hpp"

namespace sm {

std::vector<LsqModelPoint> lsq_model_points_of(const ModelLevel& level) {
  std::vector<LsqModelPoint> out;
  const size_t n = level.points.size();
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    LsqModelPoint p;
    p.mx = level.points[i].x;   // the engine's x is the column offset, which is mx here
    p.my = level.points[i].y;   // and y is the row offset
    p.nx = level.points[i].nx;
    p.ny = level.points[i].ny;
    out.push_back(p);
  }
  return out;
}

LsqEngineScene lsq_bind_engine_scene(ScenePyramid& scene, const LsqModelPoint* points, int count, double tx,
                                     double ty) {
  LsqEngineScene s;
  s.points = points;
  s.count = count;
  s.ctx.tx = tx;
  s.ctx.ty = ty;
  s.seed_tx = tx;
  s.seed_ty = ty;
  // The transform's dimensions are the level-0 field's, which is where the engine builds it.
  if (!scene.fields.empty()) {
    s.ctx.field.dt = scene.nn_distance.empty() ? nullptr : scene.nn_distance.data();
    s.ctx.field.width = scene.fields[0].width;
    s.ctx.field.height = scene.fields[0].height;
  }
  return s;
}

bool lsq_engine_project(void* raw, const PoseStep& pose, NormalAccumulator& out) {
  LsqEngineScene* s = static_cast<LsqEngineScene*>(raw);
  if (s == nullptr || s->points == nullptr) return false;
  // The pose IS the absolute position, so the context and the projection agree on one translation. An earlier
  // version folded the seed in here while the chain also started at zero, and the seed was applied twice.
  s->ctx.tx = pose.tx;
  s->ctx.ty = pose.ty;
  // Drop, not refuse: the engine's own kernel masks out-of-range lanes and falls back, so it tolerates partial
  // out-of-range, and on a real pair with 1610 model points a strict policy aborted the chain at round -1
  // because one or two fell outside the image.
  return project_pose(s->points, s->count, pose, &field_scene, &s->ctx, out, /*drop_out_of_range=*/true);
}

void lsq_engine_apply(void*, PoseStep& pose, const double step[3]) {
  pose.tx -= step[0];
  pose.ty -= step[1];
  pose.theta -= step[2];
}

}  // namespace sm
