#include "lsq_field_scene.hpp"

#include <cmath>

namespace sm {

namespace {

/// Bilinear sample of the field, clamped to the valid interior. Returns false outside.
bool sample(const DistanceFieldView& f, double row, double col, double* out) {
  if (f.dt == nullptr || f.width < 2 || f.height < 2) return false;
  if (row < 0.0 || col < 0.0) return false;
  if (row > static_cast<double>(f.height - 1) || col > static_cast<double>(f.width - 1)) return false;

  const int r0 = static_cast<int>(row);
  const int c0 = static_cast<int>(col);
  const int r1 = (r0 + 1 < f.height) ? r0 + 1 : r0;
  const int c1 = (c0 + 1 < f.width) ? c0 + 1 : c0;
  const double fr = row - r0;
  const double fc = col - c0;
  const double d00 = f.dt[static_cast<size_t>(r0) * f.width + c0];
  const double d01 = f.dt[static_cast<size_t>(r0) * f.width + c1];
  const double d10 = f.dt[static_cast<size_t>(r1) * f.width + c0];
  const double d11 = f.dt[static_cast<size_t>(r1) * f.width + c1];
  *out = d00 * (1 - fr) * (1 - fc) + d01 * (1 - fr) * fc + d10 * fr * (1 - fc) + d11 * fr * fc;
  return true;
}

}  // namespace

bool field_scene(void* raw, double scene_row, double scene_col, double /*scene_nx*/, double /*scene_ny*/,
                 SceneAnswer* out) {
  FieldSceneCtx* c = static_cast<FieldSceneCtx*>(raw);
  if (c == nullptr || out == nullptr) return false;

  double offset = 0.0;
  if (!sample(c->field, scene_row, scene_col, &offset)) return false;
  out->offset = offset < c->cap ? offset : c->cap;

  // The gradient comes from the field, by central differences -- the same instrument that refuted the first
  // Jacobian design. A distance field's gradient is its normal direction, so this is where the `-n` shortcut
  // would have been valid; keeping the difference explicit is what makes that visible.
  const double h = 1.0;
  double rp = 0.0, rm = 0.0, cp = 0.0, cm = 0.0;
  const bool ok = sample(c->field, scene_row + h, scene_col, &rp) &&
                  sample(c->field, scene_row - h, scene_col, &rm) &&
                  sample(c->field, scene_row, scene_col + h, &cp) &&
                  sample(c->field, scene_row, scene_col - h, &cm);
  if (!ok) {
    // Near the border one-sided differences are still better than a zero column, which would silently drop the
    // point's contribution to the fit.
    double r1 = 0.0, c1 = 0.0, base = 0.0;
    if (!sample(c->field, scene_row, scene_col, &base)) return false;
    const double dr = sample(c->field, scene_row + h, scene_col, &r1) ? (r1 - base) / h
                     : (sample(c->field, scene_row - h, scene_col, &r1) ? (base - r1) / h : 0.0);
    const double dc = sample(c->field, scene_row, scene_col + h, &c1) ? (c1 - base) / h
                     : (sample(c->field, scene_row, scene_col - h, &c1) ? (base - c1) / h : 0.0);
    out->col[0] = dc;
    out->col[1] = dr;
  } else {
    out->col[0] = (cp - cm) / (2.0 * h);  // d(offset)/d(col)
    out->col[1] = (rp - rm) / (2.0 * h);  // d(offset)/d(row)
  }

  // The rotation column. R*p is the sampled point less the translation; R'(theta)*p turns that by 90 degrees.
  const double pc = scene_col - c->tx;
  const double pr = scene_row - c->ty;
  const double dpc = -pr;  // dcol/dtheta
  const double dpr = pc;   // drow/dtheta
  out->col[2] = out->col[0] * dpc + out->col[1] * dpr;
  return true;
}

}  // namespace sm
