// C ABI for the shape-matching core. This is the surface the C# layer P/Invokes:
// plain C types, opaque model handles, no C++ constructs across the boundary.
//
// Build (MinGW, x64):
//   g++ -std=c++20 -O2 -shared -static-libgcc -static-libstdc++ \
//       -Iinclude -Isrc src/capi.cpp src/image.cpp src/model.cpp src/search.cpp \
//       src/contour.cpp -o shapematch.dll -Wl,--out-implib,libshapematch.a

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "model.hpp"
#include "search.hpp"
#include "shapematch.h"

namespace {

struct ModelHandle {
  sm::ShapeModel model;
  std::string level_points_storage;
  std::vector<int32_t> level_points;
  std::vector<int32_t> level_points_used;
  std::vector<int32_t> level_width;
  std::vector<int32_t> level_height;
  SmModelInfo info{};

  void refresh_info() {
    level_points.clear();
    level_points_used.clear();
    level_width.clear();
    level_height.clear();
    for (const sm::ModelLevel& level : model.levels) {
      level_points.push_back(static_cast<int32_t>(level.points.size()));
      level_points_used.push_back(level.points_after_reduction.empty()
                                      ? static_cast<int32_t>(level.points.size())
                                      : level.points_after_reduction.back());
      level_width.push_back(level.width);
      level_height.push_back(level.height);
    }
    info.num_levels = model.num_levels();
    info.angle_start = model.angle_start;
    info.angle_extent = model.angle_extent;
    info.angle_step = model.angle_step;
    info.min_contrast = model.min_contrast;
    info.contrast = model.contrast;
    info.origin_row = model.origin_row;
    info.origin_column = model.origin_column;
    info.level_count = static_cast<int32_t>(model.levels.size());
    info.level_points = level_points.data();
    info.level_points_used = level_points_used.data();
    info.level_width = level_width.data();
    info.level_height = level_height.data();
    info.angle_step_count = static_cast<double>(model.angle_count);
  }
};

sm::GrayImage to_image(const uint8_t* pixels, int32_t width, int32_t height,
                       int32_t stride) {
  sm::GrayImage image(width, height);
  if (pixels == nullptr) return image;
  if (stride == 0) stride = width;
  for (int row = 0; row < height; ++row)
    std::memcpy(image.data.data() + static_cast<size_t>(row) * width,
                pixels + static_cast<size_t>(row) * stride,
                static_cast<size_t>(width));
  return image;
}

struct PooledSceneGuard {
  std::unique_ptr<sm::ScenePyramid> ptr;

  static std::mutex& pool_mutex() {
    static std::mutex* mu = new std::mutex();
    return *mu;
  }
  static std::vector<std::unique_ptr<sm::ScenePyramid>>& pool_vec() {
    static auto* vec = new std::vector<std::unique_ptr<sm::ScenePyramid>>();
    return *vec;
  }

  PooledSceneGuard() {
    std::lock_guard<std::mutex> lk(pool_mutex());
    auto& vec = pool_vec();
    if (!vec.empty()) {
      ptr = std::move(vec.back());
      vec.pop_back();
    } else {
      ptr.reset(new sm::ScenePyramid());
    }
  }

  ~PooledSceneGuard() {
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(pool_mutex());
    auto& vec = pool_vec();
    if (vec.size() < 4) {
      vec.push_back(std::move(ptr));
    }
  }
};

}  // namespace

extern "C" {

void sm_default_create_params(SmCreateParams* params) {
  if (params == nullptr) return;
  std::memset(params, 0, sizeof(*params));
  params->num_levels = 0;                 // 'auto'
  params->angle_start = 0.0;
  params->angle_extent = 6.283185307179586;
  params->angle_step_mode = SM_ANGLE_STEP_AUTO;
  params->optimization = SM_OPTIMIZE_AUTO;
  params->metric = SM_METRIC_USE_POLARITY;
  params->contrast = 0.0;                 // 'auto'
  params->min_contrast = 0.0;             // 'auto'
}

void sm_default_find_params(SmFindParams* params) {
  if (params == nullptr) return;
  std::memset(params, 0, sizeof(*params));
  params->angle_start = 0.0;
  params->angle_extent = 6.283185307179586;
  params->min_score = 0.5;
  params->num_matches = 0;
  params->max_overlap = 0.5;
  params->sub_pixel = SM_SUBPIXEL_LEAST_SQUARES;
  params->num_levels = 0;
  params->greediness = 0.5;
  params->scale_min = 1.0;
  params->scale_max = 1.0;
  params->scale_step = 0.0;
  params->row_scale_min = 1.0;
  params->row_scale_max = 1.0;
  params->row_scale_step = 0.0;
  params->col_scale_min = 1.0;
  params->col_scale_max = 1.0;
  params->col_scale_step = 0.0;
}

int32_t sm_create_model_with_mask(const uint8_t* pixels, int32_t width,
                                  int32_t height, int32_t stride,
                                  const uint8_t* mask, int32_t mask_stride,
                                  int32_t roi_row1, int32_t roi_col1,
                                  int32_t roi_row2, int32_t roi_col2,
                                  const SmCreateParams* params,
                                  void** out_model) {
  if (pixels == nullptr || out_model == nullptr || width <= 0 || height <= 0)
    return SM_ERR_ARGUMENT;
  *out_model = nullptr;
  const sm::GrayImage image = to_image(pixels, width, height, stride);
  if (image.width < 8 || image.height < 8) return SM_ERR_IMAGE;

  std::vector<uint8_t> tight_mask;
  sm::ModelBuildOptions options;
  if (params != nullptr) options.params = *params;
  options.roi_row1 = roi_row1;
  options.roi_col1 = roi_col1;
  options.roi_row2 = roi_row2;
  options.roi_col2 = roi_col2;
  if (mask != nullptr) {
    const int mstride = mask_stride > 0 ? mask_stride : width;
    if (mstride < width) return SM_ERR_ARGUMENT;
    tight_mask.resize(static_cast<size_t>(width) * height);
    for (int r = 0; r < height; ++r) {
      std::memcpy(tight_mask.data() + static_cast<size_t>(r) * width,
                  mask + static_cast<size_t>(r) * mstride,
                  static_cast<size_t>(width));
    }
    options.domain = tight_mask.data();
  }

  auto* handle = new (std::nothrow) ModelHandle();
  if (handle == nullptr) return SM_ERR_NO_MEMORY;
  const int status = sm::build_model(image, options, &handle->model);
  if (status != SM_OK) {
    delete handle;
    return status;
  }
  handle->refresh_info();
  *out_model = handle;
  return SM_OK;
}

int32_t sm_create_model(const uint8_t* pixels, int32_t width, int32_t height,
                        int32_t stride, int32_t roi_row1, int32_t roi_col1,
                        int32_t roi_row2, int32_t roi_col2,
                        const SmCreateParams* params, void** out_model) {
  return sm_create_model_with_mask(pixels, width, height, stride, nullptr, 0,
                                   roi_row1, roi_col1, roi_row2, roi_col2,
                                   params, out_model);
}



int32_t sm_create_model_from_contour(const SmContourPoint* points, int32_t count,
                                     int32_t num_levels,
                                     const SmCreateParams* params,
                                     void** out_model) {
  if (points == nullptr || count <= 0 || out_model == nullptr)
    return SM_ERR_ARGUMENT;
  *out_model = nullptr;
  std::vector<sm::ModelPoint> model_points;
  model_points.reserve(static_cast<size_t>(count));
  for (int32_t i = 0; i < count; ++i) {
    sm::ModelPoint point;
    point.x = static_cast<float>(points[i].column);
    point.y = static_cast<float>(points[i].row);
    const double norm = std::sqrt(points[i].nx * points[i].nx +
                                  points[i].ny * points[i].ny);
    if (norm > 0) {
      point.nx = static_cast<float>(points[i].nx / norm);
      point.ny = static_cast<float>(points[i].ny / norm);
    } else {
      point.nx = 1.0f;
      point.ny = 0.0f;
    }
    point.weight = 1.0f;
    model_points.push_back(point);
  }
  double angle_step = 0.0;
  double angle_extent = 6.283185307179586;
  if (params != nullptr) {
    if (params->angle_step_mode == SM_ANGLE_STEP_VALUE) angle_step = params->angle_step;
    if (params->angle_extent > 0) angle_extent = params->angle_extent;
  }
  if (angle_step <= 0) {
    double ref_x = 0.0;
    double ref_y = 0.0;
    if (params != nullptr && params->contour_reference == 1) {
      double min_x = static_cast<double>(model_points[0].x);
      double max_x = min_x;
      double min_y = static_cast<double>(model_points[0].y);
      double max_y = min_y;
      for (const sm::ModelPoint& point : model_points) {
        min_x = std::min(min_x, static_cast<double>(point.x));
        max_x = std::max(max_x, static_cast<double>(point.x));
        min_y = std::min(min_y, static_cast<double>(point.y));
        max_y = std::max(max_y, static_cast<double>(point.y));
      }
      ref_x = 0.5 * (min_x + max_x);
      ref_y = 0.5 * (min_y + max_y);
    } else {
      for (const sm::ModelPoint& point : model_points) {
        ref_x += point.x;
        ref_y += point.y;
      }
      ref_x /= static_cast<double>(model_points.size());
      ref_y /= static_cast<double>(model_points.size());
    }
    double radius = 0;
    for (const sm::ModelPoint& point : model_points) {
      const double dx = static_cast<double>(point.x) - ref_x;
      const double dy = static_cast<double>(point.y) - ref_y;
      radius = std::max(radius,
                        std::sqrt(dx * dx + dy * dy));
    }
    angle_step = sm::auto_angle_step(radius);
  }
  auto* handle = new (std::nothrow) ModelHandle();
  if (handle == nullptr) return SM_ERR_NO_MEMORY;
  const int status = sm::build_model_from_points(
      model_points, num_levels, angle_step, angle_extent, &handle->model,
      params != nullptr ? params->contour_reference : 0);
  if (status != SM_OK) {
    delete handle;
    return status;
  }
  if (params != nullptr)
    handle->model.metric = static_cast<SmMetric>(params->metric);
  handle->refresh_info();
  *out_model = handle;
  return SM_OK;
}

int32_t sm_find_model(void* model, const uint8_t* pixels, int32_t width,
                      int32_t height, int32_t stride,
                      const SmFindParams* params, SmMatch* out_matches,
                      int32_t max_matches, int32_t* out_count) {
  if (model == nullptr || pixels == nullptr || out_count == nullptr)
    return SM_ERR_ARGUMENT;
  *out_count = 0;
  auto* handle = static_cast<ModelHandle*>(model);
  if (handle->model.num_levels() == 0) return SM_ERR_MODEL_TOO_SMALL;

  PooledSceneGuard scene_ws;
  // Deep sweeps need extra scene-only levels. Preserve their existing limit,
  // while ordinary scenes need only model levels (and the two-level fallback).
  const bool deep_scene = static_cast<int64_t>(width) * height >= 2000000 ||
                          std::getenv("SM_SWEEP_DEPTH") != nullptr;
  const int min_contour_levels =
      handle->model.from_contour && !handle->model.levels.empty() &&
              std::min(handle->model.levels[0].width,
                       handle->model.levels[0].height) >= 160
          ? 5
          : 2;
  const int scene_levels = deep_scene
      ? std::max(8, handle->model.num_levels() + 1)
      : std::max(min_contour_levels, handle->model.num_levels());
  sm::build_scene_pyramid_into(pixels, width, height, stride,
                               scene_levels,
                               scene_ws.ptr.get());
  const sm::ScenePyramid& scene = *scene_ws.ptr;

  sm::FindOptions options;
  if (params != nullptr) {
    options.scale_min = params->scale_min;
    options.scale_max = params->scale_max;
    options.scale_step = params->scale_step;
    options.row_scale_min = params->row_scale_min;
    options.row_scale_max = params->row_scale_max;
    options.row_scale_step = params->row_scale_step;
    options.col_scale_min = params->col_scale_min;
    options.col_scale_max = params->col_scale_max;
    options.col_scale_step = params->col_scale_step;
    options.angle_start = params->angle_start;
    options.angle_extent = params->angle_extent;
    options.min_score = params->min_score;
    options.num_matches = params->num_matches;
    options.max_overlap = params->max_overlap;
    options.sub_pixel = params->sub_pixel;
    options.num_levels = params->num_levels;
    options.greediness = params->greediness;
  }
  const std::vector<sm::FoundPose> found =
      sm::find_shape_model(handle->model, scene, options);

  const int32_t written = out_matches == nullptr
                              ? 0
                              : std::min<int32_t>(max_matches,
                                                  static_cast<int32_t>(found.size()));
  for (int32_t i = 0; i < written; ++i) {
    out_matches[i].row = found[static_cast<size_t>(i)].row;
    out_matches[i].column = found[static_cast<size_t>(i)].column;
    out_matches[i].angle = found[static_cast<size_t>(i)].angle;
    out_matches[i].score = found[static_cast<size_t>(i)].score;
    // `scale` is the uniform scale; for an aniso result it carries the geometric
    // mean of the two, so the field stays meaningful either way.
    const sm::FoundPose& pose = found[static_cast<size_t>(i)];
    out_matches[i].scale = std::sqrt(pose.row_scale * pose.col_scale);
    out_matches[i].row_scale = found[static_cast<size_t>(i)].row_scale;
    out_matches[i].col_scale = found[static_cast<size_t>(i)].col_scale;
  }
  *out_count = written;
  return SM_OK;
}

void sm_free_model(void* model) {
  delete static_cast<ModelHandle*>(model);
}

int32_t sm_get_model_info(void* model, SmModelInfo* info) {
  if (model == nullptr || info == nullptr) return SM_ERR_ARGUMENT;
  auto* handle = static_cast<ModelHandle*>(model);
  handle->refresh_info();
  *info = handle->info;
  return SM_OK;
}

int32_t sm_get_model_contours(void* model, SmContourPoint* out_points,
                              int32_t* out_contour_ids, int32_t max_points,
                              int32_t* out_count) {
  if (model == nullptr || out_count == nullptr) return SM_ERR_ARGUMENT;
  auto* handle = static_cast<ModelHandle*>(model);
  if (handle->model.levels.empty()) {
    *out_count = 0;
    return SM_OK;
  }
  const std::vector<sm::ModelPoint>& src_pts =
      !handle->model.export_contours.empty()
          ? handle->model.export_contours
          : handle->model.levels[0].points;
  const int32_t total = static_cast<int32_t>(src_pts.size());
  if (out_points == nullptr) {
    *out_count = total;
    return SM_OK;
  }
  const int32_t n = std::min(total, std::max(0, max_points));
  const bool has_ids =
      handle->model.level0_contour_ids.size() == src_pts.size();
  const double ox = handle->model.origin_column;
  const double oy = handle->model.origin_row;
  for (int32_t i = 0; i < n; ++i) {
    const sm::ModelPoint& pt = src_pts[static_cast<size_t>(i)];
    out_points[i].row = static_cast<double>(pt.y) + oy;
    out_points[i].column = static_cast<double>(pt.x) + ox;
    out_points[i].nx = static_cast<double>(pt.nx);
    out_points[i].ny = static_cast<double>(pt.ny);
    if (out_contour_ids != nullptr) {
      out_contour_ids[i] =
          has_ids ? handle->model.level0_contour_ids[static_cast<size_t>(i)] : 0;
    }
  }
  *out_count = n;
  return SM_OK;
}

double sm_auto_angle_step(double max_radius) {
  return sm::auto_angle_step(max_radius);
}

const char* sm_version(void) { return "shapematch 0.1 (HALCON 24.11 compatible)"; }

}  // extern "C"
