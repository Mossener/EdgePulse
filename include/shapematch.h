// shapematch — HALCON-compatible shape-based matching core.
//
// Public C ABI (stable, P/Invoke-friendly for the C# layer) plus the internal
// C++ interface used by the tools in this repository.
//
// Parameter names and semantics intentionally mirror HALCON's
// create_shape_model / find_shape_model so that a caller can swap one for the
// other without re-tuning.

#ifndef SHAPEMATCH_H
#define SHAPEMATCH_H

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#  define SM_EXPORT __declspec(dllexport)
#else
#  define SM_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/// Result codes. 0 is success; every failure is negative.
enum SmStatus {
  SM_OK = 0,
  SM_ERR_ARGUMENT = -1,
  SM_ERR_IMAGE = -2,
  SM_ERR_MODEL_TOO_SMALL = -3,
  SM_ERR_NO_MEMORY = -4,
  SM_ERR_LEVELS = -5,
  SM_ERR_INTERNAL = -6,
};

/// Angle-step selection: 0 uses HALCON's 'auto' derivation, 1 uses the value.
enum SmAngleStepMode {
  SM_ANGLE_STEP_AUTO = 0,
  SM_ANGLE_STEP_VALUE = 1,
};

/// Polarity handling, matching HALCON's Metric values.
enum SmMetric {
  SM_METRIC_USE_POLARITY = 0,          // 'use_polarity'
  SM_METRIC_IGNORE_GLOBAL_POLARITY = 1, // 'ignore_global_polarity'
  SM_METRIC_IGNORE_LOCAL_POLARITY = 2,  // 'ignore_local_polarity'
};

/// Sub-pixel refinement, matching HALCON's SubPixel values.
enum SmSubPixel {
  SM_SUBPIXEL_NONE = 0,
  SM_SUBPIXEL_INTERPOLATION = 1,
  SM_SUBPIXEL_LEAST_SQUARES = 2,
};

/// Point reduction, matching HALCON's Optimization values.
enum SmOptimization {
  SM_OPTIMIZE_AUTO = 0,
  SM_OPTIMIZE_NONE = 1,
  SM_OPTIMIZE_LOW = 2,
  SM_OPTIMIZE_MEDIUM = 3,
  SM_OPTIMIZE_HIGH = 4,
};

typedef struct SmCreateParams {
  int32_t num_levels;        ///< 0 = 'auto'
  double angle_start;        ///< radians
  double angle_extent;       ///< radians
  int32_t angle_step_mode;   ///< SmAngleStepMode
  double angle_step;         ///< radians, used when mode == SM_ANGLE_STEP_VALUE
  int32_t optimization;      ///< SmOptimization
  int32_t metric;            ///< SmMetric
  double contrast;           ///< 0 = 'auto'; otherwise the hysteresis high threshold
  double min_contrast;       ///< 0 = 'auto'; otherwise the hysteresis low threshold
  /// Reference point of a CONTOUR-built model (sm_create_model_from_contour):
  /// 0 = centroid of the supplied points (default), 1 = centre of their bounding box,
  /// which is what HALCON's create_shape_model_xld uses -- measured to match its
  /// reported pose to 0.0013 px, where the centroid convention differs by ~9 px.
  int32_t contour_reference;
} SmCreateParams;

typedef struct SmFindParams {
  double angle_start;   ///< radians
  double angle_extent;  ///< radians
  double min_score;     ///< 0..1
  int32_t num_matches;  ///< 0 = all
  double max_overlap;   ///< 0..1
  int32_t sub_pixel;    ///< SmSubPixel
  int32_t num_levels;   ///< 0 = all levels stored in the model
  double greediness;    ///< 0..1
  /// Scale search range, HALCON's find_scaled_shape_model. scale_step == 0 keeps
  /// the unscaled behaviour exactly.
  double scale_min;
  double scale_max;
  double scale_step;
  /// Aniso search (create_aniso_shape_model equivalent): independent row and column
  /// scaling. A step of 0 disables it.
  double row_scale_min;
  double row_scale_max;
  double row_scale_step;
  double col_scale_min;
  double col_scale_max;
  double col_scale_step;
} SmFindParams;

typedef struct SmMatch {
  double row;    ///< image row of the model reference point
  double column; ///< image column of the model reference point
  double angle;  ///< radians
  double score;  ///< 0..1 similarity
  double scale;  ///< uniform scale (1.0 when no scale search was requested)
  double row_scale;  ///< aniso row scale (equals scale when uniform)
  double col_scale;  ///< aniso column scale
} SmMatch;

/// Diagnostics for golden-data comparison against HALCON.
typedef struct SmModelInfo {
  int32_t num_levels;
  double angle_start;
  double angle_extent;
  double angle_step;
  double min_contrast;   ///< resolved value
  double contrast;       ///< resolved value
  double origin_row;     ///< model reference point in template coordinates
  double origin_column;
  int32_t level_count;               ///< number of levels actually built
  const int32_t* level_points;       ///< points per built level (level_count entries)
  const int32_t* level_points_used;  ///< points per level after reduction
  const int32_t* level_width;
  const int32_t* level_height;
  double angle_step_count;           ///< number of discrete angles
} SmModelInfo;

void sm_default_create_params(SmCreateParams* params);
void sm_default_find_params(SmFindParams* params);

/// Builds a model from a single-channel 8-bit image.
/// roi: inclusive row/column rectangle; pass all four as -1 for the full image.
SM_EXPORT int32_t sm_create_model(const uint8_t* pixels, int32_t width,
                                  int32_t height, int32_t stride, int32_t roi_row1,
                                  int32_t roi_col1, int32_t roi_row2,
                                  int32_t roi_col2, const SmCreateParams* params,
                                  void** out_model);

/// Builds a model from a single-channel 8-bit image with an optional arbitrary
/// ROI mask (`mask`: non-zero pixels are included, zero pixels are excluded;
/// `mask_stride` <= 0 defaults to `width`). The mask is intersected with the
/// inclusive ROI rectangle (`-1,-1,-1,-1` for full image). Passing `mask == NULL`
/// behaves identically to `sm_create_model`.
SM_EXPORT int32_t sm_create_model_with_mask(
    const uint8_t* pixels, int32_t width, int32_t height, int32_t stride,
    const uint8_t* mask, int32_t mask_stride, int32_t roi_row1, int32_t roi_col1,
    int32_t roi_row2, int32_t roi_col2, const SmCreateParams* params,
    void** out_model);

/// Searches the model in a single-channel 8-bit image.
/// out_matches may be null when out_count alone is wanted.
SM_EXPORT /// One contour point of a model supplied by the caller (xld-style input).
/// `nx`/`ny` are the unit edge normal in (x, y) = (column, row) coordinates, i.e. the
/// TRUE perpendicular of the local tangent: for a tangent (dx, dy) that is (-dy, dx)
/// or its negative. A reflection such as (-dy_as_row, dx_as_col) silently makes every
/// direction wrong and the model scores ~0.1 instead of ~1.0.
typedef struct SmContourPoint {
  double row;  ///< template coordinates
  double column;
  double nx;   ///< unit edge normal, x component
  double ny;   ///< unit edge normal, y component
} SmContourPoint;

/// Builds a model directly from contour points instead of from a template image:
/// the equivalent of create_shape_model_xld. The reference point is the centroid of
/// the supplied points, and pyramid levels keep every 2^level-th point (with the
/// coordinates divided by 2^level, so they live in that level's frame).
///
/// Verified against our image-built model: on the 0 deg synthetic scene the contour
/// model's reference lands exactly where the rotation maps it (237.4844/328.4688
/// against a predicted 237.48/328.47) with a score of 0.997.
int32_t sm_create_model_from_contour(const SmContourPoint* points, int32_t count,
                                     int32_t num_levels,
                                     const SmCreateParams* params,
                                     void** out_model);

int32_t sm_find_model(void* model, const uint8_t* pixels,
                                int32_t width, int32_t height, int32_t stride,
                                const SmFindParams* params, SmMatch* out_matches,
                                int32_t max_matches, int32_t* out_count);

SM_EXPORT void sm_free_model(void* model);

/// Fills `info` with pointers that stay valid until the model is freed.
SM_EXPORT int32_t sm_get_model_info(void* model, SmModelInfo* info);

/// Exports the cleaned, ordered model contour points at pyramid level 0
/// (in template coordinates, with unit edge normals).
/// `out_contour_ids` (optional, may be NULL) receives the 0-based contour
/// index for each point so callers can render continuous polylines.
/// Pass `out_points == NULL` to query the total point count in `out_count`.
SM_EXPORT int32_t sm_get_model_contours(void* model,
                                        SmContourPoint* out_points,
                                        int32_t* out_contour_ids,
                                        int32_t max_points,
                                        int32_t* out_count);

/// Reference implementation of HALCON's 'auto' angle step for a model whose
/// furthest point is `max_radius` pixels from the reference point.
SM_EXPORT double sm_auto_angle_step(double max_radius);

SM_EXPORT const char* sm_version(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SHAPEMATCH_H
