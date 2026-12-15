// Shape model: pyramid, model points with gradient directions, and the
// HALCON-compatible similarity measure.
//
// The measure follows the shape-based-matching formulation HALCON uses
// (Steger): the score of a pose is the mean over model points of the normalised
// dot product between the rotated model gradient direction and the image
// gradient direction at the transformed point, clamped at zero so that
// clutter and partial occlusion degrade the score instead of inverting it.

#ifndef SM_MODEL_HPP
#define SM_MODEL_HPP

#include <cstdint>
#include <vector>

#include "image.hpp"
#include "shapematch.h"

namespace sm {

struct ModelPoint {
  float x = 0;   ///< column offset from the reference point, level coordinates
  float y = 0;   ///< row offset
  float nx = 0;  ///< unit gradient direction, x component
  float ny = 0;  ///< unit gradient direction, y component
  float weight = 1.0f;
};

struct ModelLevel {
  int width = 0;
  int height = 0;
  std::vector<ModelPoint> points;
  std::vector<int32_t> points_after_reduction;  ///< diagnostics only
  /// Structure-of-arrays copies of `points`, for the AVX2 scoring kernel.
  std::vector<float> sx, sy, snx, sny;
};

struct ShapeModel {
  uint64_t id = 0;  ///< unique monotonic id (prevents pointer-reuse ABA in caches)
  std::vector<ModelLevel> levels;
  /// Reduced level-0 view used only by contour-model local search.  `levels[0]`
  /// remains complete so model-info and final acceptance retain the full point set.
  ModelLevel fast_level0;
  double origin_row = 0;     ///< reference point in template coordinates
  double origin_column = 0;
  double angle_start = 0;
  double angle_extent = 0;
  double angle_step = 0;
  int angle_count = 0;
  double contrast = 0;
  double min_contrast = 0;
  SmMetric metric = SM_METRIC_USE_POLARITY;
  SmOptimization optimization = SM_OPTIMIZE_AUTO;
  /// True only for models supplied through sm_create_model_from_contour.  This is
  /// deliberately an internal C++ flag; the public ABI and SmModelInfo remain
  /// unchanged.  It gates the contour-only polarity fallback in search.cpp.
  bool from_contour = false;
  /// Level-0 connected contour components recovered from the shuffled input
  /// points.  Components smaller than the minimum support size are omitted.
  std::vector<std::vector<int>> contour_components;
  /// 0-based continuous contour id for each point in export_contours (or
  /// levels[0].points when export_contours is empty), allowing UI callers to
  /// render clean continuous polylines without disturbing shuffled matching order.
  std::vector<ModelPoint> export_contours;
  std::vector<int32_t> level0_contour_ids;

  int num_levels() const { return static_cast<int>(levels.size()); }
};

struct ModelBuildOptions {
  SmCreateParams params{};
  int roi_row1 = -1;
  int roi_col1 = -1;
  int roi_row2 = -1;
  int roi_col2 = -1;
  const uint8_t* domain = nullptr;  ///< optional width*height mask, non-zero = inside
  /// Minimum distance between kept model points (0 = keep every point). HALCON's
  /// Optimization='auto' reduces the candidate set into a spread subset, which
  /// is why its scores are computed over far fewer points than
  /// inspect_shape_model reports.
  double reduce_spacing = 0.0;
  /// Quantise model point positions to whole pixels (their directions are then
  /// taken at the rounded position). HALCON rotates integer model points, which
  /// costs up to ~0.7 px of alignment at large rotation angles.
  bool round_positions = false;
  /// Link edge points into contours and re-localise them on a fitted line,
  /// cancelling the curvature bias of the per-point parabolic fit.
  bool use_contour_refinement = false;
  /// Resample the linked contours at this spacing in pixels (> 0 enables it).
  /// Tests whether HALCON's matching model is denser than the 1285 contour points
  /// its API reports: extra points would drag its mean score below ours.
  float resample_step = 0.0f;
  /// Quantise the stored model directions to this many equally spaced angles
  /// (0 = keep the measured direction). HALCON scores a PIXEL-EXACT copy 0.9952
  /// where our measure gives exactly 1.0, and a mean cosine of 1 - (pi/N)^2/6
  /// reaches 0.9952 at N ~ 18, so a coarse direction table is one candidate.
  /// Set with SM_DIR_BINS.
  int direction_bins = 0;
};


/// AVX2 distance-transform objective (mean squared bilinear DT sample over the
/// transformed model points). Returns -1.0 when the AVX2 path is unavailable, so
/// callers fall back to the scalar loop.
double dt_objective_simd(const ModelLevel& level,
                         const std::vector<float>& distance, int width,
                         int height, double cos_a, double sin_a, double row_scale,
                         double col_scale, double target_row, double target_col);

/// Builds a model from an explicit contour: the supplied points ARE the model, with
/// the pyramid levels keeping every 2^level-th point and dividing the coordinates by
/// 2^level so they live in that level's frame. Exposed as
/// sm_create_model_from_contour (the create_shape_model_xld equivalent); validated by
/// a self-match (0.997) and an exact 0 deg scene reference.
int build_model_from_points(const std::vector<ModelPoint>& points, int num_levels,
                            double angle_step, double angle_extent,
                            ShapeModel* model, int reference_mode = 0);
// reference_mode: 0 = centroid of the points (our default), 1 = centre of their
// bounding box, which is what HALCON's create_shape_model_xld uses (measured: its
// reference sits at the bbox centre to 0.02 px, while the point centroid is 5/8 px
// away). Mode 1 makes the contour model drop-in compatible with HALCON's poses.

/// Builds a model; returns false with a status code on failure.
int build_model(const GrayImage& image, const ModelBuildOptions& options,
                ShapeModel* model);

/// Number of pyramid levels HALCON's 'auto' would choose for this extent.
int auto_levels(int width, int height);

/// HALCON's 'auto' angle step for a model with this maximum radius.
double auto_angle_step(double max_radius);

/// Scene side of a search: the pyramid and its gradient fields are computed
/// once per search image. Recomputing them inside the pose loop (the first
/// implementation) dominates everything: a full search on 640x482 was 18 s.
struct ScenePyramid {
  std::vector<GrayImage> images;
  std::vector<GrayImage> smoothed_images;
  std::vector<GradientField> fields;
  /// Thinned edge points of level 0, used as ICP correspondence targets for
  /// geometric sub-pixel refinement (the score surface alone is too flat to
  /// locate the pose: at the analytic truth pose our score is LOWER than at a
  /// pose 0.7 px away, so maximising it converges to the wrong place).
  std::vector<EdgePoint> edge_points;
  /// Same points as `edge_points`, split by component so a SIMD kernel can gather the
  /// coordinates of the nearest edge points (the scalar struct is ~20 bytes per random
  /// access, which is what the sub-pixel loop pays for). Mutable because they are filled
  /// lazily by ensure_nn_distance, like the other spatial indexes.
  mutable std::vector<float> edge_rows;
  mutable std::vector<float> edge_cols;

  /// Lazily built spatial index over `edge_points` (cell size 2 px). It used to be
  /// rebuilt for every candidate, which dominated the sub-pixel stage: 62 ms for
  /// two candidates on 640x482.
  mutable std::vector<std::vector<int>> nn_cells;
  mutable int nn_grid_width = 0;
  mutable int nn_grid_height = 0;
  mutable bool nn_ready = false;
  /// Lazily built Euclidean distance transform of the edge mask. Rebuilding it per
  /// candidate cost 55 ms for two candidates on 640x482.
  mutable std::vector<float> nn_distance;
  /// For every pixel, the index of the nearest EDGE POINT (into `edge_points`), taken
  /// from the nearest-feature distance transform. It replaces the per-cell lists in the
  /// sub-pixel objective: the transform is exact (verified in tools/dt_test.cpp), so the
  /// payload of the nearest mask pixel gives the exact nearest edge point with no cell
  /// scan and no gradient estimate.
  mutable std::vector<int32_t> nn_nearest;
  mutable bool nn_distance_ready = false;

  /// Per-pixel sub-pixel edge offset along the local gradient direction, from the projected gradient
  /// profile centroid. Interpolating THIS field cannot jump, unlike interpolating a nearest-edge
  /// lookup: each pixel's value comes from its own local profile. Built lazily like the other indexes.
  mutable std::vector<float> edge_offset_field;
  mutable bool edge_offset_ready = false;
  /// Summed-area table over the gradient energy of level 0, for the coarse sweep's regional pre-test.
  /// (w+1)*(h+1) entries, so a w x h block's energy is four lookups and a subtract. Built once per scene
  /// and therefore amortised across searches, like edge_offset_field above. The intent is that the sweep
  /// tests a block's energy BEFORE scoring any pose in it and skips the whole block -- all 36 angles -- when
  /// it cannot contain a target, which is the one lever that does not trade detection for speed: it can only
  /// drop regions that no scoring pass could have accepted. Measured motivation: at level 4 on a 7071x7071
  /// scene only 46 of 194,481 cells contain an edge, so 99.98% of the sweep's 7.0M poses are over emptiness.
  mutable std::vector<float> grad_energy_sat;
  mutable std::vector<float> grad_energy_row_prefix;  ///< per-scene scratch for two-pass SAT
  mutable bool grad_energy_ready = false;

  struct LevelTileState {
    int tiles_x = 0;
    int tiles_y = 0;
    bool any_ready = false;
    bool all_gx_gy_ready = false;
    bool all_mag_ready = false;
    std::vector<uint8_t> state;  // 0 = none, 1 = gx/gy ready, 2 = gx/gy/mag ready
  };
  mutable std::vector<LevelTileState> level_tiles;
  mutable int lazy_smooth_passes = 1;
  mutable bool lazy_tiles_enabled = false;
  mutable bool edges_ready = false;


  // The per-level activity integral images and their grid size were DELETED here, with build_activity and
  // footprint_has_activity below. They were written and read by nothing else, and footprint_has_activity's only
  // mention in the tree was a comment saying an activity-map skip "was tried here". The dead work measured 7.5
  // ms per call on calib_ls_17 and 12 to 13 ms on plate01, and read field.mag at every pixel of every level.

  int levels() const { return static_cast<int>(images.size()); }
};

/// Builds the spatial index once; safe to call from several threads.
void ensure_nn_grid(const ScenePyramid& scene);

/// Reports how many edge points share a grid cell. Diagnostics only.
void report_cell_occupancy(const ScenePyramid& scene);
void reset_simd_stats();
void print_simd_stats();

/// Builds the edge distance transform once; safe to call from several threads.
void ensure_nn_distance(const ScenePyramid& scene);

/// Builds the search-image pyramid and per-level gradients.
ScenePyramid build_scene_pyramid(const GrayImage& image, int levels);
void build_scene_pyramid_into(const uint8_t* pixels, int width, int height,
                              int stride, int levels, ScenePyramid* scene);
void ensure_scene_level_full(const ScenePyramid& scene, int level, bool need_mag);
void ensure_scene_level_rois(const ScenePyramid& scene, int level,
                             const int (*boxes)[4], int box_count, bool need_mag);
void ensure_scene_edges(const ScenePyramid& scene);

/// Score of one pose in [0,1] using precomputed scene gradients. `detail` may
/// be null; when non-null it receives the number of contributing points.
double score_at(const ShapeModel& model, const ScenePyramid& scene, int level,
                double row, double column, double angle, double min_score,
                double* detail = nullptr);

/// Identical to score_at but with the rotation already resolved. A coarse sweep
/// evaluates hundreds of thousands of poses with a handful of points each, where
/// two trig calls per pose dominate the whole search; this keeps behaviour
/// bit-identical while removing them.
double score_at_rotated(const ShapeModel& model, const ScenePyramid& scene,
                        int level, double cos_a, double sin_a, double row,
                        double column, double min_score);

/// Pose transform shared by scoring and refinement:
///   px = scale * (cos*x + sin*y) + col,  py = scale * (-sin*x + cos*y) + row
/// A uniform scale multiplies the rotated model coordinates and leaves the
/// gradient directions unchanged (they are rotation-only).
double score_at_transformed(const ShapeModel& model, const ScenePyramid& scene,
                            int level, double cos_a, double sin_a, double scale,
                            double row, double column, double min_score);

/// Same, with the row and column scaling resolved separately (aniso models).
/// Two poses at once with two independent gather chains, for the coarse sweep (the model
/// is small there and the single-pose loop is latency-bound on its gathers). Returns
/// false when either pose has a lane outside the sampling area.
bool score_pair_nearest_simd(const ShapeModel& model, const GradientField& field,
                             const ModelLevel& level, double cos_a0, double sin_a0,
                             double cos_a1, double sin_a1, double row_scale,
                             double col_scale, double target_row, double target_col,
                             double* score0, double* score1);

/// Same as score_at_aniso but with an explicit sampling kernel: forced_nearest 1 =
/// nearest neighbour, 0 = bilinear, -1 = automatic (the level rule). The coarse sweep
/// uses 1 to screen every pose cheaply and 0 to rescore the survivors, so the cheap
/// kernel costs no accuracy: 2 gathers per 8 points instead of 8 on the screen pass,
/// bilinear on whatever survives.
double score_at_aniso_forced(const ShapeModel& model, const ScenePyramid& scene,
                             int level, double cos_a, double sin_a,
                             double row_scale, double col_scale, double row,
                             double column, double min_score, int forced_nearest,
                             const ModelLevel* level_override = nullptr);

double score_at_aniso(const ShapeModel& model, const ScenePyramid& scene,
                      int level, double cos_a, double sin_a, double row_scale,
                      double col_scale, double row, double column,
                      double min_score,
                      const ModelLevel* level_override = nullptr);

double score_local_polarity_ridge(const ShapeModel& model, const ScenePyramid& scene,
                                  int level, double cos_a, double sin_a,
                                  double row_scale, double col_scale,
                                  double row, double column);

}  // namespace sm

#endif  // SM_MODEL_HPP

