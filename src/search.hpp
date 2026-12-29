// Search: coarse-to-fine shape matching with per-level candidate lists.
//
// Tracking a single peak per level (the first implementation) loses instances:
// on the shipped green-dots pair the coarse level kept 21 points, settled on the
// wrong dot and never recovered, reporting 0.783 where the model actually scores
// 0.890. Keeping the top-K candidates at every level and refining all of them
// fixes that and matches HALCON's ability to return several instances.

#ifndef SM_SEARCH_HPP
#define SM_SEARCH_HPP

#include <vector>

#include "model.hpp"
#include "shapematch.h"

namespace sm {

struct FindOptions {
  double angle_start = 0.0;
  double angle_extent = 0.0;
  double min_score = 0.5;
  int num_matches = 0;  ///< 0 = all
  double max_overlap = 0.5;
  int sub_pixel = SM_SUBPIXEL_NONE;
  int num_levels = 0;  ///< 0 = every level in the model
  double greediness = 0.5;
  int candidates_per_level = 6;  ///< top-K tracked between levels
  /// Retry-only dense angle sampling in the coarse sweep (0-hit fallback).
  bool dense_sweep_angles = false;
  /// Retry-only: restore discrete level scale search after a GN-scale fast path.
  bool retry_dense_scale = false;
  /// Scale search range, matching HALCON's create/find_scaled_shape_model. A step
  /// of 0 means "no scaling" and keeps the search exactly as before.
  double scale_min = 1.0;
  double scale_max = 1.0;
  double scale_step = 0.0;
  /// Aniso search (create_aniso_shape_model equivalent): independent row and
  /// column scaling. A step of 0 disables it, leaving the uniform-scale behaviour.
  double row_scale_min = 1.0;
  double row_scale_max = 1.0;
  double row_scale_step = 0.0;
  double col_scale_min = 1.0;
  double col_scale_max = 1.0;
  double col_scale_step = 0.0;
};

struct FoundPose {
  double row = 0;
  double column = 0;
  double angle = 0;
  double score = 0;
  double scale = 1.0;
  double row_scale = 1.0;
  double col_scale = 1.0;
};

/// Distribution of the per-point similarities at a pose. Used to work out what
/// statistic HALCON publishes as its score: its reported values sit 0.005-0.09
/// BELOW our mean, and the gap grows as the match degrades.
struct SimilarityStats {
  int count = 0;
  double mean = 0;
  /// mean of max(0,cos)^k, filled only when SM_SCORE_POWER != 1 (0 otherwise).
  double powered_mean = 0;
  std::vector<double> thresholds;
  std::vector<double> means_after_zeroing;
  std::vector<double> fractions_below;
  /// Candidate statistics, printed so one can be matched against HALCON's number.
  double vector_sum_ratio = 0;   ///< |sum g| / sum |g|
  double magnitude_weighted = 0; ///< sum(max(0,cos)*|g|) / sum |g|
  double unnormalised = 0;       ///< sum(max(0, g.d)) / sum |g|
  double median = 0;
};

/// Mean squared distance in both directions between the transformed model points
/// and the scene's edge points. Our refinement minimises only model->scene, so a
/// systematic normal offset of the scene's edges (measured -0.16 px at 45 deg on
/// a rotated copy) pushes the pose; HALCON may minimise the symmetric cost.
struct BidirectionalCost {
  double model_to_scene = 0;
  double scene_to_model = 0;
  int model_points_used = 0;
  int scene_points_used = 0;
};

BidirectionalCost bidirectional_cost(const ShapeModel& model,
                                     const ScenePyramid& scene, double row,
                                     double column, double angle);

/// Per-point direction agreement at one pose, plus the mean similarity restricted to
/// the points with the smallest angular errors.
struct AngleReport {
  int count = 0;
  double mean_error_deg = 0;
  int over_10 = 0;
  int over_30 = 0;
  std::vector<double> kept_fractions;
  std::vector<double> scores;
  std::vector<int> kept_counts;
  /// The ten worst points: error in degrees and their model coordinates.
  std::vector<double> worst_errors;
  std::vector<double> worst_x;
  std::vector<double> worst_y;
};

AngleReport angle_report(const ShapeModel& model, const ScenePyramid& scene,
                         double row, double column, double angle);

/// Sets the per-point exponent used by similarity_stats (1 = the shipped definition).
/// Exists so a single process can sweep several exponents.
void set_score_power(double power);

/// The exact nearest-neighbour cost used by the sub-pixel refinement: the mean squared
/// distance from the model points to the nearest edge points at a pose. Exposed so a
/// diagnostic can compare what the refinement minimises against what the similarity
/// maximises.
double nn_objective_value(const ShapeModel& model, const ScenePyramid& scene,
                          double row, double column, double angle, double row_scale,
                          double col_scale);

SimilarityStats similarity_stats(const ShapeModel& model,
                                 const ScenePyramid& scene, double row,
                                 double column, double angle);

/// Full search. Results are sorted by descending score.
std::vector<FoundPose> find_shape_model(const ShapeModel& model,
                                        const ScenePyramid& scene,
                                        const FindOptions& options);

/// Score at one pose with a precomputed scene pyramid (convenience wrapper).
double score_pose(const ShapeModel& model, const ScenePyramid& scene, int level,
                  double row, double column, double angle, double min_score);

/// Runs one sub-pixel refinement stage starting from an explicit pose. Used to
/// separate "the refinement is biased" from "the search landed badly": starting
/// from the analytic truth must leave the pose (nearly) unchanged.
FoundPose refine_pose(const ShapeModel& model, const ScenePyramid& scene,
                      double row, double column, double angle, int sub_pixel);

/// Diagnostics at one explicit pose: distances from the transformed model points
/// to the nearest scene edge points, signed along the model normal. A non-zero
/// mean at the analytic truth pose means the model and the scene edges disagree
/// systematically (which is what biases every pose estimate).
struct PoseResiduals {
  int matched = 0;
  double mean_signed = 0;   ///< average signed normal distance
  double mean_absolute = 0; ///< average |distance|
  double p90_absolute = 0;
  double mean_squared = 0;   ///< average squared signed normal distance
};

PoseResiduals pose_residuals(const ShapeModel& model, const ScenePyramid& scene,
                             double row, double column, double angle,
                             double search_radius);

}  // namespace sm

#endif  // SM_SEARCH_HPP



