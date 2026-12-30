#include <array>
#include <atomic>
#include <cstdlib>
#include "search.hpp"
#include "lsq_engine_scene.hpp"
#include "lsq_pose_fit.hpp"

#include <algorithm>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <tuple>
#include <cmath>
#include <cstddef>
#include <chrono>
#include <future>
#include <thread>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
// Instrumentation for the two refinement exits. Zero effect unless SM_REFINE_STATS is set.
// Moved up so the dump can read it; it counts the same thing it always did.
static std::atomic<long> g_refine_best_calls{0};
static std::atomic<long> g_refine_guard_breaks{0};
// Defined in model.cpp, where score_at lives. This is the count the HALCON reverse engineering points at: that
// side does more work per evaluation and is still far faster, so the difference has to be in how many happen.
extern std::atomic<long> sm_score_call_count;
extern std::atomic<long> sm_score_simd_count;
extern std::atomic<long> sm_score_points_count;
static std::atomic<long> g_refine_conv_breaks{0};
static std::atomic<long> g_refine_iters_used{0};
static std::array<std::atomic<long>, 9> g_refine_guard_hist{};
// How often the level-0 distance and feature transforms are actually READ. This is the question that decides
// whether building them is the right trade: the build is a fixed cost of about 175 ms after the tiling and the
// SM_ONE_DT change, and `nearest_edge_distance_squared` is documented as running only twice per candidate. If
// the reads number in the thousands rather than the millions, a full-resolution transform is being paid for to
// answer a few hundred queries -- and then the lever is to answer those queries another way, not to build it
// faster. Counted always, printed only under SM_TIMING, and never on a branch that changes a result.
static std::atomic<long> g_nn_feature_taps{0};
static std::atomic<long> g_nn_simd_calls{0};
static std::atomic<long> g_nn_simd_points{0};
static std::atomic<long> g_nn_dist_calls{0};
static std::atomic<long> g_nn_dt_taps{0};

/// Whether the read counters are maintained. Not free, and the gate is deliberately NOT SM_TIMING: with the
/// counters on, `nearest_edge_distance_squared` takes two locked read-modify-writes per call in the parallel
/// sub-pixel stage, and the `levels` stage then reads 36.2 ms against 5.2 ms without them -- a 7x distortion of
/// exactly the number the counters are meant to inform. Keeping the two instruments apart is what stops the
/// measurement from perturbing the thing it measures: SM_TIMING gives clean phases, SM_NN_COUNT gives the
/// counts, and neither run has to be read as if it were both.
bool nn_read_counting() {
  static const bool on = std::getenv("SM_NN_COUNT") != nullptr;
  return on;
}

bool refine_stats_counting() {
  static const bool on = std::getenv("SM_REFINE_STATS") != nullptr ||
                         std::getenv("SM_TIMING") != nullptr;
  return on;
}

extern "C" void sm_refine_stats_dump();
void sm_refine_stats_dump() {
  if (!std::getenv("SM_REFINE_STATS")) return;
  std::fprintf(stderr, "refine exits: guard=%ld convergence=%ld iterations-before-exit=%ld refine_best_calls=%ld\n",
               g_refine_guard_breaks.load(), g_refine_conv_breaks.load(),
               g_refine_iters_used.load(), g_refine_best_calls.load());
  std::fprintf(stderr, "objective evaluations: score_at=%ld score_simd=%ld points=%ld\n",
               sm_score_call_count.load(), sm_score_simd_count.load(),
               sm_score_points_count.load());
  std::fprintf(stderr, "guard-break at iteration:");
  for (size_t i = 0; i < g_refine_guard_hist.size(); ++i)
    std::fprintf(stderr, " %zu:%ld", i, g_refine_guard_hist[i].load());
  std::fprintf(stderr, "\n");
}

// HALCON's threshold multiplier, read from halcon.dll+0x1840d6120 = 2.965204430954. It is
// 2 x 1.4826, the median-absolute-deviation consistency constant, so the criterion it forms is a
// robust 2-sigma cut. Declared at file scope because more than one refiner uses it.
constexpr double kMadSigma = 2.965204430954;

namespace sm {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline bool ignores_polarity(const ShapeModel& model) {
  return model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY ||
         model.metric == SM_METRIC_IGNORE_LOCAL_POLARITY;
}

inline bool ignores_local_polarity(const ShapeModel& model) {
  return model.metric == SM_METRIC_IGNORE_LOCAL_POLARITY;
}

inline double local_min_magnitude(const ShapeModel& model) {
  return std::max(0.5, model.min_contrast);
}

inline double local_cone_similarity(double c) {
  return c < 0.76604444f ? 0.0 : 1.7097258f * c - 0.7097258f;
}

struct Candidate {
  double row = 0;
  double column = 0;
  double angle = 0;
  double score = 0;
  double scale = 1.0;       ///< uniform scale (scaled variant)
  double row_scale = 1.0;   ///< aniso: independent row/column scaling
  double col_scale = 1.0;
};

double candidate_score(const ShapeModel& model, const ScenePyramid& scene,
                      const Candidate& pose) {
  if (pose.row_scale != 1.0 || pose.col_scale != 1.0) {
    return score_at_aniso(model, scene, 0, std::cos(pose.angle),
                          std::sin(pose.angle), pose.row_scale,
                          pose.col_scale, pose.row, pose.column, 0.0);
  }
  return score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
}

// worker_threads() and parallel_chunks() moved to image.hpp, so that the scene build can use the same pool the
// sweep does instead of being single-threaded. Nothing else here changed: they are called by name as before.

/// FNV-1a over the raw bytes of a table. Used to prove that a reordered build produces the SAME values rather
/// than merely the same poses: the guard pose can agree while a table differs in the last bit, and this
/// session has already read a self-consistent instrument as agreement once.
unsigned long long fnv1a_bytes(const float* data, size_t count) {
  unsigned long long hash = 1469598103934665603ULL;
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(data);
  for (size_t i = 0; i < count * sizeof(float); ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

/// Stage timing, printed to stderr when SM_TIMING is set. Optimising without this
/// breakdown would be guesswork.
struct StageClock {
  double coarse = 0;
  double levels = 0;
  double subpixel = 0;
  /// Time inside the coarse sweep's scoring calls. Valid only when the sweep runs on one
  /// thread (SM_THREADS=1); with several workers the accumulation sums across them, which
  /// is why the first version of this timer was removed.
  double sweep_kernel_ns = 0;
  long long evaluations = 0;
  long long coarse_evals = 0;   // evaluations in the coarsest-level sweep + second pass
  long long level_evals = 0;    // evaluations in the level refinement loop
  /// Model points actually scored in the sweep, counted at the level that was used rather than assumed from
  /// the model's level list. Two recorded cost figures disagreed with each other and with the sweep's own
  /// arithmetic (4.9 ns/point from a 44-point level, ~14 ns/point from a cost model in model.cpp) while
  /// sweep_kernel/evaluations/points gives under 1 -- so the point count is the term nobody measured.
  long long sweep_points = 0;
  /// The coarse stage split into the phases that the ablation showed are not the pose loop. `coarse` is still
  /// the total, so the four must sum to it; if they do not, a phase was added between two laps and the split is
  /// stale rather than wrong.
  double coarse_presat = 0;  // entry -> just before the level-0 gradient-energy summed-area table
  double coarse_sat = 0;     // the summed-area table build itself
  double coarse_setup = 0;   // after that table -> just before the sweep is launched
  double coarse_sweep = 0;   // the sweep itself, including the pre-scoring filter and the kernel
  double coarse_nms = 0;     // suppression and the optional bilinear rescore after the sweep
  double coarse_polish = 0;  // the second pass over the survivors
  unsigned long long sat_hash = 0;  // FNV-1a of the gradient-energy table, under SM_TIMING only
  bool enabled = std::getenv("SM_TIMING") != nullptr;
  std::chrono::steady_clock::time_point mark = std::chrono::steady_clock::now();

  void lap(double* target) {
    if (!enabled) return;
    const auto now = std::chrono::steady_clock::now();
    *target += std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
  }
  void report() const {
    if (!enabled) return;
    // The sub-laps below consume the span that `coarse` used to hold on its own, so `coarse` is now only the
    // tail after the last sub-lap. The total is the sum; printing the field would have quietly reported a
    // coarse stage of 0.0 ms, which is exactly what the first run of this instrument did.
    const double coarse_total =
        coarse + coarse_presat + coarse_sat + coarse_setup + coarse_sweep + coarse_nms + coarse_polish;
    std::fprintf(stderr,
                 "  timing: coarse=%.1f ms levels=%.1f ms subpixel=%.1f ms "
                 "evaluations=%lld (coarse=%lld level=%lld) sweep_kernel=%.2f ms "
                 "sweep_points=%lld (%.3f ns/point, %.0f ns/eval, %lld points/eval)\n",
                 coarse_total, levels, subpixel, evaluations, coarse_evals, level_evals,
                 sweep_kernel_ns / 1e6, sweep_points,
                 sweep_points ? sweep_kernel_ns / static_cast<double>(sweep_points) : 0.0,
                 coarse_evals ? sweep_kernel_ns / static_cast<double>(coarse_evals) : 0.0,
                 coarse_evals ? sweep_points / coarse_evals : 0);
    std::fprintf(stderr,
                 "  coarse split: enter_to_sat=%.1f sat_build=%.1f setup_after_sat=%.1f sweep=%.1f "
                 "nms+rescore=%.1f polish=%.1f remainder=%.1f of %.1f ms  sat_hash=%016llx\n",
                 coarse_presat, coarse_sat, coarse_setup, coarse_sweep, coarse_nms, coarse_polish,
                 coarse, coarse_total, sat_hash);
  }
};

/// Score one pose at a known pyramid level with the rotation already resolved.
/// `score_at` recomputes cos/sin and re-resolves the level on every call, which
/// dominates a coarse sweep that evaluates hundreds of thousands of positions
/// with only a handful of points each (measured: 177 ms of the 185 ms total).
double score_level_fast(const ShapeModel& model, const GradientField& field,
                        double scale, double cos_a, double sin_a, double row,
                        double column, double min_score) {
  const int level = static_cast<int>(std::lround(std::log2(1.0 / scale)));
  if (level < 0 || level >= model.num_levels()) return 0.0;
  const ModelLevel& model_level = model.levels[static_cast<size_t>(level)];
  const int total = static_cast<int>(model_level.points.size());
  if (total == 0) return 0.0;
  const double target_row = row * scale;
  const double target_col = column * scale;
  const double absolute_sum = static_cast<double>(total) * min_score;
  const float* gx_field = field.gx.data();
  const float* gy_field = field.gy.data();
  const int width = field.width, height = field.height;
  double sum = 0.0;
  for (int i = 0; i < total; ++i) {
    const ModelPoint& point = model_level.points[static_cast<size_t>(i)];
    const double px = cos_a * point.x + sin_a * point.y + target_col;
    const double py = -sin_a * point.x + cos_a * point.y + target_row;
    if (px < 0.0 || py < 0.0 || px > width - 1.0001 || py > height - 1.0001) {
      const double remaining = static_cast<double>(total - i - 1);
      if (sum + remaining < absolute_sum) return 0.0;
      continue;
    }
    const int c0 = static_cast<int>(px), r0 = static_cast<int>(py);
    const int c1 = c0 + 1 < width ? c0 + 1 : width - 1;
    const int r1 = r0 + 1 < height ? r0 + 1 : height - 1;
    const float fc = static_cast<float>(px - c0);
    const float fr = static_cast<float>(py - r0);
    const size_t i00 = static_cast<size_t>(r0) * width + c0;
    const size_t i01 = static_cast<size_t>(r0) * width + c1;
    const size_t i10 = static_cast<size_t>(r1) * width + c0;
    const size_t i11 = static_cast<size_t>(r1) * width + c1;
    const float w00 = (1 - fr) * (1 - fc), w01 = (1 - fr) * fc;
    const float w10 = fr * (1 - fc), w11 = fr * fc;
    const float gx = gx_field[i00] * w00 + gx_field[i01] * w01 +
                     gx_field[i10] * w10 + gx_field[i11] * w11;
    const float gy = gy_field[i00] * w00 + gy_field[i01] * w01 +
                     gy_field[i10] * w10 + gy_field[i11] * w11;
    const double norm =
        std::sqrt(static_cast<double>(gx) * gx + static_cast<double>(gy) * gy);
    if (norm > 0.0) {
      const double rx = cos_a * point.nx + sin_a * point.ny;
      const double ry = -sin_a * point.nx + cos_a * point.ny;
      double similarity = (gx * rx + gy * ry) / norm;
      if (ignores_polarity(model)) {
        similarity = std::fabs(similarity);
        if (ignores_local_polarity(model) && norm < local_min_magnitude(model))
          similarity = 0.0;
        else if (ignores_local_polarity(model))
          similarity = local_cone_similarity(similarity);
      } else if (similarity < 0) {
        similarity = 0.0;
      }
      sum += similarity;
    }
    const double remaining = static_cast<double>(total - i - 1);
    if (sum + remaining < absolute_sum) return 0.0;
  }
  return sum / static_cast<double>(total);
}
inline bool sample_gradient(const GradientField& field, float row, float col,
                            float* gx, float* gy) {
  if (row < 0.0f || col < 0.0f || row > field.height - 1.0f ||
      col > field.width - 1.0f)
    return false;
  const int r0 = static_cast<int>(row), c0 = static_cast<int>(col);
  const int r1 = std::min(r0 + 1, field.height - 1);
  const int c1 = std::min(c0 + 1, field.width - 1);
  const float fr = row - static_cast<float>(r0);
  const float fc = col - static_cast<float>(c0);
  const size_t i00 = static_cast<size_t>(r0) * field.width + c0;
  const size_t i01 = static_cast<size_t>(r0) * field.width + c1;
  const size_t i10 = static_cast<size_t>(r1) * field.width + c0;
  const size_t i11 = static_cast<size_t>(r1) * field.width + c1;
  *gx = field.gx[i00] * (1 - fr) * (1 - fc) + field.gx[i01] * (1 - fr) * fc +
        field.gx[i10] * fr * (1 - fc) + field.gx[i11] * fr * fc;
  *gy = field.gy[i00] * (1 - fr) * (1 - fc) + field.gy[i01] * (1 - fr) * fc +
        field.gy[i10] * fr * (1 - fc) + field.gy[i11] * fr * fc;
  return true;
}

std::array<int, 4> compute_rotated_candidate_box(const ModelLevel& lv,
                                                 double row_lv, double col_lv,
                                                 double angle, double row_sc,
                                                 double col_sc, double da_slack,
                                                 double dsc_slack, int margin_px);

/// Structural guard used only by the contour-only polarity fallback.  It checks
/// every recovered connected contour component against the scene gradient field,
/// allowing a small normal displacement for the cross-frame edge-width change.
/// A random texture can satisfy isolated |cos| samples, but it cannot satisfy at
/// least half of every independent contour component inside the same pose.
double contour_structure_score(const ShapeModel& model, const ScenePyramid& scene,
                               double row, double column, double angle,
                               double row_scale, double col_scale) {
  if (!model.from_contour || model.contour_components.empty() ||
      scene.fields.empty() || model.levels.empty())
    return -1.0;
  const ModelLevel& level = model.levels[0];
  if (scene.lazy_tiles_enabled && !scene.level_tiles.empty()) {
    const auto box = compute_rotated_candidate_box(
        level, row, column, angle, row_scale, col_scale, 0.05, 0.1, 16);
    const int b1[1][4] = {{box[0], box[1], box[2], box[3]}};
    ensure_scene_level_rois(scene, 0, b1, 1, false);
  }
  const GradientField& field = scene.fields[0];
  if (field.width < 3 || field.height < 3) return -1.0;
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  const double min_mag = local_min_magnitude(model);
  const double offsets[] = {-1.0, -0.5, 0.0, 0.5, 1.0};
  const size_t n = level.points.size();
  if (n == 0) return -1.0;
  static thread_local std::vector<uint8_t> hits;
  hits.assign(n, 0);
  size_t quadrant_total[4] = {}, quadrant_hits[4] = {};
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
      const ModelPoint& point = level.points[i];
      const double px0 = col_scale * (cos_a * point.x + sin_a * point.y) + column;
      const double py0 = row_scale * (-sin_a * point.x + cos_a * point.y) + row;
      const double rx = cos_a * point.nx + sin_a * point.ny;
      const double ry = -sin_a * point.nx + cos_a * point.ny;
      double best = 0.0;
      for (const double offset : offsets) {
        float gx = 0.0f, gy = 0.0f;
        if (!sample_gradient(field, static_cast<float>(py0 + offset * ry),
                             static_cast<float>(px0 + offset * rx), &gx, &gy))
          continue;
        const double magnitude = std::sqrt(static_cast<double>(gx) * gx +
                                           static_cast<double>(gy) * gy);
        if (magnitude < min_mag) continue;
        const double cw = local_cone_similarity(std::fabs((gx * rx + gy * ry) / magnitude));
        if (cw <= 0.0) continue;
        const double qr = py0 + offset * ry, qc = px0 + offset * rx;
        float gx1, gy1, gx2, gy2;
        if (!sample_gradient(field, static_cast<float>(qr + rx), static_cast<float>(qc - ry), &gx1, &gy1) ||
            !sample_gradient(field, static_cast<float>(qr - rx), static_cast<float>(qc + ry), &gx2, &gy2)) continue;
        const double m1_sq = static_cast<double>(gx1) * gx1 +
                             static_cast<double>(gy1) * gy1;
        const double m2_sq = static_cast<double>(gx2) * gx2 +
                             static_cast<double>(gy2) * gy2;
        const double mag_sq = static_cast<double>(gx) * gx +
                              static_cast<double>(gy) * gy;
        const double d1 = gx * gx1 + gy * gy1;
        const double d2 = gx * gx2 + gy * gy2;
        if (m1_sq >= 0.35 * 0.35 && m2_sq >= 0.35 * 0.35 &&
            d1 > 0.0 && d2 > 0.0 &&
            d1 * d1 >= 0.49 * mag_sq * m1_sq &&
            d2 * d2 >= 0.49 * mag_sq * m2_sq)
          best = std::max(best, cw);
      }
      sum += best;
      hits[i] = best > 0.0;
      const int q = (point.x >= 0 ? 1 : 0) + (point.y >= 0 ? 2 : 0);
      ++quadrant_total[q];
      quadrant_hits[q] += hits[i];
      if ((i & 63) == 63 &&
          sum + static_cast<double>(n - 1 - i) < 0.58 * static_cast<double>(n))
        return -1.0;
  }
  if (sum / n < 0.58) {
    return -1.0;
  }
  for (const auto& component : model.contour_components) {
    if (component.size() < std::max<size_t>(16, n / 10)) continue;
    size_t supported = 0;
    for (int index : component)
      if (index >= 0 && static_cast<size_t>(index) < n) supported += hits[static_cast<size_t>(index)];
    if (static_cast<double>(supported) / component.size() < 0.35) {
      return -1.0;
    }
  }
  for (int q = 0; q < 4; ++q)
    if (quadrant_total[q] >= std::max<size_t>(8, n / 12) &&
        static_cast<double>(quadrant_hits[q]) / quadrant_total[q] < 0.25) {
      return -1.0;
    }

  struct SceneModelPoint {
    double px, py, rx, ry;
  };
  static thread_local std::vector<SceneModelPoint> scene_points;
  scene_points.clear();
  scene_points.reserve(n);
  double min_px = std::numeric_limits<double>::infinity();
  double max_px = -std::numeric_limits<double>::infinity();
  double min_py = std::numeric_limits<double>::infinity();
  double max_py = -std::numeric_limits<double>::infinity();
  for (const ModelPoint& point : level.points) {
    const double px = col_scale * (cos_a * point.x + sin_a * point.y) + column;
    const double py = row_scale * (-sin_a * point.x + cos_a * point.y) + row;
    const double rx = cos_a * point.nx + sin_a * point.ny;
    const double ry = -sin_a * point.nx + cos_a * point.ny;
    scene_points.push_back({px, py, rx, ry});
    min_px = std::min(min_px, px);
    max_px = std::max(max_px, px);
    min_py = std::min(min_py, py);
    max_py = std::max(max_py, py);
  }
  const int rmin = std::max(2, static_cast<int>(std::floor(min_py)) - 2);
  const int rmax = std::min(field.height - 3, static_cast<int>(std::floor(max_py)) + 2);
  const int cmin = std::max(2, static_cast<int>(std::floor(min_px)) - 2);
  const int cmax = std::min(field.width - 3, static_cast<int>(std::floor(max_px)) + 2);
  if (rmin <= rmax && cmin <= cmax) {
    constexpr double kCell = 3.0;
    const int cell_r0 = static_cast<int>(std::floor(static_cast<double>(rmin) / kCell)) - 1;
    const int cell_c0 = static_cast<int>(std::floor(static_cast<double>(cmin) / kCell)) - 1;
    const int cell_r1 = static_cast<int>(std::floor(static_cast<double>(rmax) / kCell)) + 1;
    const int cell_c1 = static_cast<int>(std::floor(static_cast<double>(cmax) / kCell)) + 1;
    const int grid_w = cell_c1 - cell_c0 + 1;
    const int grid_h = cell_r1 - cell_r0 + 1;
    static thread_local std::vector<int> heads;
    static thread_local std::vector<int> next;
    heads.assign(static_cast<size_t>(grid_w) * grid_h, -1);
    next.assign(scene_points.size(), -1);
    for (size_t i = 0; i < scene_points.size(); ++i) {
      const int br = static_cast<int>(std::floor(scene_points[i].py / kCell)) - cell_r0;
      const int bc = static_cast<int>(std::floor(scene_points[i].px / kCell)) - cell_c0;
      if (br >= 0 && br < grid_h && bc >= 0 && bc < grid_w) {
        const size_t bucket = static_cast<size_t>(br) * grid_w + bc;
        next[i] = heads[bucket];
        heads[bucket] = static_cast<int>(i);
      }
    }
    int scene_strong = 0;
    int scene_explained = 0;
    for (int r = rmin; r <= rmax; ++r) {
      for (int c = cmin; c <= cmax; ++c) {
        const size_t at = static_cast<size_t>(r) * field.width + c;
        const float gx = field.gx[at], gy = field.gy[at];
        const float mv2 = gx * gx + gy * gy;
        if (mv2 < 16.0f) continue;
        if (std::fabs(gx) >= std::fabs(gy)) {
          const float mv2_l = field.gx[at - 1] * field.gx[at - 1] +
                              field.gy[at - 1] * field.gy[at - 1];
          const float mv2_r = field.gx[at + 1] * field.gx[at + 1] +
                              field.gy[at + 1] * field.gy[at + 1];
          if (mv2 < mv2_l || mv2 <= mv2_r) continue;
        } else {
          const size_t up = at - static_cast<size_t>(field.width);
          const size_t down = at + static_cast<size_t>(field.width);
          const float mv2_u = field.gx[up] * field.gx[up] + field.gy[up] * field.gy[up];
          const float mv2_d = field.gx[down] * field.gx[down] + field.gy[down] * field.gy[down];
          if (mv2 < mv2_u || mv2 <= mv2_d) continue;
        }
        ++scene_strong;
        const int br0 = static_cast<int>(std::floor(static_cast<double>(r) / kCell)) - cell_r0;
        const int bc0 = static_cast<int>(std::floor(static_cast<double>(c) / kCell)) - cell_c0;
        bool explained = false;
        const double mag = std::sqrt(static_cast<double>(mv2));
        for (int dr = -1; dr <= 1 && !explained; ++dr) {
          const int br = br0 + dr;
          if (br < 0 || br >= grid_h) continue;
          for (int dc = -1; dc <= 1 && !explained; ++dc) {
            const int bc = bc0 + dc;
            if (bc < 0 || bc >= grid_w) continue;
            for (int index = heads[static_cast<size_t>(br) * grid_w + bc];
                 index >= 0; index = next[static_cast<size_t>(index)]) {
              const SceneModelPoint& point = scene_points[static_cast<size_t>(index)];
              const double dx = c - point.px, dy = r - point.py;
              if (dx * dx + dy * dy > 6.25) continue;
              if (std::fabs(gx * point.rx + gy * point.ry) < 0.76604444 * mag) continue;
              explained = true;
              break;
            }
          }
        }
        if (explained) ++scene_explained;
      }
    }
    if (scene_strong >= 200 &&
        static_cast<double>(scene_explained) < 0.22 * static_cast<double>(scene_strong))
      return -1.0;
  }
  return sum / n;
}

double normalize_angle(double angle) {
  while (angle < 0) angle += 2 * kPi;
  while (angle >= 2 * kPi) angle -= 2 * kPi;
  return angle;
}

/// Angular sampling for one pyramid level: a model point at level L is 2^L
/// pixels closer to the reference, so the step can be 2^L times coarser than the
/// level-0 step before the points move more than a pixel.
double level_angle_step(const ShapeModel& model, int level) {
  const double base = model.angle_step > 0 ? model.angle_step : kPi / 180.0;
  return base * static_cast<double>(1 << level);
}

/// Keeps the best candidate per (position, angle) neighbourhood and drops the
/// rest, so the list carries distinct instances instead of one wide peak.
void suppress(std::vector<Candidate>& candidates, double position_radius,
              double angle_radius, size_t keep, double cluster_radius = 0.0,
              size_t max_per_cluster = 0, size_t overflow_keep = 0,
              double scale_radius = 0.0) {
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  const size_t hard_cap = std::max(keep, overflow_keep);
  std::vector<Candidate> kept;
  kept.reserve(std::min(candidates.size(), hard_cap));
  const double pos_rad_sq = position_radius * position_radius;
  const bool use_clusters =
      (cluster_radius > position_radius && max_per_cluster > 0);
  const double clus_rad_sq = cluster_radius * cluster_radius;
  struct ClusterInfo {
    double row, col;
    size_t count;
  };
  std::vector<ClusterInfo> clusters;
  if (use_clusters) clusters.reserve(32);

  for (const Candidate& candidate : candidates) {
    bool duplicate = false;
    for (const Candidate& accepted : kept) {
      if (scale_radius > 0.0 &&
          std::max(std::fabs(accepted.row_scale - candidate.row_scale),
                   std::fabs(accepted.col_scale - candidate.col_scale)) > scale_radius)
        continue;
      const double dr = accepted.row - candidate.row;
      const double dc = accepted.column - candidate.column;
      if (dr * dr + dc * dc > pos_rad_sq) continue;
      double da = std::fabs(normalize_angle(accepted.angle - candidate.angle));
      if (da > kPi) da = 2 * kPi - da;
      if (da <= angle_radius) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) continue;

    if (use_clusters) {
      int cid = -1;
      for (size_t c = 0; c < clusters.size(); ++c) {
        const double dr = clusters[c].row - candidate.row;
        const double dc = clusters[c].col - candidate.column;
        if (dr * dr + dc * dc <= clus_rad_sq) {
          cid = static_cast<int>(c);
          break;
        }
      }
      if (kept.size() < keep) {
        // First `keep` (24) slots behave 100% identically to standard NMS so top instances never lose neighbours.
        if (cid >= 0) {
          ++clusters[static_cast<size_t>(cid)].count;
        } else {
          clusters.push_back({candidate.row, candidate.column, 1});
        }
        kept.push_back(candidate);
        if (kept.size() >= hard_cap) break;
      } else {
        // Overflow region: rescue distant independent clusters (up to 2 candidates per new cluster)
        // that were crowded out of the top `keep` by a dominant cluster.
        if (kept.size() >= hard_cap) break;
        if (cid >= 0) {
          if (clusters[static_cast<size_t>(cid)].count >= 2) continue;
          ++clusters[static_cast<size_t>(cid)].count;
        } else {
          clusters.push_back({candidate.row, candidate.column, 1});
        }
        kept.push_back(candidate);
        if (kept.size() >= hard_cap) break;
      }
    } else {
      kept.push_back(candidate);
      if (kept.size() >= keep) break;
    }
  }
  candidates.swap(kept);
}

std::array<int, 4> compute_rotated_candidate_box(const ModelLevel& lv,
                                                 double row_lv, double col_lv,
                                                 double angle, double row_sc,
                                                 double col_sc, double da_slack,
                                                 double dsc_slack,
                                                 int margin_px) {
  if (lv.points.empty()) {
    const int r = static_cast<int>(std::lround(row_lv));
    const int c = static_cast<int>(std::lround(col_lv));
    return {r - margin_px, c - margin_px, r + margin_px, c + margin_px};
  }
  const float ca = static_cast<float>(std::cos(angle));
  const float sa = static_cast<float>(std::sin(angle));
  float min_rx = 1e30f, max_rx = -1e30f;
  float min_ry = 1e30f, max_ry = -1e30f;
  float max_abs_rx = 0.0f, max_abs_ry = 0.0f;
  const size_t n = lv.sx.size();
  size_t i = 0;
#if defined(__AVX2__)
  if (n >= 8) {
    const __m256 vca = _mm256_set1_ps(ca);
    const __m256 vsa = _mm256_set1_ps(sa);
    const __m256 vsign = _mm256_set1_ps(-0.0f);
    __m256 vmin_x = _mm256_set1_ps(1e30f), vmax_x = _mm256_set1_ps(-1e30f);
    __m256 vmin_y = _mm256_set1_ps(1e30f), vmax_y = _mm256_set1_ps(-1e30f);
    for (; i + 8 <= n; i += 8) {
      const __m256 vx = _mm256_loadu_ps(&lv.sx[i]);
      const __m256 vy = _mm256_loadu_ps(&lv.sy[i]);
      const __m256 rx = _mm256_fmadd_ps(vx, vca, _mm256_mul_ps(vy, vsa));
      const __m256 ry = _mm256_fmsub_ps(vy, vca, _mm256_mul_ps(vx, vsa));
      vmin_x = _mm256_min_ps(vmin_x, rx);
      vmax_x = _mm256_max_ps(vmax_x, rx);
      vmin_y = _mm256_min_ps(vmin_y, ry);
      vmax_y = _mm256_max_ps(vmax_y, ry);
    }
    (void)vsign;
    float lx[8], hx[8], ly[8], hy[8];
    _mm256_storeu_ps(lx, vmin_x);
    _mm256_storeu_ps(hx, vmax_x);
    _mm256_storeu_ps(ly, vmin_y);
    _mm256_storeu_ps(hy, vmax_y);
    for (int k = 0; k < 8; ++k) {
      min_rx = std::min(min_rx, lx[k]);
      max_rx = std::max(max_rx, hx[k]);
      min_ry = std::min(min_ry, ly[k]);
      max_ry = std::max(max_ry, hy[k]);
    }
  }
#endif
  for (; i < lv.points.size(); ++i) {
    const float rx = ca * lv.points[i].x + sa * lv.points[i].y;
    const float ry = -sa * lv.points[i].x + ca * lv.points[i].y;
    min_rx = std::min(min_rx, rx);
    max_rx = std::max(max_rx, rx);
    min_ry = std::min(min_ry, ry);
    max_ry = std::max(max_ry, ry);
  }
  max_abs_rx = std::max(std::fabs(min_rx), std::fabs(max_rx));
  max_abs_ry = std::max(std::fabs(min_ry), std::fabs(max_ry));
  const double sr_hi = std::max(1.0, row_sc) + dsc_slack;
  const double sc_hi = std::max(1.0, col_sc) + dsc_slack;
  const double sr_lo = std::max(0.1, row_sc - dsc_slack);
  const double sc_lo = std::max(0.1, col_sc - dsc_slack);
  const double sin_da = std::sin(std::min(1.57, std::max(0.0, da_slack)));
  const double rot_pad_x = max_abs_ry * sin_da * sc_hi + max_abs_rx * 0.02 * sc_hi;
  const double rot_pad_y = max_abs_rx * sin_da * sr_hi + max_abs_ry * 0.02 * sr_hi;
  const double x_lo = (min_rx < 0 ? min_rx * sc_hi : min_rx * sc_lo) - rot_pad_x;
  const double x_hi = (max_rx > 0 ? max_rx * sc_hi : max_rx * sc_lo) + rot_pad_x;
  const double y_lo = (min_ry < 0 ? min_ry * sr_hi : min_ry * sr_lo) - rot_pad_y;
  const double y_hi = (max_ry > 0 ? max_ry * sr_hi : max_ry * sr_lo) + rot_pad_y;
  return {static_cast<int>(std::floor(row_lv + y_lo)) - margin_px,
          static_cast<int>(std::floor(col_lv + x_lo)) - margin_px,
          static_cast<int>(std::ceil(row_lv + y_hi)) + margin_px,
          static_cast<int>(std::ceil(col_lv + x_hi)) + margin_px};
}

/// Local refinement of one candidate at a finer level.
Candidate refine_candidate(const ShapeModel& model, const ScenePyramid& scene,
                           int level, const Candidate& seed, double min_score,
                           double position_radius, double angle_radius,
                           double angle_step, double scale_radius,
                           double scale_step, bool aniso, double prune,
                           double row_scale_min = 0.0,
                           double row_scale_max = 0.0,
                           double col_scale_min = 0.0,
                           double col_scale_max = 0.0,
                           const ModelLevel* level_override = nullptr) {
  (void)min_score;
  static const bool level_nearest = [] {
    const char* env = std::getenv("SM_LEVEL_NEAREST");
    return env == nullptr || std::atoi(env) != 0;
  }();
  const double step = static_cast<double>(1 << level);
  Candidate best = seed;
  best.score =
      level_nearest
          ? score_at_aniso_forced(model, scene, level, std::cos(seed.angle),
                                  std::sin(seed.angle), seed.row_scale,
                                  seed.col_scale, seed.row, seed.column,
                                  prune, 1, level_override)
          : score_at_aniso(model, scene, level, std::cos(seed.angle),
                           std::sin(seed.angle), seed.row_scale,
                           seed.col_scale, seed.row, seed.column, prune,
                           level_override);
  const int scale_steps = scale_step > 0.0
                              ? static_cast<int>(std::ceil(scale_radius / scale_step))
                              : 0;
  double ang_vals[32], cos_vals[32], sin_vals[32];
  int n_ang = 0;
  std::vector<double> heap_ang, heap_cos, heap_sin;
  for (double angle = seed.angle - angle_radius;
       angle <= seed.angle + angle_radius; angle += angle_step) {
    if (n_ang < 32) {
      ang_vals[n_ang] = angle;
      cos_vals[n_ang] = std::cos(angle);
      sin_vals[n_ang] = std::sin(angle);
    } else {
      if (n_ang == 32) {
        heap_ang.assign(ang_vals, ang_vals + 32);
        heap_cos.assign(cos_vals, cos_vals + 32);
        heap_sin.assign(sin_vals, sin_vals + 32);
      }
      heap_ang.push_back(angle);
      heap_cos.push_back(std::cos(angle));
      heap_sin.push_back(std::sin(angle));
    }
    ++n_ang;
  }
  const double* a_ptr = n_ang <= 32 ? ang_vals : heap_ang.data();
  const double* c_ptr = n_ang <= 32 ? cos_vals : heap_cos.data();
  const double* s_ptr = n_ang <= 32 ? sin_vals : heap_sin.data();

  for (double row = seed.row - position_radius; row <= seed.row + position_radius;
       row += step) {
    for (double column = seed.column - position_radius;
         column <= seed.column + position_radius; column += step) {
      for (int ai = 0; ai < n_ang; ++ai) {
        const double angle = a_ptr[ai];
        const double cos_a = c_ptr[ai], sin_a = s_ptr[ai];
        for (int s = -scale_steps; s <= scale_steps; ++s) {
          const int t2_lo = aniso ? -scale_steps : s;
          const int t2_hi = aniso ? scale_steps : s;
          for (int t2 = t2_lo; t2 <= t2_hi; ++t2) {
            if (s == 0 && t2 == 0 && std::fabs(row - seed.row) < 1e-12 &&
                std::fabs(column - seed.column) < 1e-12 &&
                std::fabs(angle - seed.angle) < 1e-12) {
              continue;
            }
            const double row_scale =
                scale_step > 0.0 ? seed.row_scale + s * scale_step : seed.row_scale;
            const double col_scale =
                scale_step > 0.0 ? seed.col_scale + t2 * scale_step : seed.col_scale;
            const double bounded_row_scale =
                row_scale_max > row_scale_min
                    ? std::clamp(row_scale, row_scale_min, row_scale_max)
                    : row_scale;
            const double bounded_col_scale =
                col_scale_max > col_scale_min
                    ? std::clamp(col_scale, col_scale_min, col_scale_max)
                    : col_scale;
            const double bar = std::max(best.score, prune);
            const double score =
                level_nearest
                    ? score_at_aniso_forced(model, scene, level, cos_a, sin_a,
                                            bounded_row_scale, bounded_col_scale,
                                            row, column,
                                            bar, 1, level_override)
                    : score_at_aniso(model, scene, level, cos_a, sin_a,
                                     bounded_row_scale, bounded_col_scale, row,
                                     column, bar, level_override);
            if (score > best.score) {
              best.score = score;
              best.row = row;
              best.column = column;
              best.angle = angle;
              best.scale = bounded_row_scale;
              best.row_scale = bounded_row_scale;
              best.col_scale = bounded_col_scale;
            }
          }
        }
      }
    }
  }
  if (prune > 0.0 && best.score < prune) best.score = -1.0;
  return best;
}

// Least-squares sub-pixel refinement, HALCON's SubPixel='least_squares'.
//
// Each model point constrains only the direction across its edge, so the
// observation for point i is the position along its normal where the image edge
// actually sits. Searching that 1-D profile and solving the resulting 3x3 normal
// equations for (drow, dcol, dangle) iteratively moves the pose off the search
// grid -- without it our poses stay on whole pixels (row 244.000 where HALCON
// reports 244.3164).
Candidate refine_subpixel(const ShapeModel& model, const ScenePyramid& scene,
                          const Candidate& seed, int iterations) {
  if (scene.levels() == 0) return seed;
  const ModelLevel& level = model.levels[0];
  const GradientField& field = scene.fields[0];
  const int width = field.width, height = field.height;
  Candidate pose = seed;

  // A/B switch for the robust filter. This is a measurement instrument, not a tuning knob: one build
  // must be able to run both branches so the comparison is same-session and single-binary.
  static const bool use_mad = [] {
    const char* env = std::getenv("SM_MAD");
    return env == nullptr || std::atoi(env) != 0;
  }();
  // HALCON's threshold multiplier, read from halcon.dll+0x1840d6120 == 2.965204430954. It is
  // 2 x 1.4826, the median-absolute-deviation consistency constant, so the criterion is a robust
  // 2-sigma cut on the per-point observation (0x1826ddd3e median, 0x1826ddd4f multiply,
  // 0x1826ddeaa compare, 0x1826ddeb4 compaction).

  // The observations must be collected before they can be filtered, which is why this is two passes.
  // HALCON's own shape is a project-and-sample pass followed by an accumulate pass.
  struct Observation {
    double dy, dx, arm, offset;
  };
  static thread_local std::vector<Observation> observations;
  static thread_local std::vector<double> magnitudes;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    const double cos_a = std::cos(pose.angle), sin_a = std::sin(pose.angle);
    double a11 = 0, a12 = 0, a13 = 0, a22 = 0, a23 = 0, a33 = 0;
    double b1 = 0, b2 = 0, b3 = 0;
    int used = 0;
    observations.clear();
    for (const ModelPoint& point : level.points) {
      const double px = cos_a * point.x + sin_a * point.y + pose.column;
      const double py = -sin_a * point.x + cos_a * point.y + pose.row;
      const double dx = cos_a * point.nx + sin_a * point.ny;
      const double dy = -sin_a * point.nx + cos_a * point.ny;
      if (py < 1.5 || px < 1.5 || py > height - 2.5 || px > width - 2.5) continue;

      constexpr int kSteps = 6;
      constexpr double kCoarse = 0.4;
      double best_offset = 0.0, best_value = 0.0;
      for (int step = -kSteps; step <= kSteps; ++step) {
        const double offset = step * kCoarse;
        float gx = 0, gy = 0;
        if (!sample_gradient(field, static_cast<float>(py + dy * offset),
                             static_cast<float>(px + dx * offset), &gx, &gy))
          continue;
        const double projection = gx * dx + gy * dy;
        if (projection > best_value) {
          best_value = projection;
          best_offset = offset;
        }
      }
      if (best_value <= 0.0) continue;
      // Points with no clear edge carry no information, and a peak found only at the search boundary
      // gives no sub-step evidence. Both of those are STRUCTURAL (there is nothing to measure), and
      // they stay. The two ABSOLUTE magnitude cuts that used to sit here -- an edge_limit on the
      // offset and a floor of min_contrast on the strength -- are what the robust filter replaces:
      // they are data-independent, while the reference derives its cut from the observations.
      const double edge_limit = kSteps * kCoarse - 1e-3;
      if (!use_mad) {
        if (std::fabs(best_offset) >= edge_limit) continue;
        if (best_value < model.min_contrast) continue;
      }
      double previous = 0, current = 0, next = 0;
      {
        float gx = 0, gy = 0;
        sample_gradient(field,
                        static_cast<float>(py + dy * (best_offset - kCoarse)),
                        static_cast<float>(px + dx * (best_offset - kCoarse)), &gx,
                        &gy);
        previous = gx * dx + gy * dy;
        sample_gradient(field, static_cast<float>(py + dy * best_offset),
                        static_cast<float>(px + dx * best_offset), &gx, &gy);
        current = gx * dx + gy * dy;
        sample_gradient(field,
                        static_cast<float>(py + dy * (best_offset + kCoarse)),
                        static_cast<float>(px + dx * (best_offset + kCoarse)), &gx,
                        &gy);
        next = gx * dx + gy * dy;
      }
      double offset = best_offset;
      const double denominator = previous - 2.0 * current + next;
      if (denominator < 0.0)
        offset += kCoarse * 0.5 * (previous - next) / denominator;
      // Keep the residual inside the neighbourhood the samples justify.
      if (offset > 1.0) offset = 1.0;
      if (offset < -1.0) offset = -1.0;

      // Rotation arm. With R = [[c, s], [-s, c]] acting on (x, y):
      //   dcol/dtheta = -s*x + c*y   (= the row component of the mapped point)
      //   drow/dtheta = -c*x - s*y   (= minus the col component)
      // so the rotation column of the normal equation is
      //   dx * dcol/dtheta + dy * drow/dtheta
      //   = dx * (py - row) - dy * (px - col).
      // Getting this sign wrong makes the update diverge.
      const double arm_col = py - pose.row;
      const double arm_row = -(px - pose.column);
      const double arm = dx * arm_col + dy * arm_row;
      // Collect now, accumulate later: the robust filter needs every observation before it can set a
      // threshold, and HALCON's own structure is the same two passes.
      observations.push_back({dy, dx, arm, offset});
    }

    // Robust rejection. Replaces the hand-written magnitude thresholds that used to sit in the loop
    // above: a peak restricted to |offset| < edge_limit and a floor of min_contrast are both absolute
    // cuts, while the reference derives its cut from the data. threshold = median(|offset|) * 2.9652...
    // keeps the points whose observation is within a robust 2-sigma of the median, and drops the rest.
    double threshold = std::numeric_limits<double>::infinity();
    if (use_mad && observations.size() >= 8) {
      magnitudes.clear();
      magnitudes.reserve(observations.size());
      for (const Observation& observation : observations)
        magnitudes.push_back(std::fabs(observation.offset));
      const std::size_t middle = magnitudes.size() / 2;
      std::nth_element(magnitudes.begin(), magnitudes.begin() + middle, magnitudes.end());
      threshold = magnitudes[middle] * kMadSigma;
    }
    for (const Observation& observation : observations) {
      if (!(std::fabs(observation.offset) <= threshold)) continue;
      const double dy = observation.dy, dx = observation.dx, arm = observation.arm;
      const double offset = observation.offset;
      // Same (drow, dcol, dangle) ordering as refine_icp.
      a11 += dy * dy;
      a12 += dy * dx;
      a13 += dy * arm;
      a22 += dx * dx;
      a23 += dx * arm;
      a33 += arm * arm;
      b1 += dy * offset;
      b2 += dx * offset;
      b3 += arm * offset;
      ++used;
    }
    if (used < 8) break;
    const double determinant =
        a11 * (a22 * a33 - a23 * a23) - a12 * (a12 * a33 - a23 * a13) +
        a13 * (a12 * a23 - a22 * a13);
    if (std::fabs(determinant) < 1e-9) break;
    const double inv11 = (a22 * a33 - a23 * a23) / determinant;
    const double inv12 = -(a12 * a33 - a13 * a23) / determinant;
    const double inv13 = (a12 * a23 - a13 * a22) / determinant;
    const double inv22 = (a11 * a33 - a13 * a13) / determinant;
    const double inv23 = -(a11 * a23 - a13 * a12) / determinant;
    const double inv33 = (a11 * a22 - a12 * a12) / determinant;
    const double d_row = inv11 * b1 + inv12 * b2 + inv13 * b3;
    const double d_col = inv12 * b1 + inv22 * b2 + inv23 * b3;
    const double d_angle = inv13 * b1 + inv23 * b2 + inv33 * b3;
    if (std::fabs(d_row) > 3.0 || std::fabs(d_col) > 3.0 ||
        std::fabs(d_angle) > 0.2) {
      // SM_REFINE_STATS: which exit ends refinement. The guard threshold is 0.2 DEGREES against an angle
      // grid of 0.406312 on 1024 templates and 0.222993 on 512, so a legitimate first step on a 1024
      // template can exceed it. Nothing is printed unless the variable is set.
      if (std::getenv("SM_REFINE_STATS")) {
        ++g_refine_guard_breaks;
        ++g_refine_guard_hist[std::min<size_t>(g_refine_guard_hist.size() - 1, g_refine_iters_used)];
      }
      break;
    }
    pose.row += d_row;
    pose.column += d_col;
    pose.angle += d_angle;
    if (refine_stats_counting()) ++g_refine_iters_used;
    if (std::fabs(d_row) + std::fabs(d_col) + std::fabs(d_angle) * 50.0 < 1e-4) {
      if (std::getenv("SM_REFINE_STATS")) ++g_refine_conv_breaks;
      break;
    }
  }
  pose.score = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  return pose;
}



// ensure_edge_offset_field is defined below the refiners; declare it here.
void ensure_edge_offset_field(const ScenePyramid& scene);
void ensure_grad_energy_sat(const ScenePyramid& scene);

// The reference's mechanisms as one thing: a Gauss-Newton on the per-pixel edge-offset field, with the
// robust filter compacting the survivors and the normal equations re-formed from them each round.
//
// See docs/reverse.md sections 9, 23, 38, 39, 40 and the six rounds recorded in docs/status.md for why
// the pieces cannot be landed separately.
Candidate refine_field_gn(const ShapeModel& model, const ScenePyramid& scene, const Candidate& seed,
                          int iterations, double scale_hint) {
  if (scene.levels() == 0 || model.levels.empty() || scene.fields.empty()) return seed;
  const ModelLevel& level = model.levels[0];
  const GradientField& field = scene.fields[0];
  const int width = field.width, height = field.height;
  // ADOPTED: per-point evaluation replaces the whole-image precomputation. SM_FIELD_ONDEMAND=0 restores the
  // precomputed path for A/B.
  //
  // Measured: `ensure_edge_offset_field` walks every pixel of the scene, 9 bilinear taps each, and on
  // calib_ls_17 that is 7.86 Mpx x 9 = 70.8 M samples taking 293 ms of a 326 ms find -- 90 percent. It then
  // serves only 8 iterations x 3199 points = 25,592 lookups, so the precomputation does 2770 times the work it
  // is asked for. At 4.1 ns per tap the on-demand total is under 3 ms.
  //
  // Interleaved, 5 repeats, spread printed first:
  //   calib_ls_17/512   319.6 +-1%  ->  32.2 +-8%    0.10    pose delta 0.0012 px
  //   calib_ls_13/1024  319.5 +-2%  ->  30.0 +-12%   0.09    pose delta 0.0007 px
  //   plate01/512       348.9 +-8%  ->  28.6 +-25%   0.08    pose delta 0.0042 px
  //   circle_plate/768   61.3 +-11% ->  11.8 +-22%   0.19    pose delta 0.0016 px
  // And detections over all 254 pairs are identical: IT_ONLY 13, WE_ONLY 113, BOTH_OK 60, BOTH_FAIL 61, FAILED 7.
  //
  // The formula is unchanged: the centroid is taken along the LOCAL gradient direction and then projected onto
  // the model normal (`offset *= g_hat . n_hat`), which is exactly what the precomputed path does at L601-610 --
  // it just evaluates it at the sample point instead of interpolating it from four neighbours.
  //
  // **And the reason this was found at all is a correction worth carrying: "100x is impossible" rested on ONE
  // experiment (removing all refinement, which gave a 9.9x ceiling) and I let that stand in for every route.
  // This function had never been timed in isolation, and it was holding 90 percent of the time.**
  static const bool field_ondemand = [] {
    const char* env = std::getenv("SM_FIELD_ONDEMAND");
    return env == nullptr || std::atoi(env) != 0;
  }();
  static const bool field_timing = [] {
    const char* env = std::getenv("SM_FIELD_TIMING");
    return env != nullptr && std::atoi(env) != 0;
  }();
  const auto t_start = std::chrono::steady_clock::now();
  if (!field_ondemand) {
    ensure_edge_offset_field(scene);
    if (scene.edge_offset_field.empty()) return seed;
  } else if (scene.fields.empty()) {
    return seed;
  } else if (scene.lazy_tiles_enabled &&
             !scene.level_tiles.empty() &&
             !scene.level_tiles[0].all_mag_ready) {
    const auto rbox = compute_rotated_candidate_box(
        level, seed.row, seed.column, seed.angle, seed.row_scale,
        seed.col_scale, 0.08, 0.08, 20);
    const int box[1][4] = {{rbox[0], rbox[1], rbox[2], rbox[3]}};
    ensure_scene_level_rois(scene, 0, box, 1, true);
  }
  const auto t_field = std::chrono::steady_clock::now();

  Candidate pose = seed;
  if (field_timing) {
    pose.score = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  }
  const auto t_score = std::chrono::steady_clock::now();

  const bool is_aniso_seed =
      std::fabs(pose.row_scale - pose.col_scale) > 1e-6;
  static const int env_field_scale = [] {
    const char* env = std::getenv("SM_FIELD_SCALE");
    if (env == nullptr) return -1;
    return std::atoi(env) != 0 ? 1 : 0;
  }();
  const bool with_scale =
      !is_aniso_seed &&
      (env_field_scale < 0 ? (scale_hint > 0.0 && scale_hint <= 0.1)
                           : env_field_scale != 0);

  struct Obs {
    double a[4];
    double r;
    double abs_r;
  };
  constexpr int kMaxGnChunks = 16;
  static thread_local std::vector<Obs> chunk_obs[kMaxGnChunks];
  static thread_local std::vector<double> magnitudes;

  constexpr int kN = 4;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const double cos_a = std::cos(pose.angle), sin_a = std::sin(pose.angle);
    const double row_sc = pose.row_scale;
    const double col_sc = is_aniso_seed ? pose.col_scale : pose.row_scale;
    static const size_t field_stride = [] {
      const char* env = std::getenv("SM_FIELD_STRIDE");
      const int parsed = env == nullptr ? 1 : std::atoi(env);
      return static_cast<size_t>(parsed > 0 ? parsed : 1);
    }();
    const size_t round_stride = (iteration + 1 < iterations) ? field_stride : 1;
    static const size_t gn_final_stride = [] {
      const char* env = std::getenv("SM_GN_FINAL_STRIDE");
      const int parsed = env == nullptr ? 6 : std::atoi(env);
      return parsed > 0 ? static_cast<size_t>(parsed) : size_t{6};
    }();
    size_t effective_round_stride =
        field_stride == 1 && level.points.size() > 640 &&
                iteration + 1 < iterations
            ? std::max<size_t>(1, level.points.size() / 512)
            : round_stride;
    if (iteration + 1 == iterations && gn_final_stride > 1)
      effective_round_stride = gn_final_stride;
    const size_t total_steps =
        (level.points.size() + effective_round_stride - 1) /
        effective_round_stride;

    const int n_threads = worker_threads();
    static const int gn_chunk_cap = [] {
      const char* env = std::getenv("SM_GN_CHUNK_CAP");
      const int parsed = env == nullptr ? 6 : std::atoi(env);
      return parsed > 0 ? parsed : 6;
    }();
    const int n_chunks =
        (total_steps >= 512 && n_threads > 1)
            ? std::min(gn_chunk_cap, std::min(kMaxGnChunks, std::min(n_threads, static_cast<int>(total_steps))))
            : 1;
    const int step_per_chunk =
        (static_cast<int>(total_steps) + n_chunks - 1) / n_chunks;
    std::vector<Obs>* c_obs_arr = chunk_obs;

    auto collect_chunk = [&](int cb, int ce) {
      const float* gx_ptr = field.gx.data();
      const float* gy_ptr = field.gy.data();
      const float* mag_ptr = field.mag.data();
      const float max_rf = static_cast<float>(height - 1);
      const float max_cf = static_cast<float>(width - 1);
      const double deep_r_hi = static_cast<double>(height) - 4.5;
      const double deep_c_hi = static_cast<double>(width) - 4.5;
      const bool use_soa =
          (level.sx.size() == level.points.size() &&
           level.snx.size() == level.points.size());
      const float* sx_p = use_soa ? level.sx.data() : nullptr;
      const float* sy_p = use_soa ? level.sy.data() : nullptr;
      const float* snx_p = use_soa ? level.snx.data() : nullptr;
      const float* sny_p = use_soa ? level.sny.data() : nullptr;

      for (int cid = cb; cid < ce; ++cid) {
        const int b_idx = cid * step_per_chunk;
        const int e_idx =
            std::min(static_cast<int>(total_steps), b_idx + step_per_chunk);
        auto& local_vec = c_obs_arr[cid];
        local_vec.clear();
        if (b_idx >= e_idx) continue;
        if (local_vec.capacity() < static_cast<size_t>(e_idx - b_idx))
          local_vec.reserve(static_cast<size_t>(e_idx - b_idx));

        for (int s_idx = b_idx; s_idx < e_idx; ++s_idx) {
          const size_t pi = static_cast<size_t>(s_idx) * effective_round_stride;
          double ptx, pty, pnx, pny;
          if (use_soa) {
            ptx = sx_p[pi]; pty = sy_p[pi]; pnx = snx_p[pi]; pny = sny_p[pi];
          } else {
            const ModelPoint& point = level.points[pi];
            ptx = point.x; pty = point.y; pnx = point.nx; pny = point.ny;
          }
          const double rad_col = cos_a * ptx + sin_a * pty;
          const double rad_row = -sin_a * ptx + cos_a * pty;
          const double px = col_sc * rad_col + pose.column;
          const double py = row_sc * rad_row + pose.row;
          const double nc = cos_a * pnx + sin_a * pny;
          const double nr = -sin_a * pnx + cos_a * pny;
          if (py < 1.5 || px < 1.5 || py > height - 2.5 || px > width - 2.5) continue;

          double offset;
          if (field_ondemand) {
            const float fpy = static_cast<float>(py);
            const float fpx = static_cast<float>(px);
            if (fpy < 0.0f || fpx < 0.0f || fpy > max_rf || fpx > max_cf)
              continue;
            const bool deep =
                (py >= 3.5 && px >= 3.5 && py <= deep_r_hi && px <= deep_c_hi);
            const int gr0 = static_cast<int>(fpy), gc0 = static_cast<int>(fpx);
            const int gr1 = deep ? (gr0 + 1) : (gr0 + 1 < height ? gr0 + 1 : height - 1);
            const int gc1 = deep ? (gc0 + 1) : (gc0 + 1 < width ? gc0 + 1 : width - 1);
            const float gfr = fpy - static_cast<float>(gr0);
            const float gfc = fpx - static_cast<float>(gc0);
            const size_t gi0 = static_cast<size_t>(gr0) * width;
            const size_t gi1 = static_cast<size_t>(gr1) * width;
            const float gx00 = gx_ptr[gi0 + gc0], gx01 = gx_ptr[gi0 + gc1];
            const float gx10 = gx_ptr[gi1 + gc0], gx11 = gx_ptr[gi1 + gc1];
            const float gy00 = gy_ptr[gi0 + gc0], gy01 = gy_ptr[gi0 + gc1];
            const float gy10 = gy_ptr[gi1 + gc0], gy11 = gy_ptr[gi1 + gc1];
            const float gx0 = (gx00 + (gx01 - gx00) * gfc) * (1.0f - gfr) +
                              (gx10 + (gx11 - gx10) * gfc) * gfr;
            const float gy0 = (gy00 + (gy01 - gy00) * gfc) * (1.0f - gfr) +
                              (gy10 + (gy11 - gy10) * gfc) * gfr;
            const double gn = std::sqrt(static_cast<double>(gx0) * gx0 +
                                        static_cast<double>(gy0) * gy0);
            if (gn <= 1e-9) continue;
            const double ux = static_cast<double>(gx0) / gn;
            const double uy = static_cast<double>(gy0) / gn;

            constexpr int kSteps = 10;
            constexpr double kStep = 0.25;
            double weight_sum = 0.0, weighted = 0.0;
            if (deep) {
#if defined(__GNUC__)
#pragma GCC unroll 21
#endif
              for (int step = -kSteps; step <= kSteps; ++step) {
                const double soff = step * kStep;
                const float sr = static_cast<float>(py + uy * soff);
                const float sc_pos = static_cast<float>(px + ux * soff);
                const int mr0 = static_cast<int>(sr);
                const int mc0 = static_cast<int>(sc_pos);
                const float mfr = sr - static_cast<float>(mr0);
                const float mfc = sc_pos - static_cast<float>(mc0);
                const size_t mi0 = static_cast<size_t>(mr0) * width + mc0;
                const float v00 = mag_ptr[mi0], v01 = mag_ptr[mi0 + 1];
                const float v10 = mag_ptr[mi0 + width], v11 = mag_ptr[mi0 + width + 1];
                const float top_v = v00 + (v01 - v00) * mfc;
                const float bot_v = v10 + (v11 - v10) * mfc;
                const double val =
                    std::fabs(static_cast<double>(top_v + (bot_v - top_v) * mfr));
                weight_sum += val;
                weighted += val * soff;
              }
            } else {
              for (int step = -kSteps; step <= kSteps; ++step) {
                const double soff = step * kStep;
                float sr = static_cast<float>(py + uy * soff);
                float sc_pos = static_cast<float>(px + ux * soff);
                if (sr < 0.0f) sr = 0.0f;
                if (sc_pos < 0.0f) sc_pos = 0.0f;
                if (sr > max_rf) sr = max_rf;
                if (sc_pos > max_cf) sc_pos = max_cf;
                const int mr0 = static_cast<int>(sr);
                const int mc0 = static_cast<int>(sc_pos);
                const int mr1 = mr0 + 1 < height ? mr0 + 1 : height - 1;
                const int mc1 = mc0 + 1 < width ? mc0 + 1 : width - 1;
                const float mfr = sr - static_cast<float>(mr0);
                const float mfc = sc_pos - static_cast<float>(mc0);
                const size_t mi0 = static_cast<size_t>(mr0) * width;
                const size_t mi1 = static_cast<size_t>(mr1) * width;
                const float v00 = mag_ptr[mi0 + mc0], v01 = mag_ptr[mi0 + mc1];
                const float v10 = mag_ptr[mi1 + mc0], v11 = mag_ptr[mi1 + mc1];
                const float top_v = v00 + (v01 - v00) * mfc;
                const float bot_v = v10 + (v11 - v10) * mfc;
                const double val =
                    std::fabs(static_cast<double>(top_v + (bot_v - top_v) * mfr));
                weight_sum += val;
                weighted += val * soff;
              }
            }
            if (weight_sum <= 1e-9) continue;
            const double raw = std::clamp(weighted / weight_sum, -1.0, 1.0);
            offset = raw * (ux * nc + uy * nr);
          } else {
            const int r0 = static_cast<int>(py), c0 = static_cast<int>(px);
            const int r1 = std::min(r0 + 1, height - 1),
                      c1 = std::min(c0 + 1, width - 1);
            const double wr = py - r0, wc = px - c0;
            const float* f = scene.edge_offset_field.data();
            offset =
                f[static_cast<size_t>(r0) * width + c0] * (1 - wr) * (1 - wc) +
                f[static_cast<size_t>(r0) * width + c1] * (1 - wr) * wc +
                f[static_cast<size_t>(r1) * width + c0] * wr * (1 - wc) +
                f[static_cast<size_t>(r1) * width + c1] * wr * wc;
            float sgx = 0, sgy = 0;
            if (sample_gradient(field, static_cast<float>(py),
                                static_cast<float>(px), &sgx, &sgy)) {
              const double sn =
                  std::sqrt(static_cast<double>(sgx) * sgx +
                            static_cast<double>(sgy) * sgy);
              if (sn > 1e-9)
                offset *= (static_cast<double>(sgx) / sn) * nc +
                          (static_cast<double>(sgy) / sn) * nr;
            }
          }

          const double arm_col = py - pose.row;
          const double arm_row = -(px - pose.column);
          Obs o;
          o.a[0] = nr;
          o.a[1] = nc;
          o.a[2] = nc * arm_col + nr * arm_row;
          o.a[3] = with_scale ? (nc * rad_col + nr * rad_row) : 0.0;
          o.r = offset;
          o.abs_r = std::fabs(offset);
          local_vec.push_back(o);
        }
      }
    };
    if (n_chunks > 1) {
      parallel_for(n_chunks, collect_chunk);
    } else {
      collect_chunk(0, 1);
    }

    size_t total_obs = 0;
    for (int cid = 0; cid < n_chunks; ++cid) total_obs += c_obs_arr[cid].size();
    if (total_obs < 8) break;

    magnitudes.resize(total_obs);
    double* mag_dst = magnitudes.data();
    size_t m_off = 0;
    for (int cid = 0; cid < n_chunks; ++cid) {
      const auto& cv = c_obs_arr[cid];
      const size_t cn = cv.size();
      for (size_t i = 0; i < cn; ++i) mag_dst[m_off + i] = cv[i].abs_r;
      m_off += cn;
    }
    const std::size_t middle = total_obs / 2;
    std::nth_element(magnitudes.begin(), magnitudes.begin() + middle, magnitudes.end());
    static const double gn_mad_sigma = [] {
      const char* env = std::getenv("SM_GN_MAD_SIGMA");
      const double parsed = env == nullptr ? 2.0 : std::atof(env);
      return parsed > 0.0 ? parsed : 2.0;
    }();
    const double threshold =
        magnitudes[middle] * (gn_mad_sigma > 0.0 ? gn_mad_sigma : kMadSigma);

    const int order = with_scale ? kN : kN - 1;
    double m[kN][kN] = {};
    double b[kN] = {};
    int used = 0;
    if (order == 3) {
      double m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
      double b0 = 0, b1 = 0, b2 = 0;
      for (int cid = 0; cid < n_chunks; ++cid) {
        for (const Obs& o : c_obs_arr[cid]) {
          if (!(o.abs_r <= threshold)) continue;
          const double a0 = o.a[0], a1 = o.a[1], a2 = o.a[2], r = o.r;
          m00 += a0 * a0;
          m01 += a0 * a1;
          m02 += a0 * a2;
          m11 += a1 * a1;
          m12 += a1 * a2;
          m22 += a2 * a2;
          b0 += a0 * r;
          b1 += a1 * r;
          b2 += a2 * r;
          ++used;
        }
      }
      m[0][0] = m00; m[0][1] = m01; m[0][2] = m02;
      m[1][0] = m01; m[1][1] = m11; m[1][2] = m12;
      m[2][0] = m02; m[2][1] = m12; m[2][2] = m22;
      b[0] = b0; b[1] = b1; b[2] = b2;
    } else {
      for (int cid = 0; cid < n_chunks; ++cid) {
        for (const Obs& o : c_obs_arr[cid]) {
          if (!(o.abs_r <= threshold)) continue;
          for (int i = 0; i < order; ++i) {
            for (int j = 0; j < order; ++j) m[i][j] += o.a[i] * o.a[j];
            b[i] += o.a[i] * o.r;
          }
          ++used;
        }
      }
    }
    if (used < 12) break;

    // Row-normalised, partially pivoted elimination -- 0x182888ac0's shape. A zero pivot rejects the
    // candidate there (it returns 0x23f5 = 9205); here it ends the iteration.
    double aug[kN][kN + 1];
    bool singular = false;
    for (int i = 0; i < order; ++i) {
      double rowmax = 0.0;
      for (int j = 0; j < order; ++j)
        rowmax = std::fabs(m[i][j]) > rowmax ? std::fabs(m[i][j]) : rowmax;
      if (rowmax <= 1e-12) { singular = true; break; }
      const double inv = 1.0 / rowmax;
      for (int j = 0; j < order; ++j) aug[i][j] = m[i][j] * inv;
      aug[i][order] = b[i] * inv;
    }
    if (singular) break;
    for (int col = 0; col < order && !singular; ++col) {      int pivot = col;
      for (int r = col + 1; r < order; ++r)
        if (std::fabs(aug[r][col]) > std::fabs(aug[pivot][col])) pivot = r;
      if (std::fabs(aug[pivot][col]) < 1e-12) { singular = true; break; }
      if (pivot != col)
        for (int j = 0; j <= order; ++j) std::swap(aug[col][j], aug[pivot][j]);
      for (int r = 0; r < order; ++r) {
        if (r == col) continue;
        const double factor = aug[r][col] / aug[col][col];
        if (factor == 0.0) continue;
        for (int j = col; j <= order; ++j) aug[r][j] -= factor * aug[col][j];
      }
    }
    if (singular) break;

    double delta[kN] = {};
    for (int i = 0; i < order; ++i) delta[i] = aug[i][order] / aug[i][i];
    if (std::fabs(delta[0]) > 3.0 || std::fabs(delta[1]) > 3.0 || std::fabs(delta[2]) > 0.2) break;
    if (order == kN && std::fabs(delta[3]) > 0.05) break;
    pose.row += delta[0];
    pose.column += delta[1];
    pose.angle += delta[2];
    if (order == kN) pose.row_scale += delta[3];
    if (std::fabs(delta[0]) + std::fabs(delta[1]) + std::fabs(delta[2]) * 50.0 < 5e-4) {
      if (effective_round_stride == 1) break;
      if (iteration + 2 < iterations) iteration = iterations - 2;
    }
  }
  if (!is_aniso_seed) {
    pose.col_scale = pose.row_scale;
    pose.scale = pose.row_scale;
  } else {
    pose.scale = std::sqrt(std::max(1e-6, pose.row_scale * pose.col_scale));
  }
  pose.score = candidate_score(model, scene, pose);
  const auto t_end = std::chrono::steady_clock::now();
  if (field_timing) {
    const auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::fprintf(stderr,
                 "  field_gn: offset_field=%.2f ms  score_in=%.2f ms  loop=%.2f ms  score_out=%.2f ms  total=%.2f ms"
                 "  points=%zu iterations=%d\n",
                 ms(t_start, t_field), ms(t_field, t_score), ms(t_score, t_end), 0.0, ms(t_start, t_end),
                 level.points.size(), iterations);
  }
  (void)scale_hint;
  return pose;
}

// HALCON's observation model, as a Gauss-Newton. See docs/reverse.md sections 38 and 39.
//
// The reference computes, per model point, a residual in GRADIENT units:
//
//     residual = | (a1 - a3) * a5 + (a2 - a4) * a6 |         (halcon.dll+0x1826dd958..0x1826dd964)
//
// a difference of two 2-vectors dotted with the normal. `a3, a4` are read with a plain vmovss from an
// array, so they were bilinearly interpolated in an earlier vectorised pass: the observation is
// continuous and has NO search grid, unlike the +/-2.4 px profile search in refine_subpixel whose 0.4
// px step is what biased the answer in a rotation-dependent way (the measured 0.0135 px per degree).
//
// Why this is a Gauss-Newton and not a residual swap: our other refiners accumulate `b += dy * offset`,
// which is the normal-equation form for an edge DISTANCE -- its Jacobian with respect to the pose is the
// unit normal. A gradient-response residual has a different Jacobian: moving the point along its normal
// by delta changes (g . n) by delta * (n^T H n), the image's second derivative along the normal. So the
// observation and the linearisation land together, as they do in the reference.
//
// The second derivative along the normal is obtained from the gradient field by central differences,
// which is why the sample_gradient stencil is reused rather than a new field built.
Candidate refine_gradient_gn(const ShapeModel& model, const ScenePyramid& scene,
                             const Candidate& seed, int iterations, double scale_hint) {
  if (scene.levels() == 0 || model.levels.empty() || scene.fields.empty()) return seed;
  const ModelLevel& level = model.levels[0];
  const GradientField& field = scene.fields[0];
  const int width = field.width, height = field.height;
  Candidate pose = seed;
  pose.score = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);

  // The four parameters the reference updates in place: row, column, angle, scale (candidate +0x08,
  // +0x10, +0x20, +0x28 in docs/reverse.md section 23). Ours solved three; the scale arm is here.
  static const bool with_scale = [] {
    const char* env = std::getenv("SM_GN_SCALE");
    return env == nullptr || std::atoi(env) != 0;
  }();
  static const bool gn_mad = [] {
    const char* env = std::getenv("SM_GN_MAD");
    return env == nullptr || std::atoi(env) != 0;
  }();

  struct Row {
    double a[4];  // d(row), d(col), d(angle), d(scale)
    double r;
  };
  static thread_local std::vector<Row> rows;
  static thread_local std::vector<double> magnitudes;

  int total_used = 0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const double cos_a = std::cos(pose.angle), sin_a = std::sin(pose.angle);
    const double scale = pose.row_scale;
    rows.clear();
    for (const ModelPoint& point : level.points) {
      const double px = scale * (cos_a * point.x + sin_a * point.y) + pose.column;
      const double py = scale * (-sin_a * point.x + cos_a * point.y) + pose.row;
      const double dx = cos_a * point.nx + sin_a * point.ny;    // the normal, rotated
      const double dy = -sin_a * point.nx + cos_a * point.ny;
      if (py < 2.5 || px < 2.5 || py > height - 3.5 || px > width - 3.5) continue;

      float gx = 0, gy = 0;
      if (!sample_gradient(field, static_cast<float>(py), static_cast<float>(px), &gx, &gy))
        continue;
      const double response = gx * dx + gy * dy;   // the image's edge response along the normal

      // Second derivative along the normal, by central differences on the gradient field: this is the
      // Jacobian that pairs with a gradient-unit residual. A process direction of (dx, dy) in (col, row)
      // maps to a row step of dy and a col step of dx.
      constexpr double kH = 0.5;
      float ax = 0, ay = 0, bx = 0, by = 0;
      const bool ok_a = sample_gradient(field, static_cast<float>(py + dy * kH),
                                        static_cast<float>(px + dx * kH), &ax, &ay);
      const bool ok_b = sample_gradient(field, static_cast<float>(py - dy * kH),
                                        static_cast<float>(px - dx * kH), &bx, &by);
      if (!ok_a || !ok_b) continue;
      const double d2 = ((ax - bx) * dx + (ay - by) * dy) / (2.0 * kH);  // n^T H n
      if (!(d2 < -1e-4)) continue;   // the response must fall off, or the step is not defined

      // The model's own expected response along its normal is its gradient magnitude.
      const double residual = response - point.weight;

      // Jacobian row. Moving the point along +n by delta changes the response by delta * d2, and moving
      // the pose by (d_row, d_col) moves it by (d_row * dy + d_col * dx). The rotation moves the point
      // by (dcol/dt, drow/dt) = (-s*x + c*y, -c*x - s*y) times the scale, and the scale arm moves it by
      // the scaled radial direction. Dividing by d2 converts the gradient-unit residual into the
      // pixel-domain step the rest of the solve is expressed in.
      const double arm_col = py - pose.row;
      const double arm_row = -(px - pose.column);
      const double inv_d2 = 1.0 / d2;
      Row row;
      row.a[0] = dy;                                    // d/d(row)
      row.a[1] = dx;                                    // d/d(col)
      row.a[2] = (dx * arm_col + dy * arm_row);         // d/d(angle)
      // d/d(scale): the point moves along its rotated radial direction.
      const double rad_col = cos_a * point.x + sin_a * point.y;
      const double rad_row = -sin_a * point.x + cos_a * point.y;
      row.a[3] = (dx * rad_col + dy * rad_row);
      for (double& value : row.a) value *= inv_d2;      // gradient units -> pixels
      row.r = residual * inv_d2;
      rows.push_back(row);
      (void)with_scale;
    }

    // Robust rejection, the reference's own criterion (median * 2.965204430954; see section 9).
    double threshold = std::numeric_limits<double>::infinity();
    if (gn_mad && rows.size() >= 8) {
      magnitudes.clear();
      magnitudes.reserve(rows.size());
      for (const Row& row : rows) magnitudes.push_back(std::fabs(row.r));
      const std::size_t middle = magnitudes.size() / 2;
      std::nth_element(magnitudes.begin(), magnitudes.begin() + middle, magnitudes.end());
      threshold = magnitudes[middle] * kMadSigma;
    }

    constexpr int kN = 4;
    double m[kN][kN] = {};
    double b[kN] = {};
    int used = 0;
    for (const Row& row : rows) {
      if (gn_mad && !(std::fabs(row.r) <= threshold)) continue;
      for (int i = 0; i < kN; ++i) {
        for (int j = 0; j < kN; ++j) m[i][j] += row.a[i] * row.a[j];
        b[i] += row.a[i] * row.r;
      }
      ++used;
    }
    if (std::getenv("SM_GN_DEBUG") != nullptr)
      std::fprintf(stderr, "  gn it%d: rows=%zu used=%d threshold=%.6f\n", iteration,
                   rows.size(), used, threshold);
    if (used < 12) break;
    total_used += used;

    // Pivoted dense solve of the normal equations, with the reference's row normalisation. See
    // halcon.dll+0x182888ac0 (factorise: 1/max|row| then pivoted swaps) and 0x18288a2c0 (solve).
    int order = with_scale ? kN : kN - 1;
    if (order < kN) {
      for (int i = 0; i < order; ++i)
        for (int j = 0; j < order; ++j) m[i][j] += m[i][kN - 1] * 0.0;
    }
    // Row-normalise, then eliminate with partial pivoting.
    double aug[kN][kN + 1];
    for (int i = 0; i < order; ++i) {
      double rowmax = 0.0;
      for (int j = 0; j < order; ++j) rowmax = std::fabs(m[i][j]) > rowmax ? std::fabs(m[i][j]) : rowmax;
      if (rowmax <= 0.0) { used = 0; break; }
      const double inv = 1.0 / rowmax;
      for (int j = 0; j < order; ++j) aug[i][j] = m[i][j] * inv;
      aug[i][order] = b[i] * inv;
    }
    if (used == 0) break;
    bool singular = false;
    for (int col = 0; col < order; ++col) {
      int pivot = col;
      for (int r = col + 1; r < order; ++r)
        if (std::fabs(aug[r][col]) > std::fabs(aug[pivot][col])) pivot = r;
      if (std::fabs(aug[pivot][col]) < 1e-12) { singular = true; break; }
      if (pivot != col)
        for (int j = 0; j <= order; ++j) std::swap(aug[col][j], aug[pivot][j]);
      for (int r = 0; r < order; ++r) {
        if (r == col) continue;
        const double factor = aug[r][col] / aug[col][col];
        if (factor == 0.0) continue;
        for (int j = col; j <= order; ++j) aug[r][j] -= factor * aug[col][j];
      }
    }
    if (singular) break;   // the reference returns 0x23f5 = 9205 on a zero pivot and rejects

    double delta[kN] = {};
    for (int i = 0; i < order; ++i) delta[i] = aug[i][order] / aug[i][i];
    if (std::fabs(delta[0]) > 3.0 || std::fabs(delta[1]) > 3.0 || std::fabs(delta[2]) > 0.2)
      break;
    if (order == kN && std::fabs(delta[3]) > 0.05) break;
    pose.row += delta[0];
    pose.column += delta[1];
    pose.angle += delta[2];
    if (order == kN) pose.row_scale += delta[3];
    if (std::fabs(delta[0]) + std::fabs(delta[1]) + std::fabs(delta[2]) * 50.0 < 1e-5) break;
  }
  pose.col_scale = pose.row_scale;
  pose.scale = pose.row_scale;
  pose.score = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  (void)scale_hint;
  (void)total_used;
  return pose;
}

// Sub-pixel refinement by parabolic interpolation of the score surface, which
// is HALCON's SubPixel='interpolation'. Sampling +/- h along each axis and taking
// the parabola's vertex moves the pose off the search grid without needing point
// correspondences (the least_squares variant needs a correspondence step that is
// still being calibrated).
Candidate refine_interpolation(const ShapeModel& model, const ScenePyramid& scene,
                               const Candidate& seed, int iterations) {
  Candidate pose = seed;
  pose.score = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  // Shrinking steps: a fixed step stalls at the step size, halving converges to
  // a few hundredths of a pixel (target is 0.05 px against HALCON).
  double row_step = 0.5;
  double column_step = 0.5;
  double angle_step = 0.25 * kPi / 180.0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    double improved = 0.0;
    struct Axis {
      double* value;
      double step;
    };
    const Axis axes[3] = {{&pose.row, row_step},
                          {&pose.column, column_step},
                          {&pose.angle, angle_step}};
    for (const Axis& axis : axes) {
      const double original = *axis.value;
      *axis.value = original - axis.step;
      const double left = score_pose(model, scene, 0, pose.row, pose.column,
                                     pose.angle, 0.0);
      *axis.value = original + axis.step;
      const double right = score_pose(model, scene, 0, pose.row, pose.column,
                                      pose.angle, 0.0);
      *axis.value = original;
      const double middle = pose.score;
      const double denominator = left - 2.0 * middle + right;
      if (denominator < 0.0) {
        double offset = axis.step * 0.5 * (left - right) / denominator;
        if (offset > axis.step) offset = axis.step;
        if (offset < -axis.step) offset = -axis.step;
        *axis.value = original + offset;
        const double moved = score_pose(model, scene, 0, pose.row, pose.column,
                                        pose.angle, 0.0);
        if (moved >= pose.score) {
          pose.score = moved;
          improved += std::fabs(offset);
        } else {
          *axis.value = original;
        }
      }
    }
    row_step *= 0.5;
    column_step *= 0.5;
    angle_step *= 0.5;
    if (improved < 1e-4 && iteration >= 3) break;
  }
  return pose;
}

// Geometric sub-pixel refinement: iterative closest point between the transformed
// model points and the scene's thinned edge points, solved as a 3-DOF rigid
// least-squares problem. The score surface alone cannot locate the pose (our
// score is lower AT the analytic truth pose than 0.7 px away), while edge
// distances are well conditioned.
Candidate refine_icp(const ShapeModel& model, const ScenePyramid& scene,
                     const Candidate& seed, int iterations) {
  ensure_scene_edges(scene);
  if (scene.edge_points.empty() || model.levels.empty()) return seed;
  const ModelLevel& level = model.levels[0];
  const GradientField& field = scene.fields[0];
  const int width = field.width, height = field.height;

  // Uniform grid over the scene edge points for nearest-neighbour lookup.
  constexpr double kCell = 2.0;
  const int grid_w = static_cast<int>(width / kCell) + 2;
  const int grid_h = static_cast<int>(height / kCell) + 2;
  std::vector<std::vector<int>> grid(static_cast<size_t>(grid_w) * grid_h);
  for (size_t i = 0; i < scene.edge_points.size(); ++i) {
    const EdgePoint& point = scene.edge_points[i];
    const int cx = static_cast<int>(point.col / kCell);
    const int cy = static_cast<int>(point.row / kCell);
    if (cx < 0 || cy < 0 || cx >= grid_w || cy >= grid_h) continue;
    grid[static_cast<size_t>(cy) * grid_w + cx].push_back(static_cast<int>(i));
  }

  Candidate pose = seed;
    // Correspondence radius. Nearest-point matching has a fixed-point bias that
  // grows with the radius; making it adjustable lets us measure it.
  static const double search_radius = [] {
    const char* env = std::getenv("SM_ICP_RADIUS");
    return env == nullptr ? 1.5 : std::atof(env);
  }();
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const double cos_a = std::cos(pose.angle), sin_a = std::sin(pose.angle);
    double a11 = 0, a12 = 0, a13 = 0, a22 = 0, a23 = 0, a33 = 0;
    double b1 = 0, b2 = 0, b3 = 0;
    int used = 0;
    for (const ModelPoint& point : level.points) {
      const double px = cos_a * point.x + sin_a * point.y + pose.column;
      const double py = -sin_a * point.x + cos_a * point.y + pose.row;
      const double dx = cos_a * point.nx + sin_a * point.ny;
      const double dy = -sin_a * point.nx + cos_a * point.ny;
      if (py < 1.0 || px < 1.0 || py > height - 2.0 || px > width - 2.0) continue;

      // Nearest scene edge point whose direction agrees with the model normal.
      double best_distance = search_radius * search_radius;
      double target_row = 0, target_col = 0;
      bool found = false;
      const int cx0 = static_cast<int>(px / kCell);
      const int cy0 = static_cast<int>(py / kCell);
      for (int dy_cell = -1; dy_cell <= 1; ++dy_cell) {
        for (int dx_cell = -1; dx_cell <= 1; ++dx_cell) {
          const int gx = cx0 + dx_cell, gy = cy0 + dy_cell;
          if (gx < 0 || gy < 0 || gx >= grid_w || gy >= grid_h) continue;
          for (const int index : grid[static_cast<size_t>(gy) * grid_w + gx]) {
            const EdgePoint& candidate = scene.edge_points[static_cast<size_t>(index)];
            if (dx * candidate.nx + dy * candidate.ny < 0.7) continue;
            const double dr = candidate.row - py;
            const double dc = candidate.col - px;
            const double distance = dr * dr + dc * dc;
            if (distance >= best_distance) continue;
            best_distance = distance;
            target_row = candidate.row;
            target_col = candidate.col;
            found = true;
          }
        }
      }
      if (!found) continue;

      // Residual along the normal (the only direction an edge constrains).
      const double residual = dx * (target_col - px) + dy * (target_row - py);
      const double arm_col = py - pose.row;
      const double arm_row = -(px - pose.column);
      const double arm = dx * arm_col + dy * arm_row;
      // Jacobian row for the unknowns (drow, dcol, dangle) is (dy, dx, arm):
      // the residual is dx*dcol + dy*drow + arm*dangle. Accumulating with dx in
      // the first slot transposes the translation update and diverges as soon as
      // the model is rotated.
      a11 += dy * dy;
      a12 += dy * dx;
      a13 += dy * arm;
      a22 += dx * dx;
      a23 += dx * arm;
      a33 += arm * arm;
      b1 += dy * residual;
      b2 += dx * residual;
      b3 += arm * residual;
      ++used;
    }
    if (used < 12) break;
    const double determinant =
        a11 * (a22 * a33 - a23 * a23) - a12 * (a12 * a33 - a23 * a13) +
        a13 * (a12 * a23 - a22 * a13);
    if (std::fabs(determinant) < 1e-9) break;
    const double inv11 = (a22 * a33 - a23 * a23) / determinant;
    const double inv12 = -(a12 * a33 - a13 * a23) / determinant;
    const double inv13 = (a12 * a23 - a13 * a22) / determinant;
    const double inv22 = (a11 * a33 - a13 * a13) / determinant;
    const double inv23 = -(a11 * a23 - a13 * a12) / determinant;
    const double inv33 = (a11 * a22 - a12 * a12) / determinant;
    const double d_row = inv11 * b1 + inv12 * b2 + inv13 * b3;
    const double d_col = inv12 * b1 + inv22 * b2 + inv23 * b3;
    const double d_angle = inv13 * b1 + inv23 * b2 + inv33 * b3;
    if (std::fabs(d_row) > 1.5 || std::fabs(d_col) > 1.5 ||
        std::fabs(d_angle) > 0.05)
      break;
    pose.row += d_row;
    pose.column += d_col;
    pose.angle += d_angle;
    if (std::fabs(d_row) + std::fabs(d_col) + std::fabs(d_angle) * 50.0 < 1e-5)
      break;
  }
  pose.score = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  return pose;
}

// Distance-transform refinement.
//
// Nearest-point ICP minimises the same residuals but silently drops model points
// that find no correspondence, which biases the optimum: measured on a synthetic
// pair, the pose 0.24 px away from the analytic truth has a LOWER residual sum
// than the truth itself. A distance transform is defined at every pixel, so every
// model point contributes and the optimum stays on the truth (the residual
// scatter is symmetric: mean signed 0.0035 px, mean absolute 0.30 px, so a proper
// average over ~1400 points should land within ~0.01 px, which is what HALCON
// achieves).
// Integer distance transform refinement. Exact when the scene's edges land on the
// integer grid (a pixel-exact copy), which is why it reaches 0.009 px at 0 deg,
// but it rounds targets to whole pixels and so loses accuracy once the scene is
// interpolated.
Candidate refine_distance_dt(const ShapeModel& model, const ScenePyramid& scene,
                             const Candidate& seed, int iterations,
                             double scale_hint);
Candidate refine_field_gn(const ShapeModel& model, const ScenePyramid& scene,
                           const Candidate& seed, int iterations, double scale_hint);
Candidate refine_gradient_gn(const ShapeModel& model, const ScenePyramid& scene,
                              const Candidate& seed, int iterations, double scale_hint);

Candidate refine_distance_nn(const ShapeModel& model, const ScenePyramid& scene,
                             const Candidate& seed, int iterations,
                             double scale_hint);

/// Squared distance from a point to the nearest real edge point, capped at
/// `cap` (in squared units).
///
/// Exact ring search. A faster variant estimated the neighbourhood from the
/// distance transform (`p - D(p) * grad D(p)`, then one grid cell) and cut the
/// sub-pixel stage from 38 ms to 17 ms on the shipped pair, but the first-order
/// estimate lands in the wrong cell often enough that the objective biases the
/// pose: 10/20/30 deg accuracy fell from 0.057/0.133/0.242 px to
/// 0.106/0.227/0.339 px. Accuracy outranks speed here, so the exact search stays.
double nn_cap() {
  static const double value = [] {
    const char* env = std::getenv("SM_NN_CAP");
    if (env == nullptr) return 4.0;
    const double parsed = std::atof(env);
    return parsed > 0 ? parsed : 4.0;
  }();
  return value;
}

/// HALCON's threshold multiplier, read from `halcon.dll+0x1840d6120` = 2.965204430954.
///
/// It is 2 x 1.4826, the median-absolute-deviation consistency constant, so the criterion it forms is
/// a robust 2-sigma cut. The reference applies it like this (its accumulation loop's phase F):
///
///   0x1826ddd28  load the point count
///   0x1826ddd33  shr r8, 1                      -- the median rank
///   0x1826ddd3e  call 0x180852840               -- median of the per-point array
///   0x1826ddd4f  vmulsd xmm0, xmm0, [2.965204430954]
///   0x1826ddeaa  vcomisd threshold, value ; jb  -- value above the threshold is dropped
///   0x1826ddeb4  mov r14d, [rdx+rax*4]          -- the survivors' indices, i.e. compaction
///
/// So the reference derives its cut from the data instead of using an absolute cap, which is exactly
/// the difference this replaces here: `nn_cap()` is a fixed 4.0 square-pixel cut, and the comment on
/// its use already records the consequence -- a point beyond the cap "contributes a constant and stops
/// pulling", measured as a 1.88 px drift at 45 deg when half the model is unmatched.


/// A/B switch. A measurement instrument, not a tuning knob: one build must be able to run both
/// branches so the comparison is same-session and single-binary.
/// A/B switch for the per-pixel edge-offset FIELD observation. Off by default.
bool nn_field_observation() {
  static const bool value = [] {
    const char* env = std::getenv("SM_NN_FIELD");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return value;
}

/// A/B switch for the continuous corresponding-position observation. Off by default; the default
/// build must stay bit-identical until a measurement justifies changing it.
bool nn_continuous_observation() {
  static const bool value = [] {
    const char* env = std::getenv("SM_NN_CONT");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return value;
}

bool mad_enabled() {
  // OFF by default. Measured on the shipped pair: with the filter on, the answer moves from
  // 244.5781/176.1250/335.713769 (0.2902 px from HALCON) to 244.4688/175.9531/336.143456
  // (0.3342 px) -- the row component improves (0.2617 -> 0.1524) but the angle regresses from
  // +0.0090 deg to +0.4207 deg, because the points this filter drops are exactly the far-from-centre
  // ones that constrain rotation. The mechanism does not transfer on its own: the reference's cut is
  // designed for a LINEARISED LEAST-SQUARES solve, where dropping a point only reorganises the normal
  // equations, while ours is a coordinate descent on a MEAN, where dropping changes the denominator
  // and therefore the objective scale the step acceptance compares against. Kept, with the switch,
  // because it becomes meaningful once the observation model and the pivoted solve land (see
  // docs/reverse.md sections 8, 23 and 38).
  static const bool value = [] {
    const char* env = std::getenv("SM_MAD");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return value;
}

// nearest_edge_distance_squared is defined below; the robust threshold needs it here.
double nearest_edge_distance_squared(const ScenePyramid& scene, double px, double py,
                                     double cap, double model_row, double model_col);

/// Robust per-iteration distance threshold: median(d^2) * 2.9652..., over the model points this
/// iteration actually samples. Computed once per descent iteration rather than once per objective
/// evaluation, because the distance distribution moves far more slowly than the pose does and the

/// Build the per-pixel sub-pixel edge-offset field. See the declaration in model.hpp.
///
/// Each pixel gets the offset, along its own gradient direction, from the pixel centre to the edge that
/// the projected gradient profile implies. Zero where there is no gradient to speak of -- those samples
/// carry no edge information and the refinement's robust filter drops them.
/// Build the summed-area table over level-0 gradient energy, once per scene.
///
/// The coarse sweep currently scores every pose in the grid; at level 4 on a 7071x7071 scene only 46 of
/// 194,481 cells contain an edge, so 99.98% of its 7.0M poses are over emptiness. A block whose energy
/// cannot support a passing score can be skipped for ALL angles with one test, and because it can only drop
/// regions that no scoring pass could have accepted, it trades nothing for the speed.
///
/// Not called yet: the sweep has to be taught to consult it, and that is a separate, measurable step.
void ensure_grad_energy_sat(const ScenePyramid& scene) {
  if (scene.grad_energy_ready || scene.fields.empty()) return;
  const GradientField& field = scene.fields[0];
  const int width = field.width, height = field.height;
  if (width <= 0 || height <= 0) return;
  const size_t stride = static_cast<size_t>(width) + 1;
  scene.grad_energy_sat.assign(stride * (static_cast<size_t>(height) + 1), 0.0f);

  // SM_SAT_TWOPASS=1 splits the fused loop into its two dependency chains and puts the parallel one on the
  // pool. The fused version carries TWO serial chains per pixel -- `row_sum += magnitude` and the
  // store-to-load of the previous row's table entry -- which is why it measures 1.9 ns per pixel, about 8.6
  // cycles for three loads, a square root, two adds and a store.
  //
  // The split is exact, elementwise, and that is the point of doing it this way. The fused loop computes
  //   sat[i+1][j+1] = sat[i][j+1] + rowprefix_i(j)
  // where rowprefix_i(j) is a left-to-right sum over the row. Pass 1 produces exactly that number, with the
  // same association; pass 2 performs exactly that one addition, with the same two operands. So neither the
  // row order in pass 1 nor any vector width in pass 2 can change a single element, and `sat_hash` on the
  // timing line is the proof rather than the argument.
  static const bool two_pass = [] {
    const char* env = std::getenv("SM_SAT_TWOPASS");
    return env != nullptr && std::atoi(env) != 0;
  }();
  if (two_pass) {
    // Stored on `scene` (per-call / pooled) rather than a function-local static so
    // concurrent sm_find_model() calls on different camera threads never race, while
    // still remaining shared across parallel_chunks workers for this scene.
    std::vector<float>& row_prefix = scene.grad_energy_row_prefix;
    row_prefix.resize(static_cast<size_t>(width) * height);
    // parallel_chunks concatenates each worker's result, so the body has to return a container; this pass
    // returns none, because it writes into row_prefix rather than producing anything to merge.
    auto pass1 = [&](int first, int last) -> std::vector<char> {
      for (int row = first; row < last; ++row) {
        const size_t base = static_cast<size_t>(row) * width;
        float run = 0.0f;
        for (int col = 0; col < width; ++col) {
          const float gx = field.gx[base + col], gy = field.gy[base + col];
          run += std::sqrt(gx * gx + gy * gy);
          row_prefix[base + col] = run;
        }
      }
      return {};
    };
    parallel_chunks(height, pass1);
    // Pass 2 is serial along rows by construction and elementwise across columns, so it vectorises without
    // touching any element's operands.
    for (int row = 0; row < height; ++row) {
      float* current = &scene.grad_energy_sat[(static_cast<size_t>(row) + 1) * stride];
      const float* previous = &scene.grad_energy_sat[static_cast<size_t>(row) * stride];
      const float* source = &row_prefix[static_cast<size_t>(row) * width];
      int col = 0;
#if defined(__AVX2__)
      for (; col + 8 <= width; col += 8) {
        const __m256 p = _mm256_loadu_ps(previous + col + 1);
        const __m256 s = _mm256_loadu_ps(source + col);
        _mm256_storeu_ps(current + col + 1, _mm256_add_ps(p, s));
      }
#endif
      for (; col < width; ++col) current[col + 1] = previous[col + 1] + source[col];
    }
    scene.grad_energy_ready = true;
    return;
  }

  for (int row = 0; row < height; ++row) {
    float row_sum = 0.0f;
    for (int col = 0; col < width; ++col) {
      const size_t index = static_cast<size_t>(row) * width + col;
      const float gx = field.gx[index], gy = field.gy[index];
      // Magnitude, not magnitude squared: it is scale-comparable with a score that is a mean of cosines.
      row_sum += std::sqrt(gx * gx + gy * gy);
      scene.grad_energy_sat[(static_cast<size_t>(row) + 1) * stride + col + 1] =
          scene.grad_energy_sat[static_cast<size_t>(row) * stride + col + 1] + row_sum;
    }
  }
  scene.grad_energy_ready = true;
  if (std::getenv("SM_TIMING") != nullptr) {
    double total = 0.0;
    for (float v : scene.grad_energy_sat) total += v;
    std::fprintf(stderr, "  sat: built %dx%d stride=%zu entries=%zu total=%.1f last=%.1f\n",
                 width, height, stride, scene.grad_energy_sat.size(), total,
                 scene.grad_energy_sat.empty() ? -1.0 : scene.grad_energy_sat.back());
  }
}

/// Energy in an inclusive rectangle, four lookups and three adds.
inline float grad_energy_rect(const ScenePyramid& scene, int r0, int c0, int r1, int c1) {
  if (!scene.grad_energy_ready || scene.fields.empty()) return 0.0f;
  // Clamp into the level-0 field. Without this, a block near the right or bottom edge indexes past the end
  // of the summed-area table -- an out-of-bounds read, which crashed the probe. That crash is why every
  // pre-screen run printed no timing line at all (the harness reported -1), and it is why three rounds of
  // reasoning from the match count could not find the cause: there was no result to reason from.
  const int h = scene.fields[0].height, w = scene.fields[0].width;
  if (r0 < 0) r0 = 0;
  if (c0 < 0) c0 = 0;
  if (r1 > h - 1) r1 = h - 1;
  if (c1 > w - 1) c1 = w - 1;
  if (r1 < r0 || c1 < c0) return 0.0f;
  const size_t stride = static_cast<size_t>(scene.fields[0].width) + 1;
  const float* s = scene.grad_energy_sat.data();
  const size_t a = static_cast<size_t>(r0) * stride + c0;
  const size_t b = static_cast<size_t>(r0) * stride + c1 + 1;
  const size_t c = static_cast<size_t>(r1 + 1) * stride + c0;
  const size_t d = static_cast<size_t>(r1 + 1) * stride + c1 + 1;
  return s[d] - s[b] - s[c] + s[a];
}

void ensure_edge_offset_field(const ScenePyramid& scene) {
  if (scene.edge_offset_ready || scene.fields.empty()) return;
  ensure_scene_level_full(scene, 0, true);
  const GradientField& field = scene.fields[0];
  const int width = field.width, height = field.height;
  scene.edge_offset_field.assign(static_cast<size_t>(width) * height, 0.0f);
  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col) {
      const size_t index = static_cast<size_t>(row) * width + col;
      double gx = field.gx[index], gy = field.gy[index];
      // The direction the profile is scanned along is the pixel's own gradient direction, which on a
      // real edge is a coarse and noisy quantity -- it varies pixel to pixel. Round 7's theory is that
      // this noise reaches the ANGLE arm through the projection factor (the translation entries depend
      // only on the model normal). SM_FIELD_SMOOTH=1 averages the gradient over a 5x5 neighbourhood
      // before normalising, which is a falsifiable test of that: if the theory holds, the angle should
      // improve while the translation barely moves.
      static const bool smooth_dir = [] {
        const char* env = std::getenv("SM_FIELD_SMOOTH");
        return env != nullptr && std::atoi(env) != 0;
      }();
      if (smooth_dir) {
        double sx = 0.0, sy = 0.0;
        for (int dr = -2; dr <= 2; ++dr) {
          const int rr = row + dr;
          if (rr < 0 || rr >= height) continue;
          for (int dc = -2; dc <= 2; ++dc) {
            const int cc = col + dc;
            if (cc < 0 || cc >= width) continue;
            const size_t k = static_cast<size_t>(rr) * width + cc;
            sx += field.gx[k];
            sy += field.gy[k];
          }
        }
        if (std::sqrt(sx * sx + sy * sy) > 1e-9) { gx = sx; gy = sy; }
      }
      const double norm = std::sqrt(gx * gx + gy * gy);
      if (norm < 1e-6) continue;
      // edge_offset_profile_centroid_once samples along (row + ny*t, col + nx*t), so the column
      // component pairs with gx and the row component with gy.
      // edge_offset_profile_centroid forwards to its _once variant (image.cpp:443); the iterator
      // variant was measured to double the bias, so the single shot is what is used.
      const double offset =
          edge_offset_profile_centroid(field, static_cast<double>(row),
                                       static_cast<double>(col), gx / norm, gy / norm);
      if (offset > 1e8) continue;  // no usable profile
      scene.edge_offset_field[index] = static_cast<float>(offset);
    }
  }
  scene.edge_offset_ready = true;
}

/// The signed distance along the model normal between the projected model point and an INTERPOLATED
/// corresponding edge position -- the reference's own residual form.
///
/// docs/reverse.md section 40 read the six per-point arrays live at the residual kernel's entry and
/// showed they are: two coordinate pairs and a unit normal. So the residual is
///
///     | (p_model - p_image) . n |
///
/// a distance in pixels, whose Jacobian is the unit normal -- the same Jacobian our accumulators
/// already use. The one thing that differs from our shipped refiner is the SOURCE of `p_image`: the
/// reference reads it from a precomputed array, so it is interpolated and therefore continuous, while
/// ours comes from a discrete nearest-edge search whose quantisation bias changes with pose angle.
///
/// Why the POSITION is interpolated and not the distance: a distance field is V-shaped at the edge, so
/// bilinear interpolation of it systematically overestimates. Measured (docs/status.md, round 3):
/// interpolating the distance transform improves the translation from 0.2902 to 0.2635 px but costs
/// angle, -0.0090 to -0.0793 deg. Interpolating coordinates has no such kink.
///
/// Returns the signed offset in pixels, or a large sentinel when the sample is not available.
double nn_continuous_offset(const ShapeModel& model, const ScenePyramid& scene, double px,
                            double py, double model_row, double model_col, double cap) {
  if (scene.nn_nearest.empty() || scene.edge_rows.empty() || scene.fields.empty())
    return cap;
  const int width = scene.fields[0].width;
  const int height = scene.fields[0].height;
  if (!(px >= 0.0 && py >= 0.0 && px <= width - 1.0 && py <= height - 1.0)) return cap;

  const int r0 = static_cast<int>(py), c0 = static_cast<int>(px);
  const int r1 = std::min(r0 + 1, height - 1);
  const int c1 = std::min(c0 + 1, width - 1);
  const double fr = py - r0, fc = px - c0;

  // Bilinear interpolation of the nearest edge point's COORDINATES, which is a smooth function of the
  // sample position -- unlike the distance to that point.
  double edge_r = 0.0, edge_c = 0.0;
  const int corners[4][2] = {{r0, c0}, {r0, c1}, {r1, c0}, {r1, c1}};
  const double weights[4] = {(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc};
  for (int k = 0; k < 4; ++k) {
    const size_t pixel = static_cast<size_t>(corners[k][0]) * width + corners[k][1];
    if (pixel >= scene.nn_nearest.size()) return cap;
    const int32_t index = scene.nn_nearest[pixel];
    if (index < 0) return cap;
    const size_t e = static_cast<size_t>(index);
    if (e >= scene.edge_rows.size() || e >= scene.edge_cols.size()) return cap;
    edge_r += weights[k] * scene.edge_rows[e];
    edge_c += weights[k] * scene.edge_cols[e];
  }

  // The signed offset along the normal, in pixels. `px` is a column and `py` a row, so the column
  // component of the difference pairs with model_col and the row component with model_row.
  const double offset = (edge_c - px) * model_col + (edge_r - py) * model_row;
  return offset;
}


/// objective is called a few hundred times per iteration.
double nn_robust_threshold(const ShapeModel& model, const ScenePyramid& scene,
                           const ModelLevel& level, double cos_a, double sin_a,
                           double row_scale, double col_scale, double row, double column,
                           int stride) {
  if (!mad_enabled()) return nn_cap();
  static thread_local std::vector<double> distances;
  distances.clear();
  const double cap = nn_cap();
  for (size_t i = 0; i < level.points.size(); i += static_cast<size_t>(stride)) {
    const ModelPoint& point = level.points[i];
    const double px = col_scale * (cos_a * point.x + sin_a * point.y) + column;
    const double py = row_scale * (-sin_a * point.x + cos_a * point.y) + row;
    const double model_row = -sin_a * point.nx + cos_a * point.ny;
    const double model_col = cos_a * point.nx + sin_a * point.ny;
    distances.push_back(nearest_edge_distance_squared(scene, px, py, cap, model_row,
                                                      model_col));
  }
  if (distances.size() < 8) return cap;
  const std::size_t middle = distances.size() / 2;
  std::nth_element(distances.begin(), distances.begin() + middle, distances.end());
  const double threshold = distances[middle] * kMadSigma;
  // Never widen past the shipped cap: tightening is the only direction this change is allowed to go,
  // so a degenerate median cannot make the objective accept points it previously rejected.
  return threshold < cap ? threshold : cap;
}

int nn_rings() {
  static const int value = [] {
    const char* env = std::getenv("SM_NN_RINGS");
    if (env == nullptr) return 3;
    const int parsed = std::atoi(env);
    return parsed > 0 ? parsed : 3;
  }();
  return value;
}

/// Set by the sub-pixel descent: false makes nearest_edge_distance_squared return the
/// interpolated distance transform value without the per-point cell search. The descent
/// turns it off for the early iterations (which only need to find the basin) and back on
/// for the final ones, so the answer is still decided by the exact objective.
thread_local bool g_nn_use_cell_search = true;

double nearest_edge_distance_squared(const ScenePyramid& scene, double px,
                                     double py, double cap,
                                     double model_row = 1.0,
                                     double model_col = 0.0) {
  (void)model_row;
  (void)model_col;
  if (nn_read_counting()) ++g_nn_dist_calls;
  constexpr double kGridCell = 2.0;
  const int grid_width = scene.nn_grid_width;
  const int grid_height = scene.nn_grid_height;
  if (grid_width <= 0 || grid_height <= 0) return cap;
  if (px < 0.0 || py < 0.0) return cap;
  const std::vector<std::vector<int>>& cells = scene.nn_cells;

  // SM_NN_FAST=1 uses the distance transform to jump straight to the nearest edge
  // and then searches only the 3x3 cells around that estimate, instead of walking
  // rings outward from the model point. The estimate is first-order, so it can land
  // one cell away; the neighbourhood covers that. The exact search remains the
  // default until this is shown not to cost accuracy on clip-free data.
  static const bool fast = [] {
    // Default ON: measured against the clip-free table the DT-guided search is not
    // only 2.6x faster (sub-pixel 21 ms -> 8 ms) but slightly MORE accurate
    // (30 deg 0.343 -> 0.305 px, shipped pair's column error -0.532 -> -0.141 px),
    // and every golden detection count is unchanged. SM_NN_FAST=0 restores the exact
    // ring search. (The earlier rejection of this idea was measured on the clipped
    // scenes, which were invalid at large angles.)
    const char* env = std::getenv("SM_NN_FAST");
    return env == nullptr || std::atoi(env) != 0;
  }();
  if (fast) {
    const int width = scene.fields.empty() ? 0 : scene.fields[0].width;
    const int height = scene.fields.empty() ? 0 : scene.fields[0].height;
    const std::vector<float>& dt = scene.nn_distance;
    if (!dt.empty() && px <= width - 1.0 && py <= height - 1.0) {
      const int r0 = static_cast<int>(py), c0 = static_cast<int>(px);
      const int r1 = std::min(r0 + 1, height - 1);
      const int c1 = std::min(c0 + 1, width - 1);
      const double fr = py - r0, fc = px - c0;
      if (nn_read_counting()) g_nn_dt_taps.fetch_add(4, std::memory_order_relaxed);
      const double d00 = dt[static_cast<size_t>(r0) * width + c0];
      const double d01 = dt[static_cast<size_t>(r0) * width + c1];
      const double d10 = dt[static_cast<size_t>(r1) * width + c0];
      const double d11 = dt[static_cast<size_t>(r1) * width + c1];
      const double distance = d00 * (1 - fr) * (1 - fc) + d01 * (1 - fr) * fc +
                              d10 * fr * (1 - fc) + d11 * fr * fc;
      if (distance >= cap) return cap;
      // SM_NN_DT_ONLY=1 returns the interpolated distance transform value directly,
      // skipping the per-point search through the candidate cell. The DT already holds
      // the distance to the nearest edge pixel, and this objective only compares poses,
      // so the refinement of that distance may be unnecessary -- measured below.
      static const int dt_only_mode = [] {
        const char* env = std::getenv("SM_NN_DT_ONLY");
        return env == nullptr ? 0 : std::atoi(env);
      }();
      // Mode 1 returns the DT value always; mode 2 only while the descent says so
      // (SM_NN_DT_ONLY=2, the "cheap early, exact late" schedule).
      // Mode 3 is the per-point hybrid: the distance transform is exact (Felzenszwalb
      // Euclidean, squared distances in scene.nn_distance) but it is built from the
      // integer-rounded edge points and is then BILINEARLY interpolated, and a distance
      // field is V-shaped near an edge, where bilinear interpolation systematically
      // overestimates. Points close enough to the edge for that to matter take the
      // exact search; the rest take the cheap value. SM_NN_DT_NEAR sets the threshold.
      if (dt_only_mode == 3) {
        static const double near = [] {
          const char* env = std::getenv("SM_NN_DT_NEAR");
          const double parsed = env == nullptr ? 1.5 : std::atof(env);
          return parsed > 0.0 ? parsed : 1.5;
        }();
        if (distance >= near) return distance * distance;
      }
      const bool use_dt_only =
          dt_only_mode == 1 || (dt_only_mode == 2 && !g_nn_use_cell_search);
      if (use_dt_only) return distance * distance;

      // SM_NN_SIGNED=1: the SIGNED distance along the model normal to the nearest edge,
      // taken from the distance transform's own gradient: s = -d * (grad d . n). This is a
      // smooth function of the pose, so the correspondence cannot jump to a different edge
      // point as the pose moves -- which is the shape of the measured defect: a coherent,
      // angle-dependent offset field in exactly the correspondences that do jump.
      static const bool signed_mode = [] {
        const char* env = std::getenv("SM_NN_SIGNED");
        return env != nullptr && std::atoi(env) != 0;
      }();
      if (signed_mode) {
        const int rm = std::max(r0 - 1, 0), rp = std::min(r0 + 2, height - 1);
        const int cm = std::max(c0 - 1, 0), cp = std::min(c0 + 2, width - 1);
        const double dr = (dt[static_cast<size_t>(r0) * width + cm] -
                           dt[static_cast<size_t>(r0) * width + cp]) *
                          0.5;
        const double dc = (dt[static_cast<size_t>(rm) * width + c0] -
                           dt[static_cast<size_t>(rp) * width + c0]) *
                          0.5;
        const double projection = dr * model_row + dc * model_col;
        const double signed_distance = -distance * projection;
        return signed_distance * signed_distance;
      }

      // SM_NN_FEATURE=1: take the nearest edge point from the nearest-feature distance
      // transform instead of scanning the cell grid. The transform is exact, so the
      // payload of the nearest of the four bilinear taps is the exact nearest edge point;
      // this removes the cell-list probe (a pointer chase into a separate heap
      // allocation per cell) which the measurements identified as the sub-pixel
      // bottleneck. The four taps are checked and the best distance kept, so a payload
      // that is one pixel stale cannot cost accuracy.
      static const bool use_feature = [] {
        const char* env = std::getenv("SM_NN_FEATURE");
        return env != nullptr && std::atoi(env) != 0;
      }();
      if (use_feature && !scene.nn_nearest.empty()) {
        double feature_best = cap;
        const size_t taps[4] = {static_cast<size_t>(r0) * width + c0,
                                static_cast<size_t>(r0) * width + c1,
                                static_cast<size_t>(r1) * width + c0,
                                static_cast<size_t>(r1) * width + c1};
        int seen[4] = {-1, -1, -1, -1};
        for (int k = 0; k < 4; ++k) {
          const int32_t index = scene.nn_nearest[taps[k]];
          ++g_nn_feature_taps;
          if (index < 0 || index >= static_cast<int32_t>(scene.edge_points.size()))
            continue;
          bool duplicate = false;
          for (int j = 0; j < k; ++j)
            if (seen[j] == index) duplicate = true;
          if (duplicate) continue;
          seen[k] = index;
          const EdgePoint& target = scene.edge_points[static_cast<size_t>(index)];
          const double dr = target.row - py;
          const double dc = target.col - px;
          const double squared = dr * dr + dc * dc;
          if (squared < feature_best) feature_best = squared;
        }
        if (feature_best < cap) return feature_best;
      }

      // SM_NN_LOCAL_CELLS=1: when the distance transform already says the point is
      // close to an edge, the nearest edge point must lie inside a small disc around
      // the point, so scanning the cells around the POINT finds it without the four
      // extra scattered loads the gradient estimate needs (the fast path does eight
      // distance-transform loads per model point, four of them only to estimate where
      // the nearest edge is). Measured below.
      static const bool local_cells = [] {
        const char* env = std::getenv("SM_NN_LOCAL_CELLS");
        return env != nullptr && std::atoi(env) != 0;
      }();
      if (local_cells && distance <= 3.0) {
        const int span = std::max(1, static_cast<int>(std::ceil(distance / kGridCell)));
        const int gx0 = static_cast<int>(px / kGridCell);
        const int gy0 = static_cast<int>(py / kGridCell);
        double local_best = cap;
        for (int dy = -span; dy <= span; ++dy) {
          for (int dx = -span; dx <= span; ++dx) {
            const int gx = gx0 + dx, gy = gy0 + dy;
            if (gx < 0 || gy < 0 || gx >= grid_width || gy >= grid_height) continue;
            for (const int index :
                 cells[static_cast<size_t>(gy) * grid_width + gx]) {
              const EdgePoint& target =
                  scene.edge_points[static_cast<size_t>(index)];
              const double dr = target.row - py;
              const double dc = target.col - px;
              const double squared = dr * dr + dc * dc;
              if (squared < local_best) local_best = squared;
            }
          }
        }
        if (local_best < cap) return local_best;
      }

      const int rm = std::max(r0 - 1, 0), rp = std::min(r0 + 2, height - 1);
      const int cm = std::max(c0 - 1, 0), cp = std::min(c0 + 2, width - 1);
      const double grad_row =
          (dt[static_cast<size_t>(rp) * width + c0] -
           dt[static_cast<size_t>(rm) * width + c0]) *
          0.5;
      const double grad_col =
          (dt[static_cast<size_t>(r0) * width + cp] -
           dt[static_cast<size_t>(r0) * width + cm]) *
          0.5;
      const double est_row = py - distance * grad_row;
      const double est_col = px - distance * grad_col;
      const int ex = static_cast<int>(est_col / kGridCell);
      const int ey = static_cast<int>(est_row / kGridCell);
      // SM_NN_CELLS is the radius in cells around the DT estimate. The default 0
      // (the estimate's own cell) is 2.5 ms faster than 1 (3x3) on the shipped pair
      // with the same detection counts and an equivalent accuracy table (45 deg
      // improves 0.554 -> 0.455 px, 30 deg degrades 0.305 -> 0.343 px).
      static const int cell_span = [] {
        const char* env = std::getenv("SM_NN_CELLS");
        const int parsed = env == nullptr ? 0 : std::atoi(env);
        return parsed >= 0 ? parsed : 0;
      }();
      double best = cap;
      for (int dy = -cell_span; dy <= cell_span; ++dy) {
        for (int dx = -cell_span; dx <= cell_span; ++dx) {
          const int gx = ex + dx, gy = ey + dy;
          if (gx < 0 || gy < 0 || gx >= grid_width || gy >= grid_height) continue;
          for (const int index : cells[static_cast<size_t>(gy) * grid_width + gx]) {
            const EdgePoint& target = scene.edge_points[static_cast<size_t>(index)];
            const double dr = target.row - py;
            const double dc = target.col - px;
            const double squared = dr * dr + dc * dc;
            if (squared < best) best = squared;
          }
        }
      }
      return best;
    }
  }

  const int cx0 = static_cast<int>(px / kGridCell);
  const int cy0 = static_cast<int>(py / kGridCell);
  double best = cap;
  for (int ring = 1; ring <= nn_rings() && best >= cap; ++ring) {
    for (int dy = -ring; dy <= ring; ++dy) {
      for (int dx = -ring; dx <= ring; ++dx) {
        if (std::max(std::abs(dy), std::abs(dx)) != ring) continue;
        const int gx = cx0 + dx, gy = cy0 + dy;
        if (gx < 0 || gy < 0 || gx >= grid_width || gy >= grid_height) continue;
        for (const int index : cells[static_cast<size_t>(gy) * grid_width + gx]) {
          const EdgePoint& target = scene.edge_points[static_cast<size_t>(index)];
          const double dr = target.row - py;
          const double dc = target.col - px;
          const double squared = dr * dr + dc * dc;
          if (squared < best) best = squared;
        }
      }
    }
  }
  return best;
}

/// Mean squared distance from the transformed model points to the nearest real
/// edge point (capped at 2 px), by exact ring search. This is the ARBITER between
/// the two refinements, so it stays exact: it runs only twice per candidate,
/// whereas the objectives inside the coordinate descent run hundreds of times and
/// use the fast distance-transform descent. Swapping this to the approximate
/// version made 10-30 deg accuracy fall from 0.057-0.242 px to 0.147-0.339 px by
/// mis-ranking the candidates.
/// Loads eight floats with the given stride from a contiguous array.
static inline __m256 strided_load(const float* base, size_t start, int stride) {
  const __m128 lo = _mm_set_ps(base[start + static_cast<size_t>(3) * stride],
                               base[start + static_cast<size_t>(2) * stride],
                               base[start + static_cast<size_t>(1) * stride],
                               base[start]);
  const __m128 hi = _mm_set_ps(base[start + static_cast<size_t>(7) * stride],
                               base[start + static_cast<size_t>(6) * stride],
                               base[start + static_cast<size_t>(5) * stride],
                               base[start + static_cast<size_t>(4) * stride]);
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

/// AVX2 version of the sub-pixel objective for the case where EVERY model point is
/// used (stride 1), which is where most of the stage's point visits happen.
///
/// The key point: the exact nearest-edge lookup is vectorisable. The nearest-feature
/// transform gives, for each of the four bilinear taps, the index of the nearest edge
/// point; gathering those payloads (4 gathers) and then the points' coordinates from the
/// SoA arrays (8 gathers) yields the exact squared distance for eight model points at
/// once, in place of eight scalar lookups that each chase a cell-list pointer. The
/// minimum over the four taps is taken so a payload that is one pixel stale cannot cost
/// accuracy.
///
/// Returns -1 when any lane falls outside the valid sampling area, so the caller keeps
/// the scalar path for those poses.
double nn_objective_simd(const ShapeModel& model, const ScenePyramid& scene,
                         const ModelLevel& level, double cos_a, double sin_a,
                         double row_scale, double col_scale, double row,
                         double column, int stride) {
  const size_t count = level.points.size();
  const int width = scene.fields.empty() ? 0 : scene.fields[0].width;
  const int height = scene.fields.empty() ? 0 : scene.fields[0].height;
  if (count < 16 || width < 2 || height < 2) return -1.0;
  if (scene.nn_nearest.empty() || scene.edge_rows.empty()) return -1.0;
  if (nn_read_counting()) {
    g_nn_simd_calls.fetch_add(1, std::memory_order_relaxed);
    g_nn_simd_points.fetch_add(static_cast<long>(count), std::memory_order_relaxed);
    g_nn_feature_taps.fetch_add(static_cast<long>(count), std::memory_order_relaxed);
  }

  const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
  const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
  const __m256 vrow_scale = _mm256_set1_ps(static_cast<float>(row_scale));
  const __m256 vcol_scale = _mm256_set1_ps(static_cast<float>(col_scale));
  const __m256 vrow = _mm256_set1_ps(static_cast<float>(row));
  const __m256 vcol = _mm256_set1_ps(static_cast<float>(column));
  const __m256 vmin = _mm256_set1_ps(0.0f);
  const __m256 vmax_col = _mm256_set1_ps(static_cast<float>(width) - 1.0f);
  const __m256 vmax_row = _mm256_set1_ps(static_cast<float>(height) - 1.0f);
  const __m256i iwidth = _mm256_set1_epi32(width);
  const __m256i ione = _mm256_set1_epi32(1);
  const __m256 vhuge = _mm256_set1_ps(1e18f);
  const __m256 vzero = _mm256_setzero_ps();
  const int32_t* payload = scene.nn_nearest.data();
  const float* edge_rows = scene.edge_rows.data();
  const float* edge_cols = scene.edge_cols.data();
  const int32_t edge_count = static_cast<int32_t>(scene.edge_rows.size());

  __m256 accumulator = _mm256_setzero_ps();
  size_t processed = 0;
  for (; processed + static_cast<size_t>(8) * static_cast<size_t>(stride) <= count;
       processed += static_cast<size_t>(8) * static_cast<size_t>(stride)) {
    const __m256 vx = stride == 1 ? _mm256_loadu_ps(&level.sx[processed])
                                 : strided_load(level.sx.data(), processed, stride);
    const __m256 vy = stride == 1 ? _mm256_loadu_ps(&level.sy[processed])
                                 : strided_load(level.sy.data(), processed, stride);
    __m256 px = _mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin));
    px = _mm256_fmadd_ps(px, vcol_scale, vcol);
    __m256 py = _mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin));
    py = _mm256_fmadd_ps(py, vrow_scale, vrow);
    const __m256 inside = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px, vmin, _CMP_GE_OQ),
                      _mm256_cmp_ps(py, vmin, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px, vmax_col, _CMP_LE_OQ),
                      _mm256_cmp_ps(py, vmax_row, _CMP_LE_OQ)));
    if (_mm256_movemask_ps(inside) != 0xFF) return -1.0;

    const __m256i c0 = _mm256_cvttps_epi32(px);
    const __m256i r0 = _mm256_cvttps_epi32(py);
    const __m256i base = _mm256_add_epi32(_mm256_mullo_epi32(r0, iwidth), c0);
    const __m256i taps[4] = {base, _mm256_add_epi32(base, ione),
                             _mm256_add_epi32(base, iwidth),
                             _mm256_add_epi32(_mm256_add_epi32(base, iwidth), ione)};
    __m256 best = vhuge;
    for (int k = 0; k < 4; ++k) {
      const __m256i index = _mm256_i32gather_epi32(payload, taps[k], 4);
      // A payload of -1 (or out of range) can never win: substitute zero and add a
      // penalty, then clamp with the (valid) minimum at the end.
      const __m256 valid = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
          _mm256_and_si256(_mm256_cmpgt_epi32(index, _mm256_set1_epi32(-1)),
                           _mm256_cmpgt_epi32(_mm256_set1_epi32(edge_count), index)),
          _mm256_setzero_si256()));
      const __m256i safe = _mm256_and_si256(index, _mm256_castps_si256(valid));
      const __m256 fr = _mm256_i32gather_ps(edge_rows, safe, 4);
      const __m256 fc = _mm256_i32gather_ps(edge_cols, safe, 4);
      const __m256 dr = _mm256_sub_ps(fr, py);
      const __m256 dc = _mm256_sub_ps(fc, px);
      __m256 squared = _mm256_fmadd_ps(dr, dr, _mm256_mul_ps(dc, dc));
      squared = _mm256_blendv_ps(squared, vhuge, _mm256_xor_ps(valid, vhuge));
      best = _mm256_min_ps(best, squared);
    }
    accumulator = _mm256_add_ps(accumulator, _mm256_min_ps(best, vhuge));
  }
  if (processed == 0) return -1.0;
  float lanes[8];
  _mm256_storeu_ps(lanes, accumulator);
  double sum = 0.0;
  for (float lane : lanes) sum += lane;
  return sum / static_cast<double>(processed);
}


Candidate refine_distance_gn(const ShapeModel& model, const ScenePyramid& scene,
                            const Candidate& seed, int iterations,
                            double scale_hint);

/// Runs both objectives and keeps whichever pose has the lower sub-pixel
/// nearest-neighbour distance. The score is NOT a usable arbiter here: its surface
/// is flat and displaced from the true pose (measured: lower AT the truth pose
/// than 0.7 px away), so selecting by score keeps the unrefined seed.

/// Sub-pixel refinement that MAXIMISES the similarity instead of minimising an edge
/// distance. The shipped refinement is distance-based, which is why changing the
/// similarity's functional form (SM_SCORE_POWER) could flip the preference between two
/// poses when the score is evaluated directly but never moved the reported pose
/// (measured: identical clip-free accuracy at k = 1, 2 and 3). This objective closes
/// that loop so the question "does the powered similarity prefer HALCON's pose?" can be
/// answered by the whole pipeline.
///
/// Pattern search over row, column, angle and the two scales: try +/- a step on each
/// axis, keep improvements, halve the step when no axis improves.



// Forward declarations for the auto rule (the two objectives are defined below).
/// Sub-pixel refinement against the criterion HALCON's `least_squares` mode is documented
/// to use: for every model point, localise the edge in the IMAGE along that point's own
/// normal (a constrained 1-D problem) and minimise the squared offsets. This differs from
/// refine_distance_nn, which minimises distances to an EXTRACTED CONTOUR -- positions that
/// carry the rotating resample's phase error (measured at 0.37 px for ours and 0.43 px for
/// HALCON's own edges_sub_pix on a 45 deg scene), while the direction along which the edge
/// is sought does not.
Candidate refine_distance_normal(const ShapeModel& model, const ScenePyramid& scene,
                                 const Candidate& seed, int iterations,
                                 double scale_hint) {
  if (scene.fields.empty() || model.levels.empty()) return seed;
  const GradientField& field = scene.fields[0];
  const ModelLevel& level = model.levels[0];
  const double width = field.width, height = field.height;

  // The criterion the reference manual documents for SubPixel='least_squares': for every
  // model point, localise the edge in the image ALONG THAT POINT'S OWN NORMAL (a constrained
  // 1-D problem) and minimise the squared offsets. The localiser is the gradient-profile
  // centroid, measured against two alternatives at every angle on scenes with known truth
  // (`sm_probe --localiser-bias`): its mean absolute offset is 0.0055 / 0.0384 / 0.0663 /
  // 0.0864 / 0.1178 px at 0/10/20/30/45 deg, against the grey midpoint crossing's 0.689 /
  //  0.448 / 0.462 / 0.395 / 0.432 and the parabola peak's 0.870 / 0.723 / 0.515 / 0.424 / 0.455.
  int stride = 4;
  const auto objective = [&](double row, double column, double angle,
                             double row_scale, double col_scale) {
    const double cos_a = std::cos(angle), sin_a = std::sin(angle);
    double sum = 0.0;
    int counted = 0;
    for (size_t i = 0; i < level.points.size(); i += static_cast<size_t>(stride)) {
      const ModelPoint& point = level.points[i];
      const double px = col_scale * (cos_a * point.x + sin_a * point.y) + column;
      const double py = row_scale * (-sin_a * point.x + cos_a * point.y) + row;
      if (px < 3.0 || py < 3.0 || px > width - 4.0 || py > height - 4.0) continue;
      const double nx = cos_a * point.nx + sin_a * point.ny;
      const double ny = -sin_a * point.nx + cos_a * point.ny;
      // NOTE the argument order: nx is the COLUMN component and ny the ROW component,
      // and the localiser samples along (row + ny*offset, col + nx*offset). Passing
      // them the other way round samples along the transposed direction -- an error
      // this line carried until it was checked against the definition.
      const double offset = edge_offset_profile_centroid(field, py, px, nx, ny);
      if (offset > 1e8) continue;
      sum += offset * offset;
      ++counted;
    }
    return counted > 0 ? sum / static_cast<double>(counted) : 1e9;
  };

  Candidate pose = seed;
  double best = objective(pose.row, pose.column, pose.angle, pose.row_scale,
                          pose.col_scale);
  double row_step = 0.5, column_step = 0.5, angle_step = 0.25 * kPi / 180.0;
  double scale_step = scale_hint > 0.0 ? scale_hint : 0.0;
  // The same descent machinery the edge-distance criterion uses, so the two criteria can be
  // compared on equal terms: five axes, steps halved per iteration, the same trust bound
  // (2.5 px and 0.08 rad), and a stride schedule that ends on every model point.
  for (int iteration = 0; iteration < iterations; ++iteration) {
    bool improved = true;
    while (improved) {
      improved = false;
      struct Axis {
        double* value;
        double step;
      };
      const Axis axes[5] = {{&pose.row, row_step},
                            {&pose.column, column_step},
                            {&pose.angle, angle_step},
                            {&pose.row_scale, scale_step},
                            {&pose.col_scale, scale_step}};
      for (const Axis& axis : axes) {
        if (axis.value == nullptr) continue;
        for (const double direction : {-1.0, 1.0}) {
          const double original = *axis.value;
          *axis.value = original + direction * axis.step;
          const double dr = pose.row - seed.row;
          const double dc = pose.column - seed.column;
          double da = pose.angle - seed.angle;
          while (da > kPi) da -= 2 * kPi;
          while (da < -kPi) da += 2 * kPi;
          const bool outside =
              dr * dr + dc * dc > 2.5 * 2.5 || std::fabs(da) > 0.08;
          const double value =
              outside ? 1e9
                      : objective(pose.row, pose.column, pose.angle, pose.row_scale,
                                  pose.col_scale);
          if (value < best - 1e-9) {
            best = value;
            improved = true;
          } else {
            *axis.value = original;
          }
        }
      }
    }
    row_step *= 0.5;
    column_step *= 0.5;
    angle_step *= 0.5;
    scale_step *= 0.5;
    if (iteration == iterations - 3) stride = 1;
  }
  // Two corrections at the tail, both well-founded:
  //
  // (1) `.score` must be the SIMILARITY, not the objective. Every other refiner reports
  //     score_pose() there, and a Candidate carrying an edge-distance cost in the field the rest
  //     of the pipeline reads as a score is a latent defect -- this refiner shipped with it.
  // (2) The same safety net the edge-distance refiner has: a refinement that visibly damages the
  //     similarity is rejected and the seed's pose is kept. The continuity measurement of round 43
  //     showed this refiner tracks a continuous displacement at HALCON's own level (slope 0.9526,
  //     residual 0.0320 px, against the default's 0.2474 / 0.3758) while being 0.056 px worse on
  //     the real image and 0.075 px worse at 45 deg -- and unlike refine_distance_nn it had no
  //     guard against a spurious basin. The trade is now measured on both sides.
  const double refined_score = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  const double seed_score = score_pose(model, scene, 0, seed.row, seed.column, seed.angle, 0.0);
  if (refined_score + 0.02 < seed_score) {
    Candidate fallback = seed;
    fallback.score = seed_score;
    return fallback;
  }
  pose.score = refined_score;
  return pose;
}

/// The score as HALCON defines it: a model point counts when an edge is present at its
/// transformed position (image gradient magnitude at the model's own min_contrast) and the
/// direction agrees. Used for the REPORTED score only -- the search's internals keep the
/// smooth mean of cosines, which is the better objective to optimise, so the criterion's
/// step-like value cannot perturb the coarse-to-fine path.
double score_under_halcon_criterion(const ShapeModel& model, const ScenePyramid& scene,
                                    int level, double row, double column, double angle,
                                    double row_scale, double col_scale) {
  if (ignores_local_polarity(model))
    return score_at_aniso(model, scene, level, std::cos(angle), std::sin(angle),
                          row_scale, col_scale, row, column, 0.0);
  if (level < 0 || level >= model.num_levels() || level >= scene.levels()) return 0.0;
  const ModelLevel& model_level = model.levels[static_cast<size_t>(level)];
  const GradientField& field = scene.fields[static_cast<size_t>(level)];
  if (model_level.points.empty()) return 0.0;
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  const double tolerance = 0.7;
  static const bool soft_criterion = [] {
    const char* env = std::getenv("SM_SOFT_CRITERION");
    return env != nullptr && std::atoi(env) != 0;
  }();
  static const bool criterion_evaluated = [] {
    const char* env = std::getenv("SM_CRITERION_EVALUATED");
    return env != nullptr && std::atoi(env) != 0;
  }();
  const size_t n_pts = model_level.points.size();
  double count = 0.0;
  double evaluated = 0.0;
  size_t i = 0;
#if defined(__AVX2__)
  if (!soft_criterion && !criterion_evaluated && n_pts >= 8 &&
      model_level.sx.size() == n_pts && field.width >= 3 && field.height >= 3) {
    const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
    const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
    const __m256 vrsc = _mm256_set1_ps(static_cast<float>(row_scale));
    const __m256 vcsc = _mm256_set1_ps(static_cast<float>(col_scale));
    const __m256 vrow = _mm256_set1_ps(static_cast<float>(row));
    const __m256 vcol = _mm256_set1_ps(static_cast<float>(column));
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vmax_c = _mm256_set1_ps(static_cast<float>(field.width - 2));
    const __m256 vmax_r = _mm256_set1_ps(static_cast<float>(field.height - 2));
    const double criterion_min_mag = ignores_local_polarity(model)
        ? local_min_magnitude(model) : model.min_contrast;
    const __m256 vmin_c2 = _mm256_set1_ps(
        static_cast<float>(criterion_min_mag * criterion_min_mag));
    const __m256 vtol = _mm256_set1_ps(static_cast<float>(tolerance));
    const __m256i iwidth = _mm256_set1_epi32(field.width);
    const __m256i istep1 = _mm256_set1_epi32(1);
    const float* gx_p = field.gx.data();
    const float* gy_p = field.gy.data();
    int hit_total = 0;
    for (; i + 8 <= n_pts; i += 8) {
      const __m256 vx = _mm256_loadu_ps(&model_level.sx[i]);
      const __m256 vy = _mm256_loadu_ps(&model_level.sy[i]);
      __m256 px = _mm256_fmadd_ps(_mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin)),
                                  vcsc, vcol);
      __m256 py = _mm256_fmadd_ps(_mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin)),
                                  vrsc, vrow);
      const __m256 inside = _mm256_and_ps(
          _mm256_and_ps(_mm256_cmp_ps(px, vzero, _CMP_GE_OQ),
                        _mm256_cmp_ps(py, vzero, _CMP_GE_OQ)),
          _mm256_and_ps(_mm256_cmp_ps(px, vmax_c, _CMP_LE_OQ),
                        _mm256_cmp_ps(py, vmax_r, _CMP_LE_OQ)));
      const int in_mask = _mm256_movemask_ps(inside);
      if (in_mask == 0) continue;
      const __m256i r0 = _mm256_cvttps_epi32(py);
      const __m256i c0 = _mm256_cvttps_epi32(px);
      const __m256 fr = _mm256_sub_ps(py, _mm256_cvtepi32_ps(r0));
      const __m256 fc = _mm256_sub_ps(px, _mm256_cvtepi32_ps(c0));
      const __m256i vmask = _mm256_castps_si256(inside);
      const __m256i base = _mm256_add_epi32(_mm256_mullo_epi32(r0, iwidth), c0);
      const __m256i i00 = _mm256_and_si256(base, vmask);
      const __m256i i01 = _mm256_and_si256(_mm256_add_epi32(base, istep1), vmask);
      const __m256i i10 = _mm256_and_si256(_mm256_add_epi32(base, iwidth), vmask);
      const __m256i i11 = _mm256_and_si256(
          _mm256_add_epi32(_mm256_add_epi32(base, iwidth), istep1), vmask);
      const __m256 w00 = _mm256_mul_ps(_mm256_sub_ps(vone, fr), _mm256_sub_ps(vone, fc));
      const __m256 w01 = _mm256_mul_ps(_mm256_sub_ps(vone, fr), fc);
      const __m256 w10 = _mm256_mul_ps(fr, _mm256_sub_ps(vone, fc));
      const __m256 w11 = _mm256_mul_ps(fr, fc);
      const __m256 gxv = _mm256_add_ps(
          _mm256_add_ps(_mm256_mul_ps(_mm256_i32gather_ps(gx_p, i00, 4), w00),
                        _mm256_mul_ps(_mm256_i32gather_ps(gx_p, i01, 4), w01)),
          _mm256_add_ps(_mm256_mul_ps(_mm256_i32gather_ps(gx_p, i10, 4), w10),
                        _mm256_mul_ps(_mm256_i32gather_ps(gx_p, i11, 4), w11)));
      const __m256 gyv = _mm256_add_ps(
          _mm256_add_ps(_mm256_mul_ps(_mm256_i32gather_ps(gy_p, i00, 4), w00),
                        _mm256_mul_ps(_mm256_i32gather_ps(gy_p, i01, 4), w01)),
          _mm256_add_ps(_mm256_mul_ps(_mm256_i32gather_ps(gy_p, i10, 4), w10),
                        _mm256_mul_ps(_mm256_i32gather_ps(gy_p, i11, 4), w11)));
      const __m256 mag2 = _mm256_fmadd_ps(gxv, gxv, _mm256_mul_ps(gyv, gyv));
      const __m256 strong = _mm256_and_ps(inside, _mm256_cmp_ps(mag2, vmin_c2, _CMP_GE_OQ));
      const __m256 vnx = _mm256_loadu_ps(&model_level.snx[i]);
      const __m256 vny = _mm256_loadu_ps(&model_level.sny[i]);
      const __m256 rx = _mm256_fmadd_ps(vnx, vcos, _mm256_mul_ps(vny, vsin));
      const __m256 ry = _mm256_fmsub_ps(vny, vcos, _mm256_mul_ps(vnx, vsin));
      const __m256 dot = _mm256_fmadd_ps(gxv, rx, _mm256_mul_ps(gyv, ry));
      const __m256 mag = _mm256_sqrt_ps(_mm256_max_ps(mag2, _mm256_set1_ps(1e-20f)));
      const __m256 agree = ignores_polarity(model)
          ? _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), dot),
                          _mm256_mul_ps(vtol, mag), _CMP_GE_OQ)
          : _mm256_cmp_ps(dot, _mm256_mul_ps(vtol, mag), _CMP_GE_OQ);
      hit_total += __builtin_popcount(_mm256_movemask_ps(_mm256_and_ps(strong, agree)));
    }
    count = static_cast<double>(hit_total);
  }
#endif
  for (; i < n_pts; ++i) {
    const ModelPoint& point = model_level.points[i];
    const double px = col_scale * (cos_a * point.x + sin_a * point.y) + column;
    const double py = row_scale * (-sin_a * point.x + cos_a * point.y) + row;
    float gx = 0, gy = 0;
    if (!sample_gradient(field, static_cast<float>(py), static_cast<float>(px), &gx, &gy))
      continue;
    const double magnitude = std::sqrt(static_cast<double>(gx) * gx +
                                       static_cast<double>(gy) * gy);
    if (magnitude < (ignores_local_polarity(model) ? local_min_magnitude(model)
                                                   : model.min_contrast))
      continue;
    ++evaluated;
    const double rx = cos_a * point.nx + sin_a * point.ny;
    const double ry = -sin_a * point.nx + cos_a * point.ny;
    const double cosine = (gx * rx + gy * ry) / magnitude;
    const double criterion_cosine = ignores_polarity(model)
        ? std::fabs(cosine) : cosine;
    if (soft_criterion) {
      count += criterion_cosine > 0.0 ? criterion_cosine : 0.0;
    } else if (criterion_cosine >= tolerance) {
      count += 1.0;
    }
  }
  if (criterion_evaluated && evaluated > 0.0 &&
      evaluated < 0.9 * static_cast<double>(n_pts))
    return count / evaluated;
    return count / static_cast<double>(model_level.points.size());
}

/// Translation-only similarity descent, composed after the edge-distance refinement.
///
/// The two objectives fail in different ways, measured on the same data: the edge-distance
/// criterion is exact at phase 0 but carries a 0.33 px error at quarter-pixel placements
/// (synthetic, 0 deg) while the similarity is phase-robust there (0.058 px) but its own maximum
/// is displaced once the rotation grows (0.53 px at 45 deg) and it fails badly on the real image
/// (1.01 px) when it is allowed to move the pose freely. Rotation is a DIRECTION quantity, which
/// the edge-distance criterion handles well at every phase, so: keep that refinement's pose and
/// let the similarity correct only the TRANSLATION phase.
Candidate refine_translation(const ShapeModel& model, const ScenePyramid& scene,
                             Candidate pose, int iterations) {
  double best = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  double row_step = 0.5, column_step = 0.5;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    bool improved = true;
    while (improved) {
      improved = false;
      struct Axis {
        double* value;
        double step;
      };
      const Axis axes[2] = {{&pose.row, row_step}, {&pose.column, column_step}};
      for (const Axis& axis : axes) {
        if (axis.step <= 0.0) continue;
        for (const double direction : {-1.0, 1.0}) {
          const double original = *axis.value;
          *axis.value = original + direction * axis.step;
          const double value =
              score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
          if (value > best + 1e-12) {
            best = value;
            improved = true;
          } else {
            *axis.value = original;
          }
        }
      }
    }
    row_step *= 0.5;
    column_step *= 0.5;
  }
  pose.score = best;
  return pose;
}

/// Angle-only refinement on the SIMILARITY, composed after the edge-distance refinement.
///
/// The split comes from measurement, not from preference. On an imperfect instance (the
/// template rotated by 1.0 deg and pasted at a known pose) the edge-distance refinement returns
/// 0.5886 deg against a truth of 0.982038 -- an attenuation of 0.39 deg -- while the similarity
/// refinement returns 0.9975, within 0.0155 deg of the truth, and HALCON returns 0.9820. On the
/// real scene the two swap places for TRANSLATION: the edge-distance objective's answer is
/// 0.290 px from HALCON's and the similarity's peak about 0.48 px away. So the angle is taken
/// from the correspondence-free similarity and the translation from the edge-distance one.
Candidate refine_angle_score(const ShapeModel& model, const ScenePyramid& scene,
                             Candidate pose, int iterations) {
  double best = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  double angle_step = 0.25 * kPi / 180.0;
  const double start_angle = pose.angle;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    bool improved = true;
    while (improved) {
      improved = false;
      for (const double direction : {-1.0, 1.0}) {
        const double original = pose.angle;
        pose.angle = original + direction * angle_step;
        // A small trust region: this is a polish, not a search.
        double drift = pose.angle - start_angle;
        while (drift > kPi) drift -= 2 * kPi;
        while (drift < -kPi) drift += 2 * kPi;
        if (std::fabs(drift) > 0.02) {
          pose.angle = original;
          continue;
        }
        const double value =
            score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
        if (value > best + 1e-12) {
          best = value;
          improved = true;
        } else {
          pose.angle = original;
        }
      }
    }
    angle_step *= 0.5;
  }
  pose.score = best;
  return pose;
}

/// Pareto refinement: walk towards a pose that is no worse on EITHER of our objectives.
///
/// Rounds 51 and 52 established a defect that is provable without the oracle: the shipped descent
/// does not reach its own objective's minimum, and on the real scene a point on the line between
/// the two objectives' optima (t = 0.2) is better on BOTH -- nn cost 1.478138 -> 1.471557 and
/// similarity 0.907167 -> 0.909261. A descent that always accepts when the nn cost falls must have
/// been blocked by something it also tracks.
///
/// This refiner takes a step only when the nearest-neighbour cost decreases AND the similarity does
/// not decrease, so by construction it cannot make either objective worse than the pose it started
/// from. Steps shrink, so it converges to a point on the Pareto frontier of the two.
Candidate refine_pareto(const ShapeModel& model, const ScenePyramid& scene,
                        const Candidate& seed, int iterations, double scale_hint) {
  if (scene.fields.empty() || model.levels.empty()) return seed;
  Candidate pose = seed;
  double best_nn = nn_objective_value(model, scene, pose.row, pose.column, pose.angle,
                                      pose.row_scale, pose.col_scale);
  double best_sim = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
  const double start_nn = best_nn;
  const double start_sim = best_sim;

  // SM_PARETO_AXES=pos freezes the angle: round 55 showed the angle is in the same basin as
  // HALCON's and agrees to 0.009 deg, so the remaining 0.2902 px is a position difference and the
  // question is whether a dominating POSITION exists without touching the angle.
  static const bool position_only = [] {
    const char* env = std::getenv("SM_PARETO_AXES");
    return env != nullptr && std::strcmp(env, "pos") == 0;
  }();
  double row_step = 0.5, column_step = 0.5, angle_step = 0.25 * kPi / 180.0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    bool improved = true;
    while (improved) {
      improved = false;
      struct Axis {
        double* value;
        double step;
      };
      const Axis all_axes[3] = {{&pose.row, row_step},
                                {&pose.column, column_step},
                                {&pose.angle, angle_step}};
      const Axis axes[3] = {all_axes[0], all_axes[1],
                            position_only ? Axis{nullptr, 0.0} : all_axes[2]};
      for (const Axis& axis : axes) {
        if (axis.step <= 0.0) continue;
        for (const double direction : {-1.0, 1.0}) {
          const double original = *axis.value;
          *axis.value = original + direction * axis.step;
          const double dr = pose.row - seed.row;
          const double dc = pose.column - seed.column;
          double da = pose.angle - seed.angle;
          while (da > kPi) da -= 2 * kPi;
          while (da < -kPi) da += 2 * kPi;
          if (dr * dr + dc * dc > 2.5 * 2.5 || std::fabs(da) > 0.08) {
            *axis.value = original;
            continue;
          }
          const double nn = nn_objective_value(model, scene, pose.row, pose.column, pose.angle,
                                               pose.row_scale, pose.col_scale);
          const double sim = score_pose(model, scene, 0, pose.row, pose.column, pose.angle, 0.0);
          const bool acceptable = nn < best_nn - 1e-12 && sim >= best_sim - 1e-9;
          if (acceptable) {
            best_nn = nn;
            best_sim = sim;
            improved = true;
          } else {
            *axis.value = original;
          }
        }
      }
    }
    row_step *= 0.5;
    column_step *= 0.5;
    angle_step *= 0.5;
  }

  // Report the similarity; the pose's quality is the pair, and this field has to mean the same
  // thing as it does everywhere else.
  Candidate refined = pose;
  refined.score = best_sim;
  // Safety net, as everywhere else: if the walk somehow damaged the similarity, keep the seed.
  if (best_sim + 0.02 < start_sim) {
    Candidate fallback = seed;
    fallback.score = start_sim;
    return fallback;
  }
  (void)start_nn;
  return refined;
}

Candidate refine_best(const ShapeModel& model, const ScenePyramid& scene,
                      const Candidate& seed, int iterations, double scale_hint);
Candidate refine_score(const ShapeModel& model, const ScenePyramid& scene,
                       Candidate pose, int iterations);

/// SM_REFINE=auto: pick the objective by rotation angle. Measured on the clip-free set,
/// the similarity objective is better at small angles (0.1001 / 0.2210 / 0.3228 px at
/// 10/20/30 deg against the distance objective's 0.1169 / 0.2457 / 0.3426) and worse at
/// 45 deg (0.5153 against 0.4554), and the two objectives disagree because the
/// similarity's maximum is displaced once the rotation grows. So: similarity below the
/// switch angle, distance above it.
static bool refine_mode_is_auto() {
  static const bool value = [] {
    const char* env = std::getenv("SM_REFINE");
    return env != nullptr && std::strcmp(env, "auto") == 0;
  }();
  return value;
}

/// The switch angle in radians (SM_REFINE_SWITCH_DEG, default 35).
static double refine_switch_angle() {
  static const double value = [] {
    const char* env = std::getenv("SM_REFINE_SWITCH_DEG");
    const double parsed = env == nullptr ? 35.0 : std::atof(env);
    return parsed > 0.0 ? parsed * kPi / 180.0 : 35.0 * kPi / 180.0;
  }();
  return value;
}
/// Lower bound of the band in which the similarity objective is used. DEFAULT 0 means the band is
/// one-sided exactly as before: the rule becomes |angle| < upper, so the shipped path is unchanged.
/// SM_REFINE_SWITCH_LOW_DEG sets it; the pair that exceeded under a 5 deg upper bound sat near 0 deg,
/// where that objective is the weakest estimator.
static double refine_switch_low() {
  static const double value = [] {
    const char* env = std::getenv("SM_REFINE_SWITCH_LOW_DEG");
    const double parsed = env == nullptr ? 0.0 : std::atof(env);
    return parsed > 0.0 ? parsed * kPi / 180.0 : 0.0;
  }();
  return value;
}

/// One sub-pixel refinement under the auto rule: choose by the candidate's own angle.
static Candidate refine_auto(const ShapeModel& model, const ScenePyramid& scene,
                             const Candidate& seed, double scale_hint) {
  double angle = std::fmod(seed.angle, 2.0 * kPi);
  if (angle > kPi) angle -= 2.0 * kPi;
  if (angle < -kPi) angle += 2.0 * kPi;
  if (std::fabs(angle) < refine_switch_angle() && std::fabs(angle) > refine_switch_low())
    return refine_score(model, scene, seed, 12);
  // The iteration count was hard-coded at 8. SM_REFINE_ITERS exposes it so the angle deficit
  // measured on the shipped pair can be attributed, or not, to under-iteration.
  static const int refine_iters = [] {
    const char* env = std::getenv("SM_REFINE_ITERS");
    return env ? std::atoi(env) : 8;
  }();
  return refine_best(model, scene, seed, refine_iters, scale_hint);
}

/// SM_REFINE=score+nn: similarity descent first (it escapes the wrong basin and is the
/// better estimator at 10-30 deg), then the shipped edge-distance refinement to polish.
static bool refine_mode_is_hybrid() {
  static const bool value = [] {
    const char* env = std::getenv("SM_REFINE");
    return env != nullptr && std::strcmp(env, "score+nn") == 0;
  }();
  return value;
}

/// True when SM_REFINE=score asks for the similarity-maximising sub-pixel refinement.
static bool refine_mode_is_score() {
  static const bool value = [] {
    const char* env = std::getenv("SM_REFINE");
    return env != nullptr && std::strcmp(env, "score") == 0;
  }();
  return value;
}

Candidate refine_score(const ShapeModel& model, const ScenePyramid& scene,
                       Candidate pose, int iterations) {
  if (model.levels.empty() || scene.levels() == 0) return pose;
  const auto evaluate = [&](double row, double column, double angle,
                            double row_scale, double col_scale) {
    return score_at_aniso(model, scene, 0, std::cos(angle), std::sin(angle),
                          row_scale, col_scale, row, column, 0.0);
  };
  pose.score = evaluate(pose.row, pose.column, pose.angle, pose.row_scale,
                        pose.col_scale);
  double step = 1.0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    bool improved = false;
    // Only row, column and angle: letting the scale move here made the refinement
    // wander to a degenerate optimum (the first match became a shrunk model at scale
    // 0.9475 on a different instance, score 0.9888), because shrinking changes how
    // many points fall on edges. Scale is the search's business.
    for (int axis = 0; axis < 3; ++axis) {
      for (int sign = -1; sign <= 1; sign += 2) {
        Candidate trial = pose;
        if (axis == 0) trial.row = pose.row + sign * step;
        if (axis == 1) trial.column = pose.column + sign * step;
        if (axis == 2) {
          static const double angle_factor = [] {
            const char* env = std::getenv("SM_SCORE_ANGLE_STEP");
            const double parsed = env == nullptr ? 0.01 : std::atof(env);
            return parsed > 0.0 ? parsed : 0.01;
          }();
          trial.angle = pose.angle + sign * step * angle_factor;
        }
        const double value = evaluate(trial.row, trial.column, trial.angle,
                                      trial.row_scale, trial.col_scale);
        if (value > pose.score + 1e-12) {
          trial.score = value;
          pose = trial;
          improved = true;
        }
      }
    }
    if (!improved) step *= 0.5;
  }
  return pose;
}

// SM_LSQ_CHAIN=1: the closed-form normal-equation refinement, in place of refine_field_gn.
//
// **What this function does NOT settle is the pose convention, and it is written so the measurement can.** The
// candidate carries (row, column, angle) and the unit chain carries (t_x, t_y, theta). Whether the candidate's
// row and column are absolute positions or offsets from the model origin is a question about THIS FILE, not about
// the units, and it is not answered by compiling. Guessing it is the mistake this session has paid for
// repeatedly, so the branch prints the candidate it started from and the pose it reached, and the measurement
// round reads both to settle the mapping.
//
// The mapping used below is therefore provisional and marked as such: it treats t_x as an offset applied to the
// seed's column and t_y as one applied to its row, so the chain's job is to find the *correction* to the seed.
// That is the arrangement the off-path chain was verified in -- it converges from a perturbed pose to the true
// one -- and the printed pair is what confirms or refutes it on a real image.
static Candidate refine_lsq_chain(const ShapeModel& model, const ScenePyramid& scene, const Candidate& seed,
                                  int iterations, double scale_hint) {
  (void)iterations;
  (void)scale_hint;
  Candidate out = seed;
  // Every early return states its reason on stderr. The first version returned the seed silently, and the only
  // visible symptom was the diagnostics printing identical start and end poses -- which is the same shape as the
  // "capability that exists and never runs" this session keeps recording. A branch that cannot say why it did
  // nothing will be mistaken for one that works.

  // The units work on level 0, where the engine builds the distance transform.
  if (model.levels.empty()) {
    std::fprintf(stderr, "lsq_chain: no model levels, seed returned\n");
    return out;
  }
  const ModelLevel& level = model.levels[0];
  std::vector<LsqModelPoint> pts = lsq_model_points_of(level);
  if (pts.size() < 3) {
    std::fprintf(stderr, "lsq_chain: level 0 has %zu points, too few, seed returned\n", pts.size());
    return out;
  }

  // The field is the engine's Euclidean transform of the edge mask; its gradient is the normal direction.
  ensure_nn_distance(scene);
  if (scene.nn_distance.empty()) {
    std::fprintf(stderr, "lsq_chain: nn_distance is empty after ensure, seed returned\n");
    return out;
  }
  LsqEngineScene s = lsq_bind_engine_scene(const_cast<ScenePyramid&>(scene), pts.data(),
                                           static_cast<int>(pts.size()), seed.row, seed.column);
  // SM_LSQ_CAP bounds what the distance field is allowed to report. It matters because the chain converges to a
  // DIFFERENT optimum than the shipped path -- 0.13 px away on plate01, with a higher self-score -- and one of the
  // three candidates for why is this bound. The adapter used 1e30, i.e. distances tens of pixels away were taken
  // at face value, while a distance field is only meaningful near its feature. Sweeping it is one run per value.
  static const double lsq_cap = [] {
    const char* env = std::getenv("SM_LSQ_CAP");
    const double v = env == nullptr ? 1e30 : std::atof(env);
    return v > 0.0 ? v : 1e30;
  }();
  s.ctx.cap = lsq_cap;

  // **The chain starts at the seed, not at zero, and that is the fix for a translation applied twice.**
  //
  // The first version started `pose` at (0, 0, 0) and had the adapter add the seed: `ctx.tx = seed_tx + pose.tx`.
  // But `project_pose` already uses `pose.tx` as the translation it applies to the model points, so the seed went
  // in twice and the "correction" was really an absolute offset. The trace showed it plainly -- on `blister01`
  // every round's t_x step stayed at +4 to +8 with the same sign while the total reached -46.7, so the residual
  // was never reduced, and on the golden pair the signs alternated round to round at a constant ~1.5 px, which is
  // an oscillation around a point the step overshoots, not slow convergence.
  //
  // Starting at the seed makes `pose.tx` mean what the projection thinks it means: an absolute position. The
  // result is then a pose, not a correction.
  PoseStep pose;
  pose.tx = seed.column;
  pose.ty = seed.row;
  pose.theta = seed.angle;  // radians; the candidate's angle is 5.859311 rad where the probe prints 335.64 deg
  // SM_LSQ_SEED_JITTER perturbs the seed before the chain runs, in pixels, and it exists to answer one question:
  // **is the 0.13 px between the chain's landing and the shipped path's a basin radius, or a difference between two
  // methods that each converge?**
  //
  // The chain already converges -- 50 rounds and 200 rounds give the same pose to six decimals -- so it is not
  // noise. What is not yet known is whether a nearby seed lands at the SAME converged point or at a different one.
  // Same point means one basin and the 0.13 px is about the method; different points mean several basins, and the
  // question becomes which one, which is the older problem recorded as 往.
  static const double lsq_jitter = [] {
    const char* env = std::getenv("SM_LSQ_SEED_JITTER");
    return env == nullptr ? 0.0 : std::atof(env);
  }();
  if (lsq_jitter != 0.0) {
    // A fixed, reproducible pattern rather than a random one: three values per pair so repeated runs agree.
    pose.tx += lsq_jitter;
    pose.ty -= lsq_jitter * 0.5;
    pose.theta += lsq_jitter * 0.001;
    std::fprintf(stderr, "lsq_chain: seed jittered by %.4f px -> (%.4f, %.4f, %.8f)\n", lsq_jitter, pose.tx,
                 pose.ty, pose.theta);
  }
  // SM_LSQ_ITERS overrides the round cap, which section 31 records as eleven inlined copies. The chain reaches
  // eleven every time and lands 0.03 to 0.18 px from the shipped pose, so the open question is whether it is
  // stopped by the cap or has settled somewhere else. **More rounds can only help in the first case**, so the two
  // are distinguished by raising the cap and re-measuring the distance: if it shrinks, the cap was binding.
  static const int lsq_rounds = [] {
    const char* env = std::getenv("SM_LSQ_ITERS");
    const int v = env == nullptr ? 11 : std::atoi(env);
    return v > 0 ? v : 11;
  }();
  const int rounds = fit_pose(&lsq_engine_project, &lsq_engine_apply, &s, pose, lsq_rounds, 1e-6, nullptr);
  std::fprintf(stderr, "lsq_chain: points=%zu rounds=%d/%d pose=(%.6f, %.6f, %.6f) from seed (%.6f, %.6f, %.6f)\n",
               pts.size(), rounds, lsq_rounds, pose.tx, pose.ty, pose.theta, seed.column, seed.row, seed.angle);
  if (rounds <= 0) {
    std::fprintf(stderr, "lsq_chain: the chain aborted at round %d, seed returned\n", rounds);
    return out;
  }

  out.column = pose.tx;
  out.row = pose.ty;
  out.angle = pose.theta;
  return out;
}

// Diagnostic counter, no behaviour change: how many times the sub-pixel refinement is entered. The stage
// costs 17-325 ms for a single accepted candidate, and seven configurable suspects measure flat, so this
// count is the one quantity that separates "many evaluations" from "expensive evaluations".
struct NnSpatialPatch {
  int r0 = 0, c0 = 0, pw = 0, ph = 0;
  int full_w = 0, full_h = 0;
  int gx0 = 0, gy0 = 0, grid_w = 0, grid_h = 0;
  std::vector<EdgePoint> edge_points;
  FloatBuf edge_rows;
  FloatBuf edge_cols;
  Int32Buf cell_offsets;
  Int32Buf cell_entries;
  FloatBuf dt;
  Int32Buf nearest;
  ByteBuf cand_scratch;
  std::vector<uint32_t, NoInitAllocator<uint32_t>> active_dt_mask;
  int mask_words_per_row = 0;
};

void build_patch_active_dt_mask(const ModelLevel& lv, const Candidate& seed,
                                int r0, int c0, int pw, int ph,
                                NnSpatialPatch* patch, float base_pad) {
  const int blocks_per_row = (pw + 15) >> 4;
  const int words_per_row = (blocks_per_row + 31) >> 5;
  patch->mask_words_per_row = words_per_row;
  const size_t total_words = static_cast<size_t>(words_per_row) * ph;
  patch->active_dt_mask.resize(total_words);
  uint32_t* mask = patch->active_dt_mask.data();
  std::memset(mask, 0, total_words * sizeof(uint32_t));

  const float ca = static_cast<float>(std::cos(seed.angle));
  const float sa = static_cast<float>(std::sin(seed.angle));
  const float rsc = static_cast<float>(seed.row_scale);
  const float csc = static_cast<float>(seed.col_scale);
  const float s_row = static_cast<float>(seed.row);
  const float s_col = static_cast<float>(seed.column);
  constexpr float kCosSlack = 0.0035f;
  constexpr float kSinSlack = 0.0805f;

  const size_t n_pts = lv.points.size();
  const bool use_soa = (lv.sx.size() == n_pts && lv.sy.size() == n_pts);
  for (size_t i = 0; i < n_pts; ++i) {
    const float x = use_soa ? lv.sx[i] : lv.points[i].x;
    const float y = use_soa ? lv.sy[i] : lv.points[i].y;
    const float u0 = ca * x + sa * y;
    const float v0 = -sa * x + ca * y;
    const float au = std::fabs(u0);
    const float av = std::fabs(v0);
    const float dx_max = csc * (kCosSlack * au + kSinSlack * av) + base_pad;
    const float dy_max = rsc * (kCosSlack * av + kSinSlack * au) + base_pad;
    const float px0 = csc * u0 + s_col;
    const float py0 = rsc * v0 + s_row;

    int lr0 = static_cast<int>(std::floor(py0 - dy_max)) - r0;
    int lr1 = static_cast<int>(std::ceil(py0 + dy_max)) - r0;
    int lc0 = static_cast<int>(std::floor(px0 - dx_max)) - c0;
    int lc1 = static_cast<int>(std::ceil(px0 + dx_max)) - c0;
    if (lr1 < 0 || lr0 >= ph || lc1 < 0 || lc0 >= pw) continue;
    lr0 = std::max(0, lr0);
    lr1 = std::min(ph - 1, lr1);
    lc0 = std::max(0, lc0);
    lc1 = std::min(pw - 1, lc1);
    const int b0 = lc0 >> 4;
    const int b1 = lc1 >> 4;
    const int w0 = b0 >> 5;
    const int w1 = b1 >> 5;
    if (w0 == w1) {
      const int nbits = b1 - b0 + 1;
      const uint32_t bits =
          (nbits >= 32) ? ~0u : (((1u << nbits) - 1u) << (b0 & 31));
      for (int y = lr0; y <= lr1; ++y) {
        mask[static_cast<size_t>(y) * words_per_row + w0] |= bits;
      }
    } else {
      const uint32_t bits0 = ~0u << (b0 & 31);
      const int hi_nbits = (b1 & 31) + 1;
      const uint32_t bits1 =
          (hi_nbits >= 32) ? ~0u : ((1u << hi_nbits) - 1u);
      for (int y = lr0; y <= lr1; ++y) {
        uint32_t* rptr = mask + static_cast<size_t>(y) * words_per_row;
        rptr[w0] |= bits0;
        for (int w = w0 + 1; w < w1; ++w) rptr[w] = ~0u;
        rptr[w1] |= bits1;
      }
    }
  }
}

void build_nn_spatial_patch(const ScenePyramid& scene, int r0, int c0, int r1,
                            int c1, NnSpatialPatch* patch,
                            const ModelLevel* mask_level = nullptr,
                            const Candidate* mask_seed = nullptr,
                            float mask_base_pad = 5.0f) {
  const int fw = scene.fields.empty() ? 0 : scene.fields[0].width;
  const int fh = scene.fields.empty() ? 0 : scene.fields[0].height;
  patch->full_w = fw;
  patch->full_h = fh;
  if (fw <= 0 || fh <= 0) {
    patch->pw = patch->ph = 0;
    patch->edge_points.clear();
    return;
  }
  r0 = std::max(0, r0);
  c0 = std::max(0, c0);
  r1 = std::min(fh - 1, r1);
  c1 = std::min(fw - 1, c1);
  if (r1 < r0 || c1 < c0) {
    patch->pw = patch->ph = 0;
    patch->edge_points.clear();
    return;
  }
  patch->r0 = r0;
  patch->c0 = c0;
  patch->pw = c1 - c0 + 1;
  patch->ph = r1 - r0 + 1;

  if (scene.lazy_tiles_enabled && !scene.level_tiles.empty()) {
    const int box[1][4] = {{r0 - 4, c0 - 4, r1 + 4, c1 + 4}};
    ensure_scene_level_rois(scene, 0, box, 1, true);
  }

  EdgeOptions options;
  options.high = 2.0;
  options.low = 2.0;
  {
    const char* env = std::getenv("SM_EDGE_EST");
    options.estimator = env == nullptr ? 0 : std::atoi(env);
  }
  const GrayImage* src_ptr =
      (!scene.smoothed_images.empty() && !scene.smoothed_images[0].data.empty())
          ? &scene.smoothed_images[0]
          : nullptr;
  extract_edges_roi(scene.fields[0], src_ptr, options, r0, c0, r1, c1,
                    &patch->edge_points, &patch->cand_scratch);

  const size_t n_edges = patch->edge_points.size();
  patch->edge_rows.resize(n_edges);
  patch->edge_cols.resize(n_edges);
  for (size_t i = 0; i < n_edges; ++i) {
    patch->edge_rows[i] = patch->edge_points[i].row;
    patch->edge_cols[i] = patch->edge_points[i].col;
  }

  // Flat CSR 2x2 cell grid over [r0..r1, c0..c1].
  constexpr double kCell = 2.0;
  patch->gx0 = std::max(0, static_cast<int>(c0 / kCell) - 2);
  patch->gy0 = std::max(0, static_cast<int>(r0 / kCell) - 2);
  const int gx1 = static_cast<int>((c1 + 2) / kCell) + 2;
  const int gy1 = static_cast<int>((r1 + 2) / kCell) + 2;
  patch->grid_w = gx1 - patch->gx0 + 1;
  patch->grid_h = gy1 - patch->gy0 + 1;
  const size_t n_cells =
      static_cast<size_t>(patch->grid_w) * static_cast<size_t>(patch->grid_h);
  patch->cell_offsets.resize(n_cells + 2);
  int32_t* coff = patch->cell_offsets.data();
  std::memset(coff, 0, (n_cells + 2) * sizeof(int32_t));
  const EdgePoint* ep = patch->edge_points.data();
  const int gx0 = patch->gx0, gy0 = patch->gy0;
  const int gw = patch->grid_w, gh = patch->grid_h;
  for (size_t i = 0; i < n_edges; ++i) {
    const int cx = static_cast<int>(ep[i].col * 0.5f) - gx0;
    const int cy = static_cast<int>(ep[i].row * 0.5f) - gy0;
    if (static_cast<unsigned>(cx) >= static_cast<unsigned>(gw) ||
        static_cast<unsigned>(cy) >= static_cast<unsigned>(gh))
      continue;
    ++coff[static_cast<size_t>(cy) * gw + cx + 2];
  }
  for (size_t c = 2; c <= n_cells + 1; ++c) {
    coff[c] += coff[c - 1];
  }
  patch->cell_entries.resize(static_cast<size_t>(coff[n_cells + 1]));
  int32_t* cent = patch->cell_entries.data();
  for (size_t i = 0; i < n_edges; ++i) {
    const int cx = static_cast<int>(ep[i].col * 0.5f) - gx0;
    const int cy = static_cast<int>(ep[i].row * 0.5f) - gy0;
    if (static_cast<unsigned>(cx) >= static_cast<unsigned>(gw) ||
        static_cast<unsigned>(cy) >= static_cast<unsigned>(gh))
      continue;
    const size_t slot = static_cast<size_t>(cy) * gw + cx;
    cent[static_cast<size_t>(coff[slot + 1]++)] = static_cast<int32_t>(i);
  }

  static const bool no_dt = [] {
    const char* env = std::getenv("SM_NO_DT");
    return env != nullptr && std::atoi(env) != 0;
  }();
  if (!no_dt) {
    if (mask_level != nullptr && mask_seed != nullptr && patch->pw > 0 &&
        patch->ph > 0) {
      build_patch_active_dt_mask(*mask_level, *mask_seed, r0, c0, patch->pw,
                                 patch->ph, patch, mask_base_pad);
      build_dt_features_patch(patch->edge_points.data(), n_edges, r0, c0,
                              patch->pw, patch->ph, &patch->dt, &patch->nearest,
                              patch->active_dt_mask.data(),
                              patch->mask_words_per_row);
    } else {
      build_dt_features_patch(patch->edge_points.data(), n_edges, r0, c0,
                              patch->pw, patch->ph, &patch->dt, &patch->nearest);
    }
  } else {
    patch->dt.clear();
    patch->nearest.clear();
  }
}

double nearest_edge_distance_squared_patch(const NnSpatialPatch& patch,
                                           double px, double py, double cap) {
  constexpr double kGridCell = 2.0;
  if (patch.grid_w <= 0 || patch.grid_h <= 0 || px < 0.0 || py < 0.0) return cap;

  static const bool fast = [] {
    const char* env = std::getenv("SM_NN_FAST");
    return env == nullptr || std::atoi(env) != 0;
  }();
  if (fast && !patch.dt.empty() && px <= patch.full_w - 1.0 &&
      py <= patch.full_h - 1.0) {
    const int gr0 = static_cast<int>(py), gc0 = static_cast<int>(px);
    const int gr1 = std::min(gr0 + 1, patch.full_h - 1);
    const int gc1 = std::min(gc0 + 1, patch.full_w - 1);
    const int lr0 = gr0 - patch.r0, lc0 = gc0 - patch.c0;
    const int lr1 = gr1 - patch.r0, lc1 = gc1 - patch.c0;
    if (lr0 >= 0 && lc0 >= 0 && lr1 < patch.ph && lc1 < patch.pw) {
      const double fr = py - gr0, fc = px - gc0;
      const float* dt = patch.dt.data();
      const int pw = patch.pw;
      const double d00 = dt[static_cast<size_t>(lr0) * pw + lc0];
      const double d01 = dt[static_cast<size_t>(lr0) * pw + lc1];
      const double d10 = dt[static_cast<size_t>(lr1) * pw + lc0];
      const double d11 = dt[static_cast<size_t>(lr1) * pw + lc1];
      const double distance = d00 * (1 - fr) * (1 - fc) +
                              d01 * (1 - fr) * fc +
                              d10 * fr * (1 - fc) +
                              d11 * fr * fc;
      if (distance >= cap) return cap;

      const int grm = std::max(gr0 - 1, 0), grp = std::min(gr0 + 2, patch.full_h - 1);
      const int gcm = std::max(gc0 - 1, 0), gcp = std::min(gc0 + 2, patch.full_w - 1);
      const int lrm = std::clamp(grm - patch.r0, 0, patch.ph - 1);
      const int lrp = std::clamp(grp - patch.r0, 0, patch.ph - 1);
      const int lcm = std::clamp(gcm - patch.c0, 0, patch.pw - 1);
      const int lcp = std::clamp(gcp - patch.c0, 0, patch.pw - 1);
      const double grad_row =
          (dt[static_cast<size_t>(lrp) * pw + lc0] -
           dt[static_cast<size_t>(lrm) * pw + lc0]) *
          0.5;
      const double grad_col =
          (dt[static_cast<size_t>(lr0) * pw + lcp] -
           dt[static_cast<size_t>(lr0) * pw + lcm]) *
          0.5;
      const double est_row = py - distance * grad_row;
      const double est_col = px - distance * grad_col;
      const int ex = static_cast<int>(est_col / kGridCell) - patch.gx0;
      const int ey = static_cast<int>(est_row / kGridCell) - patch.gy0;
      static const int cell_span = [] {
        const char* env = std::getenv("SM_NN_CELLS");
        const int parsed = env == nullptr ? 0 : std::atoi(env);
        return parsed >= 0 ? parsed : 0;
      }();
      double best = cap;
      for (int dy = -cell_span; dy <= cell_span; ++dy) {
        for (int dx = -cell_span; dx <= cell_span; ++dx) {
          const int gx = ex + dx, gy = ey + dy;
          if (gx < 0 || gy < 0 || gx >= patch.grid_w || gy >= patch.grid_h)
            continue;
          const size_t cell = static_cast<size_t>(gy) * patch.grid_w + gx;
          const int32_t b = patch.cell_offsets[cell];
          const int32_t e = patch.cell_offsets[cell + 1];
          for (int32_t k = b; k < e; ++k) {
            const EdgePoint& target =
                patch.edge_points[static_cast<size_t>(patch.cell_entries[static_cast<size_t>(k)])];
            const double dr = target.row - py;
            const double dc = target.col - px;
            const double sq = dr * dr + dc * dc;
            if (sq < best) best = sq;
          }
        }
      }
      return best;
    }
  }

  const int cx0 = static_cast<int>(px / kGridCell) - patch.gx0;
  const int cy0 = static_cast<int>(py / kGridCell) - patch.gy0;
  double best = cap;
  for (int ring = 1; ring <= nn_rings() && best >= cap; ++ring) {
    for (int dy = -ring; dy <= ring; ++dy) {
      for (int dx = -ring; dx <= ring; ++dx) {
        if (std::max(std::abs(dy), std::abs(dx)) != ring) continue;
        const int gx = cx0 + dx, gy = cy0 + dy;
        if (gx < 0 || gy < 0 || gx >= patch.grid_w || gy >= patch.grid_h)
          continue;
        const size_t cell = static_cast<size_t>(gy) * patch.grid_w + gx;
        const int32_t b = patch.cell_offsets[cell];
        const int32_t e = patch.cell_offsets[cell + 1];
        for (int32_t k = b; k < e; ++k) {
          const EdgePoint& target =
              patch.edge_points[static_cast<size_t>(patch.cell_entries[static_cast<size_t>(k)])];
          const double dr = target.row - py;
          const double dc = target.col - px;
          const double sq = dr * dr + dc * dc;
          if (sq < best) best = sq;
        }
      }
    }
  }
  return best;
}

#if defined(__AVX2__)
double nn_objective_simd_patch(const NnSpatialPatch& patch,
                               const ModelLevel& level, double cos_a,
                               double sin_a, double row_scale,
                               double col_scale, double row, double column,
                               int stride, double best_bound = 1e30,
                               const float* pre_rx = nullptr,
                               const float* pre_ry = nullptr,
                               bool all_inside = false) {
  const size_t count = level.points.size();
  if (count < 16 || patch.pw < 2 || patch.ph < 2) return -1.0;
  if (patch.nearest.empty() || patch.edge_rows.empty()) return -1.0;

  const size_t step_pts = static_cast<size_t>(8) * static_cast<size_t>(stride);
  const size_t total_processed = (count / step_pts) * step_pts;
  if (total_processed == 0) return -1.0;
  const bool can_early_abort = all_inside && (best_bound < 1e20);
  const float abort_sum_f =
      can_early_abort
          ? static_cast<float>((best_bound - 1e-9) *
                                   static_cast<double>(total_processed) +
                               1e-1)
          : 1e30f;

  const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
  const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
  const __m256 vrow_scale = _mm256_set1_ps(static_cast<float>(row_scale));
  const __m256 vcol_scale = _mm256_set1_ps(static_cast<float>(col_scale));
  const __m256 vrow = _mm256_set1_ps(static_cast<float>(row));
  const __m256 vcol = _mm256_set1_ps(static_cast<float>(column));
  const __m256 vmin_c = _mm256_set1_ps(static_cast<float>(patch.c0));
  const __m256 vmin_r = _mm256_set1_ps(static_cast<float>(patch.r0));
  const __m256 vmax_c =
      _mm256_set1_ps(static_cast<float>(patch.c0 + patch.pw - 1) - 1e-4f);
  const __m256 vmax_r =
      _mm256_set1_ps(static_cast<float>(patch.r0 + patch.ph - 1) - 1e-4f);
  const __m256i ic0 = _mm256_set1_epi32(patch.c0);
  const __m256i ir0 = _mm256_set1_epi32(patch.r0);
  const __m256i ipw = _mm256_set1_epi32(patch.pw);
  const __m256i ione = _mm256_set1_epi32(1);
  const __m256 vhuge = _mm256_set1_ps(1e18f);
  const __m256i ineg1 = _mm256_set1_epi32(-1);
  const __m256i iedge_cnt =
      _mm256_set1_epi32(static_cast<int32_t>(patch.edge_rows.size()));
  const __m256i izero = _mm256_setzero_si256();
  const int32_t* payload = patch.nearest.data();
  const float* edge_rows = patch.edge_rows.data();
  const float* edge_cols = patch.edge_cols.data();

  __m256 accumulator = _mm256_setzero_ps();
  size_t processed = 0;
  size_t vec_iter = 0;
  for (; processed + step_pts <= count; processed += step_pts, ++vec_iter) {
    __m256 px, py;
    if (pre_rx != nullptr && pre_ry != nullptr && stride == 1) {
      px = _mm256_fmadd_ps(_mm256_loadu_ps(pre_rx + processed), vcol_scale, vcol);
      py = _mm256_fmadd_ps(_mm256_loadu_ps(pre_ry + processed), vrow_scale, vrow);
    } else {
      const __m256 vx = stride == 1
                            ? _mm256_loadu_ps(&level.sx[processed])
                            : strided_load(level.sx.data(), processed, stride);
      const __m256 vy = stride == 1
                            ? _mm256_loadu_ps(&level.sy[processed])
                            : strided_load(level.sy.data(), processed, stride);
      px = _mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin));
      px = _mm256_fmadd_ps(px, vcol_scale, vcol);
      py = _mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin));
      py = _mm256_fmadd_ps(py, vrow_scale, vrow);
    }
    if (!all_inside) {
      const __m256 inside = _mm256_and_ps(
          _mm256_and_ps(_mm256_cmp_ps(px, vmin_c, _CMP_GE_OQ),
                        _mm256_cmp_ps(py, vmin_r, _CMP_GE_OQ)),
          _mm256_and_ps(_mm256_cmp_ps(px, vmax_c, _CMP_LE_OQ),
                        _mm256_cmp_ps(py, vmax_r, _CMP_LE_OQ)));
      if (_mm256_movemask_ps(inside) != 0xFF) return -1.0;
    }

    const __m256i lc0 = _mm256_sub_epi32(_mm256_cvttps_epi32(px), ic0);
    const __m256i lr0 = _mm256_sub_epi32(_mm256_cvttps_epi32(py), ir0);
    const __m256i base = _mm256_add_epi32(_mm256_mullo_epi32(lr0, ipw), lc0);
    const __m256i base_row1 = _mm256_add_epi32(base, ipw);
    const __m256i taps[4] = {base, _mm256_add_epi32(base, ione), base_row1,
                             _mm256_add_epi32(base_row1, ione)};
    __m256i seen_idx[4];
    __m256 best = vhuge;
    for (int k = 0; k < 4; ++k) {
      const __m256i index = _mm256_i32gather_epi32(payload, taps[k], 4);
      seen_idx[k] = index;
      if (k > 0) {
        __m256i dup = _mm256_cmpeq_epi32(index, seen_idx[0]);
        if (k >= 2) dup = _mm256_or_si256(dup, _mm256_cmpeq_epi32(index, seen_idx[1]));
        if (k >= 3) dup = _mm256_or_si256(dup, _mm256_cmpeq_epi32(index, seen_idx[2]));
        if (_mm256_movemask_epi8(dup) == -1) continue;
      }
      const __m256 valid = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
          _mm256_and_si256(_mm256_cmpgt_epi32(index, ineg1),
                           _mm256_cmpgt_epi32(iedge_cnt, index)),
          izero));
      const __m256i safe = _mm256_and_si256(index, _mm256_castps_si256(valid));
      const __m256 fr = _mm256_i32gather_ps(edge_rows, safe, 4);
      const __m256 fc = _mm256_i32gather_ps(edge_cols, safe, 4);
      const __m256 dr = _mm256_sub_ps(fr, py);
      const __m256 dc = _mm256_sub_ps(fc, px);
      __m256 squared = _mm256_fmadd_ps(dr, dr, _mm256_mul_ps(dc, dc));
      squared = _mm256_blendv_ps(squared, vhuge, _mm256_xor_ps(valid, vhuge));
      best = _mm256_min_ps(best, squared);
    }
    accumulator = _mm256_add_ps(accumulator, _mm256_min_ps(best, vhuge));
    if (can_early_abort && ((vec_iter + 1) & 15) == 0 &&
        processed + step_pts < count) {
      const __m128 hi = _mm256_extractf128_ps(accumulator, 1);
      const __m128 lo = _mm256_castps256_ps128(accumulator);
      __m128 s4 = _mm_add_ps(lo, hi);
      s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
      s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
      if (_mm_cvtss_f32(s4) > abort_sum_f) return best_bound + 1.0;
    }
  }
  if (processed == 0) return -1.0;
  float lanes[8];
  _mm256_storeu_ps(lanes, accumulator);
  double sum = 0.0;
  for (float lane : lanes) sum += lane;
  return sum / static_cast<double>(processed);
}
#endif

double nn_objective_value_patch(const ShapeModel& model,
                                const NnSpatialPatch& patch, double row,
                                double column, double angle, double row_scale,
                                double col_scale) {
  if (patch.edge_points.empty() || model.levels.empty()) return 1e9;
  constexpr double kGridCell = 2.0;
  const ModelLevel& level = model.levels[0];
  const double cap = 4.0;
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  double sum = 0.0;
  int counted = 0;
  for (const ModelPoint& point : level.points) {
    const double px =
        col_scale * (cos_a * point.x + sin_a * point.y) + column;
    const double py =
        row_scale * (-sin_a * point.x + cos_a * point.y) + row;
    const int cx0 = static_cast<int>(px / kGridCell) - patch.gx0;
    const int cy0 = static_cast<int>(py / kGridCell) - patch.gy0;
    double best = cap;
    for (int ring = 1; ring <= 3 && best >= cap; ++ring) {
      for (int dy = -ring; dy <= ring; ++dy) {
        for (int dx = -ring; dx <= ring; ++dx) {
          if (std::max(std::abs(dy), std::abs(dx)) != ring) continue;
          const int gx = cx0 + dx, gy = cy0 + dy;
          if (gx < 0 || gy < 0 || gx >= patch.grid_w || gy >= patch.grid_h)
            continue;
          const size_t cell = static_cast<size_t>(gy) * patch.grid_w + gx;
          const int32_t b = patch.cell_offsets[cell];
          const int32_t e = patch.cell_offsets[cell + 1];
          for (int32_t k = b; k < e; ++k) {
            const EdgePoint& target =
                patch.edge_points[static_cast<size_t>(patch.cell_entries[static_cast<size_t>(k)])];
            const double dr = target.row - py;
            const double dc = target.col - px;
            const double sq = dr * dr + dc * dc;
            if (sq < best) best = sq;
          }
        }
      }
    }
    sum += best;
    ++counted;
  }
  return counted > 0 ? sum / counted : 1e9;
}

Candidate refine_distance_nn_patch(const ShapeModel& model,
                                   const ScenePyramid& scene,
                                   const NnSpatialPatch& patch,
                                   const Candidate& seed, int iterations,
                                   double scale_hint) {
  if (patch.edge_points.empty() || model.levels.empty() || scene.fields.empty())
    return seed;
  const ModelLevel& level = model.levels[0];
  const double cap = nn_cap();
  static const int initial_stride = [] {
    const char* env = std::getenv("SM_NN_STRIDE");
    const int parsed = env == nullptr ? 4 : std::atoi(env);
    return parsed >= 1 ? parsed : 4;
  }();
  int stride = initial_stride;
  static const bool simd_objective = [] {
    const char* env = std::getenv("SM_NN_SIMD");
    return env == nullptr || std::atoi(env) != 0;
  }();
  static const bool simd_all_strides = [] {
    const char* env = std::getenv("SM_NN_SIMD");
    return env != nullptr && std::atoi(env) == 2;
  }();
  static const bool fast_dt_nn = [] {
    const char* env = std::getenv("SM_NN_FAST");
    return env == nullptr || std::atoi(env) != 0;
  }();
  static const int nn_cell_span = [] {
    const char* env = std::getenv("SM_NN_CELLS");
    const int parsed = env == nullptr ? 0 : std::atoi(env);
    return parsed >= 0 ? parsed : 0;
  }();

  double best_bound = 1e30;
  // Thread-local pre-rotated coordinate caches for translation probes (67% of coordinate descent steps).
  static thread_local std::vector<double, NoInitAllocator<double>> rot_xd, rot_yd;
  static thread_local FloatBuf rot_xf, rot_yf;
  int cached_d_stride = -1;
  double cached_d_angle = 1e30;
  double min_rxd = 0, max_rxd = 0, min_ryd = 0, max_ryd = 0;
  bool has_rot_f = false;
  double cached_f_angle = 1e30;
  float min_rxf = 0, max_rxf = 0, min_ryf = 0, max_ryf = 0;

  const auto objective = [&](double row, double column, double angle,
                             double row_scale, double col_scale) {
    const double cos_a = std::cos(angle), sin_a = std::sin(angle);
    const size_t n_pts = level.points.size();
#if defined(__AVX2__)
    if (simd_objective && (stride == 1 || simd_all_strides)) {
      const float* pre_rx_ptr = nullptr;
      const float* pre_ry_ptr = nullptr;
      bool all_in = false;
      if (stride == 1 && n_pts >= 16 && level.sx.size() == n_pts &&
          level.sy.size() == n_pts) {
        const size_t simd_n = (n_pts / 8) * 8;
        if (!has_rot_f || angle != cached_f_angle) {
          rot_xf.resize(simd_n);
          rot_yf.resize(simd_n);
          float* rxf = rot_xf.data();
          float* ryf = rot_yf.data();
          const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
          const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
          __m256 vlo_x = _mm256_set1_ps(1e30f), vhi_x = _mm256_set1_ps(-1e30f);
          __m256 vlo_y = _mm256_set1_ps(1e30f), vhi_y = _mm256_set1_ps(-1e30f);
          for (size_t p = 0; p < simd_n; p += 8) {
            const __m256 vx = _mm256_loadu_ps(&level.sx[p]);
            const __m256 vy = _mm256_loadu_ps(&level.sy[p]);
            const __m256 rx = _mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin));
            const __m256 ry = _mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin));
            _mm256_storeu_ps(rxf + p, rx);
            _mm256_storeu_ps(ryf + p, ry);
            vlo_x = _mm256_min_ps(vlo_x, rx);
            vhi_x = _mm256_max_ps(vhi_x, rx);
            vlo_y = _mm256_min_ps(vlo_y, ry);
            vhi_y = _mm256_max_ps(vhi_y, ry);
          }
          float lx[8], hx[8], ly[8], hy[8];
          _mm256_storeu_ps(lx, vlo_x);
          _mm256_storeu_ps(hx, vhi_x);
          _mm256_storeu_ps(ly, vlo_y);
          _mm256_storeu_ps(hy, vhi_y);
          min_rxf = lx[0]; max_rxf = hx[0]; min_ryf = ly[0]; max_ryf = hy[0];
          for (int k = 1; k < 8; ++k) {
            min_rxf = std::min(min_rxf, lx[k]);
            max_rxf = std::max(max_rxf, hx[k]);
            min_ryf = std::min(min_ryf, ly[k]);
            max_ryf = std::max(max_ryf, hy[k]);
          }
          has_rot_f = true;
          cached_f_angle = angle;
        }
        pre_rx_ptr = rot_xf.data();
        pre_ry_ptr = rot_yf.data();
        const float rsc_f = static_cast<float>(row_scale);
        const float csc_f = static_cast<float>(col_scale);
        const float row_f = static_cast<float>(row);
        const float col_f = static_cast<float>(column);
        const float lo_x = csc_f * (csc_f >= 0 ? min_rxf : max_rxf) + col_f;
        const float hi_x = csc_f * (csc_f >= 0 ? max_rxf : min_rxf) + col_f;
        const float lo_y = rsc_f * (rsc_f >= 0 ? min_ryf : max_ryf) + row_f;
        const float hi_y = rsc_f * (rsc_f >= 0 ? max_ryf : min_ryf) + row_f;
        all_in = (lo_x >= static_cast<float>(patch.c0) + 1e-3f &&
                  hi_x <= static_cast<float>(patch.c0 + patch.pw - 1) - 2e-3f &&
                  lo_y >= static_cast<float>(patch.r0) + 1e-3f &&
                  hi_y <= static_cast<float>(patch.r0 + patch.ph - 1) - 2e-3f);
      }
      const double simd = nn_objective_simd_patch(
          patch, level, cos_a, sin_a, row_scale, col_scale, row, column,
          stride, best_bound, pre_rx_ptr, pre_ry_ptr, all_in);
      if (simd >= 0.0) return simd;
    }
#endif
    const size_t n_steps =
        (n_pts + static_cast<size_t>(stride) - 1) / static_cast<size_t>(stride);
    if (n_steps == 0) return 1e9;
    if (cached_d_stride != stride || angle != cached_d_angle) {
      rot_xd.resize(n_steps);
      rot_yd.resize(n_steps);
      double* rxd = rot_xd.data();
      double* ryd = rot_yd.data();
      double lox = 1e30, hix = -1e30, loy = 1e30, hiy = -1e30;
      size_t idx_k = 0;
      for (size_t p = 0; p < n_pts; p += static_cast<size_t>(stride), ++idx_k) {
        const ModelPoint& point = level.points[p];
        const double rx = cos_a * point.x + sin_a * point.y;
        const double ry = -sin_a * point.x + cos_a * point.y;
        rxd[idx_k] = rx;
        ryd[idx_k] = ry;
        if (rx < lox) lox = rx;
        if (rx > hix) hix = rx;
        if (ry < loy) loy = ry;
        if (ry > hiy) hiy = ry;
      }
      min_rxd = lox; max_rxd = hix; min_ryd = loy; max_ryd = hiy;
      cached_d_stride = stride;
      cached_d_angle = angle;
    }
    const double* rxd = rot_xd.data();
    const double* ryd = rot_yd.data();
    const bool check_d_bound = (best_bound < 1e20);
    const double abort_sum_d =
        check_d_bound
            ? ((best_bound - 1e-9) * static_cast<double>(n_steps) + 1e-5)
            : 1e30;

    double sum = 0.0;
    if (fast_dt_nn && nn_cell_span == 0 && !patch.dt.empty() &&
        patch.pw >= 4 && patch.ph >= 4) {
      const float* dt = patch.dt.data();
      const float* erows = patch.edge_rows.data();
      const float* ecols = patch.edge_cols.data();
      const int32_t* coff = patch.cell_offsets.data();
      const int32_t* cent = patch.cell_entries.data();
      const int pw = patch.pw, ph = patch.ph;
      const int r0_p = patch.r0, c0_p = patch.c0;
      const int gx0_p = patch.gx0, gy0_p = patch.gy0;
      const int gw = patch.grid_w, gh = patch.grid_h;
      const double r_in_lo = static_cast<double>(std::max(1, r0_p + 1));
      const double c_in_lo = static_cast<double>(std::max(1, c0_p + 1));
      const double r_in_hi =
          static_cast<double>(std::min(patch.full_h - 3, r0_p + ph - 3));
      const double c_in_hi =
          static_cast<double>(std::min(patch.full_w - 3, c0_p + pw - 3));
      const double lo_x = col_scale * (col_scale >= 0 ? min_rxd : max_rxd) + column;
      const double hi_x = col_scale * (col_scale >= 0 ? max_rxd : min_rxd) + column;
      const double lo_y = row_scale * (row_scale >= 0 ? min_ryd : max_ryd) + row;
      const double hi_y = row_scale * (row_scale >= 0 ? max_ryd : min_ryd) + row;
      const bool all_deep =
          (lo_y >= r_in_lo && hi_y <= r_in_hi && lo_x >= c_in_lo && hi_x <= c_in_hi);

      if (all_deep) {
        for (size_t k = 0; k < n_steps; ++k) {
          const double px = col_scale * rxd[k] + column;
          const double py = row_scale * ryd[k] + row;
          const int gr0 = static_cast<int>(py), gc0 = static_cast<int>(px);
          const int lr0 = gr0 - r0_p, lc0 = gc0 - c0_p;
          const double fr = py - gr0, fc = px - gc0;
          const size_t idx = static_cast<size_t>(lr0) * pw + lc0;
          const double d00 = dt[idx];
          const double d01 = dt[idx + 1];
          const double d10 = dt[idx + pw];
          const double d11 = dt[idx + pw + 1];
          const double distance = d00 * (1.0 - fr) * (1.0 - fc) +
                                  d01 * (1.0 - fr) * fc +
                                  d10 * fr * (1.0 - fc) +
                                  d11 * fr * fc;
          double best_pt = cap;
          if (distance < cap) {
            const double grad_row =
                (static_cast<double>(dt[idx + 2 * pw]) -
                 static_cast<double>(dt[idx - pw])) *
                0.5;
            const double grad_col =
                (static_cast<double>(dt[idx + 2]) -
                 static_cast<double>(dt[idx - 1])) *
                0.5;
            const double est_row = py - distance * grad_row;
            const double est_col = px - distance * grad_col;
            const int ex = static_cast<int>(est_col * 0.5) - gx0_p;
            const int ey = static_cast<int>(est_row * 0.5) - gy0_p;
            if (static_cast<unsigned>(ex) < static_cast<unsigned>(gw) &&
                static_cast<unsigned>(ey) < static_cast<unsigned>(gh)) {
              const size_t cell = static_cast<size_t>(ey) * gw + ex;
              const int32_t b = coff[cell], e = coff[cell + 1];
              for (int32_t m_idx = b; m_idx < e; ++m_idx) {
                const size_t ei = static_cast<size_t>(cent[static_cast<size_t>(m_idx)]);
                const double dr = static_cast<double>(erows[ei]) - py;
                const double dc = static_cast<double>(ecols[ei]) - px;
                const double sq = dr * dr + dc * dc;
                if (sq < best_pt) best_pt = sq;
              }
            }
          }
          sum += best_pt;
          if (check_d_bound && (k & 31) == 31 && sum > abort_sum_d) {
            return best_bound + 1.0;
          }
        }
        return sum / static_cast<double>(n_steps);
      }

      for (size_t k = 0; k < n_steps; ++k) {
        const double px = col_scale * rxd[k] + column;
        const double py = row_scale * ryd[k] + row;
        if (py >= r_in_lo && py <= r_in_hi && px >= c_in_lo && px <= c_in_hi) {
          const int gr0 = static_cast<int>(py), gc0 = static_cast<int>(px);
          const int lr0 = gr0 - r0_p, lc0 = gc0 - c0_p;
          const double fr = py - gr0, fc = px - gc0;
          const size_t idx = static_cast<size_t>(lr0) * pw + lc0;
          const double d00 = dt[idx];
          const double d01 = dt[idx + 1];
          const double d10 = dt[idx + pw];
          const double d11 = dt[idx + pw + 1];
          const double distance = d00 * (1.0 - fr) * (1.0 - fc) +
                                  d01 * (1.0 - fr) * fc +
                                  d10 * fr * (1.0 - fc) +
                                  d11 * fr * fc;
          double best_pt = cap;
          if (distance < cap) {
            const double grad_row =
                (static_cast<double>(dt[idx + 2 * pw]) -
                 static_cast<double>(dt[idx - pw])) *
                0.5;
            const double grad_col =
                (static_cast<double>(dt[idx + 2]) -
                 static_cast<double>(dt[idx - 1])) *
                0.5;
            const double est_row = py - distance * grad_row;
            const double est_col = px - distance * grad_col;
            const int ex = static_cast<int>(est_col * 0.5) - gx0_p;
            const int ey = static_cast<int>(est_row * 0.5) - gy0_p;
            if (static_cast<unsigned>(ex) < static_cast<unsigned>(gw) &&
                static_cast<unsigned>(ey) < static_cast<unsigned>(gh)) {
              const size_t cell = static_cast<size_t>(ey) * gw + ex;
              const int32_t b = coff[cell], e = coff[cell + 1];
              for (int32_t m_idx = b; m_idx < e; ++m_idx) {
                const size_t ei = static_cast<size_t>(cent[static_cast<size_t>(m_idx)]);
                const double dr = static_cast<double>(erows[ei]) - py;
                const double dc = static_cast<double>(ecols[ei]) - px;
                const double sq = dr * dr + dc * dc;
                if (sq < best_pt) best_pt = sq;
              }
            }
          }
          sum += best_pt;
        } else {
          sum += nearest_edge_distance_squared_patch(patch, px, py, cap);
        }
        if (check_d_bound && (k & 31) == 31 && sum > abort_sum_d) {
          return best_bound + 1.0;
        }
      }
      return sum / static_cast<double>(n_steps);
    }
    for (size_t k = 0; k < n_steps; ++k) {
      const double px = col_scale * rxd[k] + column;
      const double py = row_scale * ryd[k] + row;
      sum += nearest_edge_distance_squared_patch(patch, px, py, cap);
      if (check_d_bound && (k & 31) == 31 && sum > abort_sum_d) {
        return best_bound + 1.0;
      }
    }
    return sum / static_cast<double>(n_steps);
  };

  Candidate pose = seed;
  int stalled = 0;
  double previous_best = 1e30;
  double row_step = 0.5, column_step = 0.5, angle_step = 0.25 * kPi / 180.0;
  double scale_step = scale_hint > 0.0 ? scale_hint : 0.0;
  double best = objective(pose.row, pose.column, pose.angle, pose.row_scale,
                          pose.col_scale);
  best_bound = best;
  static const bool multi_schedule = [] {
    const char* env = std::getenv("SM_NN_SCHEDULE");
    return env != nullptr && std::strcmp(env, "multi") == 0;
  }();
  static const int patience = [] {
    const char* env = std::getenv("SM_NN_PATIENCE");
    if (env == nullptr) return 0;
    const int parsed = std::atoi(env);
    return parsed >= 0 ? parsed : 0;
  }();

  for (int iteration = 0; iteration < iterations; ++iteration) {
    bool improved = true;
    while (improved) {
      improved = false;
      struct Axis {
        double* value;
        double step;
      };
      const Axis axes[5] = {{&pose.row, row_step},
                            {&pose.column, column_step},
                            {&pose.angle, angle_step},
                            {&pose.row_scale, scale_step},
                            {&pose.col_scale, scale_step}};
      for (const Axis& axis : axes) {
        if (axis.step <= 0.0) continue;
        for (const double direction : {-1.0, 1.0}) {
          const double original = *axis.value;
          *axis.value = original + direction * axis.step;
          const double dr = pose.row - seed.row;
          const double dc = pose.column - seed.column;
          double da = pose.angle - seed.angle;
          while (da > kPi) da -= 2 * kPi;
          while (da < -kPi) da += 2 * kPi;
          const double max_shift = model.from_contour && ignores_local_polarity(model)
                                       ? 4.0 : 2.5;
          const bool outside =
              dr * dr + dc * dc > max_shift * max_shift || std::fabs(da) > 0.08;
          const double value =
              outside ? 1e9
                      : objective(pose.row, pose.column, pose.angle,
                                  pose.row_scale, pose.col_scale);
          if (value < best - 1e-9) {
            best = value;
            best_bound = best;
            improved = true;
          } else {
            *axis.value = original;
          }
        }
      }
    }
    row_step *= 0.5;
    column_step *= 0.5;
    angle_step *= 0.5;
    scale_step *= 0.5;
    if (best >= previous_best - 1e-12) {
      if (++stalled >= patience && patience > 0) break;
    } else {
      stalled = 0;
    }
    previous_best = best;
    const int prev_stride = stride;
    if (multi_schedule) {
      const int remaining = iterations - 1 - iteration;
      if (remaining == 0)
        stride = 1;
      else if (remaining <= 1)
        stride = 2;
      else if (remaining <= 3)
        stride = 4;
      else
        stride = 8;
    } else if (iteration == iterations - 3) {
      stride = 1;
    }
    if (stride != prev_stride) {
      // Stride changed -> objective switches point subset / SIMD kernel, so re-evaluate `best` on new stride?
      // NOTE: preserve exact original behavior! Original code did NOT re-evaluate `best` on stride change;
      // `best` stayed at its previous value, which is the exact threshold `value < best - 1e-9` compares against,
      // so `best_bound = best` remains 100% mathematically identical!
      best_bound = best;
    }
  }

  Candidate refined = pose;
  refined.score = candidate_score(model, scene, refined);
  const double seed_score = candidate_score(model, scene, seed);
  if (refined.score + 0.02 < seed_score) {
    Candidate fallback = seed;
    fallback.score = seed_score;
    return fallback;
  }
  return refined;
}

Candidate refine_best(const ShapeModel& model, const ScenePyramid& scene,
                      const Candidate& seed, int iterations, double scale_hint) {
  if (refine_stats_counting()) ++g_refine_best_calls;
  // The nearest-neighbour cost is scalloped (correspondences switch as the pose
  // moves) and has several local minima, so the search's landing decides which one
  // the descent reaches. Multi-start: refine from the search pose plus a ring of
  // small perturbations and keep the lowest cost. SM_MULTISTART=N selects the
  // number of starts (0 = single, the previous behaviour).
  static const int starts = [] {
    const char* env = std::getenv("SM_MULTISTART");
    if (env == nullptr) return 0;
    const int parsed = std::atoi(env);
    return parsed < 0 ? 0 : parsed;
  }();
  static const int refine_mode = [] {
    const char* env = std::getenv("SM_REFINE");
    if (env == nullptr) return 10;  // ADOPTED: closed-form solve (was 0 = descent)
    if (std::strcmp(env, "dt") == 0) return 1;
    if (std::strcmp(env, "nn") == 0) return 2;
    if (std::strcmp(env, "score") == 0) return 3;
    if (std::strcmp(env, "gn") == 0) return 4;
    if (std::strcmp(env, "normal") == 0) return 5;
    if (std::strcmp(env, "translate") == 0) return 6;
    if (std::strcmp(env, "anglescore") == 0) return 7;
    if (std::strcmp(env, "pareto") == 0) return 8;
    if (std::strcmp(env, "gradient") == 0) return 9;  // refine_gradient_gn: HALCON's observation
    if (std::strcmp(env, "field") == 0) return 10;    // refine_field_gn: all mechanisms together
    return 0;
  }();

  std::vector<Candidate> seeds;
  seeds.push_back(seed);
  if (starts > 1) {
    // Perturbations stay well inside the refinement's 2.5 px trust radius.
    static const double offsets[8][2] = {{-0.6, 0.0},  {0.6, 0.0},  {0.0, -0.6},
                                         {0.0, 0.6},   {-0.6, -0.6}, {0.6, 0.6},
                                         {-0.6, 0.6},  {0.6, -0.6}};
    for (int i = 0; i < starts - 1 && i < 8; ++i) {
      Candidate other = seed;
      other.row += offsets[i][0];
      other.column += offsets[i][1];
      seeds.push_back(other);
    }
  }

  const int coarse_iterations = starts > 1 ? std::max(2, iterations / 2) : iterations;
  std::vector<Candidate> polished(seeds.size());
  std::vector<double> costs(seeds.size(), 1e9);

  static const bool use_local_nn_patch = [] {
    const char* env = std::getenv("SM_FULL_SCENE_NN");
    return env == nullptr || std::atoi(env) == 0;
  }();
  const bool special_nn_obs =
      nn_field_observation() || nn_continuous_observation() || mad_enabled() ||
      (std::getenv("SM_NN_SIGNED") != nullptr && std::atoi(std::getenv("SM_NN_SIGNED")) != 0) ||
      (std::getenv("SM_NN_FEATURE") != nullptr && std::atoi(std::getenv("SM_NN_FEATURE")) != 0) ||
      (std::getenv("SM_NN_LOCAL_CELLS") != nullptr && std::atoi(std::getenv("SM_NN_LOCAL_CELLS")) != 0) ||
      (std::getenv("SM_NN_DT_ONLY") != nullptr && std::atoi(std::getenv("SM_NN_DT_ONLY")) != 0) ||
      (std::getenv("SM_NN_POLISH") != nullptr && std::atoi(std::getenv("SM_NN_POLISH")) != 0);
  static const bool lsq_chain_on = [] {
    const char* env = std::getenv("SM_LSQ_CHAIN");
    return env != nullptr && std::atoi(env) != 0;
  }();

  static const bool force_nn_patch = [] {
    const char* env = std::getenv("SM_FORCE_NN_PATCH");
    return env != nullptr && std::atoi(env) != 0;
  }();
  if (!force_nn_patch && refine_mode == 10 && !special_nn_obs &&
      !lsq_chain_on && seeds.size() == 1 &&
      (!ignores_local_polarity(model) ||
       (model.from_contour && model.levels[0].points.size() > 1200))) {
    return refine_field_gn(model, scene, seed, iterations, scale_hint);
  }

  if (use_local_nn_patch && !special_nn_obs && !model.levels.empty() &&
      !scene.fields.empty()) {
    static thread_local NnSpatialPatch local_patch;
    const auto box = compute_rotated_candidate_box(
        model.levels[0], seed.row, seed.column, seed.angle, seed.row_scale,
        seed.col_scale, 0.10, 4.0 * std::max(0.0, scale_hint) + 0.05, 24);
    const bool can_narrow_dt = (seeds.size() == 1 && scale_hint <= 0.0);
    build_nn_spatial_patch(scene, box[0], box[1], box[2], box[3], &local_patch,
                           can_narrow_dt ? &model.levels[0] : nullptr,
                           can_narrow_dt ? &seed : nullptr,
                           model.from_contour && ignores_local_polarity(model) ? 6.5f : 5.0f);
    for (size_t i = 0; i < seeds.size(); ++i) {
      polished[i] = refine_distance_nn_patch(
          model, scene, local_patch, seeds[i], coarse_iterations, scale_hint);
    }
    if (polished.size() == 1 && refine_mode == 10) {
      costs[0] = 0.0;
    } else {
      for (size_t i = 0; i < polished.size(); ++i) {
        costs[i] = nn_objective_value_patch(
            model, local_patch, polished[i].row, polished[i].column,
            polished[i].angle, polished[i].row_scale, polished[i].col_scale);
      }
    }
  } else {
    for (size_t i = 0; i < seeds.size(); ++i)
      polished[i] = refine_distance_nn(model, scene, seeds[i], coarse_iterations,
                                       scale_hint);
    // Score the starts by the same cost the arbiter uses.
    for (size_t i = 0; i < polished.size(); ++i)
      costs[i] = nn_objective_value(model, scene, polished[i].row,
                                    polished[i].column, polished[i].angle,
                                    polished[i].row_scale, polished[i].col_scale);
  }
  size_t best_index = 0;
  for (size_t i = 1; i < costs.size(); ++i)
    if (costs[i] < costs[best_index]) best_index = i;
  const Candidate winner_start = polished[best_index];

  // SM_REFINE=gn: the Gauss-Newton refiner, which has existed in this file but was
  // never called. It costs one correspondence evaluation plus a line search per
  // iteration, against the coordinate descent's ~200 objective evaluations, so it is
  // the candidate for a large sub-pixel saving -- measured below before any adoption.
  // SM_LSQ_CHAIN=1: the closed-form normal-equation refinement, built off-path and verified there in six units
  // (src/lsq_*.cpp, tests/lsq_*_test.cpp, all run by gate 6). OFF by default, so with the variable unset this
  // branch is dead and the guard pose is bit-identical.
  //
  // **It must sit BEFORE the mode dispatch, not after it.** The first version of this branch was placed after
  // `if (refine_mode == 10) return refine_field_gn(...)` -- and mode 10 is the default, so the branch was
  // unreachable and the setting did nothing. Neither the build nor the unchanged guard pose could see that: the
  // guard runs with the variable unset, and an unreachable branch compiles cleanly. What found it was asking
  // whether the new path runs at all.
  //
  // **What this branch does NOT settle is the pose convention.** The candidate carries (row, column, angle) and
  // the chain carries (t_x, t_y, theta); whether the candidate's row and column are absolute positions or offsets
  // from the model origin is a question about this file, not about the units. So the branch prints the candidate
  // it started from and the pose it reached, and the measurement round reads both to settle the mapping.
  if (lsq_chain_on) {
    std::fprintf(stderr,
                 "lsq_chain: start row=%.6f col=%.6f angle_deg=%.6f (row_scale=%.6f col_scale=%.6f)\n",
                 winner_start.row, winner_start.column, winner_start.angle, winner_start.row_scale,
                 winner_start.col_scale);
    Candidate lsq_out = refine_lsq_chain(model, scene, winner_start, iterations, scale_hint);
    std::fprintf(stderr, "lsq_chain: end   row=%.6f col=%.6f angle_deg=%.6f score=%.6f\n", lsq_out.row,
                 lsq_out.column, lsq_out.angle, lsq_out.score);
    return lsq_out;
  }

  if (refine_mode == 4)
    return refine_distance_gn(model, scene, winner_start, iterations, scale_hint);
  if (refine_mode == 5)
    return refine_distance_normal(model, scene, winner_start, iterations, scale_hint);
  if (refine_mode == 9)
    return refine_gradient_gn(model, scene, winner_start, iterations, scale_hint);
  if (refine_mode == 10)
    return refine_field_gn(model, scene, winner_start, iterations, scale_hint);
  if (refine_mode == 8) {
    // Edge-distance first (it is the shipped path and gives the better real-image answer), then the
    // Pareto walk, which cannot make either objective worse than that answer.
    Candidate base = refine_distance_nn(model, scene, winner_start, iterations, scale_hint);
    Candidate base_dt = refine_distance_dt(model, scene, winner_start, iterations,
                                           scale_hint);
    const double dt_cost = nn_objective_value(model, scene, base_dt.row, base_dt.column,
                                              base_dt.angle, base_dt.row_scale,
                                              base_dt.col_scale);
    const double nn_cost = nn_objective_value(model, scene, base.row, base.column,
                                              base.angle, base.row_scale, base.col_scale);
    if (dt_cost < nn_cost) base = base_dt;
    return refine_pareto(model, scene, base, 8, scale_hint);
  }
  if (refine_mode == 7) {
    // Edge-distance first (its translation is the closer one), then the similarity for the ANGLE
    // only -- the composition the two measurements require.
    Candidate base = refine_distance_nn(model, scene, winner_start, iterations, scale_hint);
    Candidate base_dt = refine_distance_dt(model, scene, winner_start, iterations,
                                           scale_hint);
    const double dt_cost = nn_objective_value(model, scene, base_dt.row, base_dt.column,
                                              base_dt.angle, base_dt.row_scale,
                                              base_dt.col_scale);
    const double nn_cost = nn_objective_value(model, scene, base.row, base.column,
                                              base.angle, base.row_scale, base.col_scale);
    if (dt_cost < nn_cost) base = base_dt;
    return refine_angle_score(model, scene, base, 6);
  }
  if (refine_mode == 6) {
    // Compose: the edge-distance refinement first (which is the shipped path and handles the
    // rotation), then the similarity for the translation phase only. NOTE: this must call the
    // underlying refiners, NOT refine_best -- the first version of this line called refine_best
    // from inside refine_best, recursed, and returned poses hundreds of pixels away.
    Candidate base = refine_distance_nn(model, scene, winner_start, iterations, scale_hint);
    Candidate base_dt = refine_distance_dt(model, scene, winner_start, iterations,
                                           scale_hint);
    const double dt_cost = nn_objective_value(model, scene, base_dt.row, base_dt.column,
                                              base_dt.angle, base_dt.row_scale,
                                              base_dt.col_scale);
    const double nn_cost = nn_objective_value(model, scene, base.row, base.column,
                                              base.angle, base.row_scale, base.col_scale);
    if (dt_cost < nn_cost) base = base_dt;
    return refine_translation(model, scene, base, 6);
  }
  // With a single start, `winner_start` IS the output of the refinement above, so
  // refining it again repeats the whole descent from its own result -- and the
  // convergence trace shows that second descent reaching its final cost on its first
  // iteration, i.e. the work is pure repetition (about eighty objective evaluations per
  // candidate, six iterations at the coarse stride plus two at the fine one). Only with
  // several starts is `winner_start` a different seed that still needs refining.
  static const bool reuse_single_start = [] {
    const char* env = std::getenv("SM_SP_REUSE");
    return env != nullptr && std::atoi(env) != 0;
  }();
  Candidate nn = (reuse_single_start && starts <= 1)
                     ? polished[0]
                     : refine_distance_nn(model, scene, winner_start, iterations,
                                          scale_hint);
  if (refine_mode == 2) return nn;
  Candidate dt = refine_distance_dt(model, scene, winner_start, iterations,
                                    scale_hint);
  if (refine_mode == 1) return dt;
  const double dt_cost =
      nn_objective_value(model, scene, dt.row, dt.column, dt.angle,
                                  dt.row_scale, dt.col_scale);
  const double nn_cost =
      nn_objective_value(model, scene, nn.row, nn.column, nn.angle,
                                  nn.row_scale, nn.col_scale);
  const Candidate& winner = nn_cost <= dt_cost ? nn : dt;
  Candidate result = winner;
  result.score = score_at_aniso(model, scene, 0, std::cos(result.angle),
                                std::sin(result.angle), result.row_scale,
                                result.col_scale, result.row, result.column, 0.0);
  return result;
}


Candidate refine_distance_dt(const ShapeModel& model, const ScenePyramid& scene,
                             const Candidate& seed, int iterations,
                             double scale_hint);

// Sub-pixel nearest-neighbour refinement (see refine_distance below).
/// Integer distance-transform refinement. The objective is the mean squared
/// distance from the transformed model points to the integer-grid edge mask; it is
/// exact when the scene's edges land on the grid (a pixel-exact copy), which is
/// why it carries the 0 deg case.
Candidate refine_distance_dt(const ShapeModel& model, const ScenePyramid& scene,
                             const Candidate& seed, int iterations,
                             double scale_hint) {
  ensure_scene_edges(scene);
  if (scene.edge_points.empty() || model.levels.empty() || scene.fields.empty())
    return seed;
  const GradientField& field = scene.fields[0];
  const int width = field.width, height = field.height;
  ensure_nn_distance(scene);
  const std::vector<float>& distance = scene.nn_distance;
  const ModelLevel& level = model.levels[0];
  long long objective_calls = 0;
  const auto objective = [&](double row, double column, double angle,
                             double row_scale, double col_scale) {
    ++objective_calls;
    const double cos_a = std::cos(angle), sin_a = std::sin(angle);
#if defined(__AVX2__)
    // Guard: width/height come from scene.fields[0] (line 2336) while `distance` is scene.nn_distance (2338).
    // The SIMD routine indexes the distance buffer with those dimensions and does no bounds check, whereas the
    // scalar path below does -- so if the two buffers disagree it reads out of bounds and faults inside an
    // AVX2 intrinsic. gdb named exactly that: sm::dt_objective_simd with width=638 height=504 and a return
    // address of 0, on wafer01/256, deterministically (10 of 10), whenever a refinement mode routed through
    // this objective. Skipping the SIMD path when the buffer disagrees with the field dimensions falls back to
    // the checked scalar path. The shipped default never enters this code, so the pose cannot move.
    if (static_cast<size_t>(width) * static_cast<size_t>(height) == distance.size()) {
      const double simd = dt_objective_simd(level, distance, width, height, cos_a,
                                            sin_a, row_scale, col_scale, row, column);
      if (simd >= 0.0) return simd;
    }
#endif
    double sum = 0.0;
    int counted = 0;
    for (const ModelPoint& point : level.points) {
      const double px =
          col_scale * (cos_a * point.x + sin_a * point.y) + column;
      const double py = row_scale * (-sin_a * point.x + cos_a * point.y) + row;
      if (px < 1.0 || py < 1.0 || px > width - 2.0 || py > height - 2.0) continue;
      const int r0 = static_cast<int>(py), c0 = static_cast<int>(px);
      const int r1 = std::min(r0 + 1, height - 1);
      const int c1 = std::min(c0 + 1, width - 1);
      const double fr = py - r0, fc = px - c0;
      const double value =
          distance[static_cast<size_t>(r0) * width + c0] * (1 - fr) * (1 - fc) +
          distance[static_cast<size_t>(r0) * width + c1] * (1 - fr) * fc +
          distance[static_cast<size_t>(r1) * width + c0] * fr * (1 - fc) +
          distance[static_cast<size_t>(r1) * width + c1] * fr * fc;
      sum += value * value;
      ++counted;
    }
    return counted > 0 ? sum / counted : 1e9;
  };

  Candidate pose = seed;
  double row_step = 0.5, column_step = 0.5, angle_step = 0.25 * kPi / 180.0;
  double scale_step = scale_hint > 0.0 ? scale_hint : 0.0;
  double best = objective(pose.row, pose.column, pose.angle, pose.row_scale,
                          pose.col_scale);
  long long evaluations = 0;
  evaluations = 1;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    bool improved = true;
    while (improved) {
      improved = false;
      struct Axis {
        double* value;
        double step;
      };
      const Axis axes[5] = {{&pose.row, row_step},
                            {&pose.column, column_step},
                            {&pose.angle, angle_step},
                            {&pose.row_scale, scale_step},
                            {&pose.col_scale, scale_step}};
      for (const Axis& axis : axes) {
        if (axis.step <= 0.0) continue;
        for (const double direction : {-1.0, 1.0}) {
          const double original = *axis.value;
          *axis.value = original + direction * axis.step;
          const double dr = pose.row - seed.row;
          const double dc = pose.column - seed.column;
          double da = pose.angle - seed.angle;
          while (da > kPi) da -= 2 * kPi;
          while (da < -kPi) da += 2 * kPi;
          const bool outside =
              dr * dr + dc * dc > 2.5 * 2.5 || std::fabs(da) > 0.08;
          ++evaluations;
          const double value =
              outside ? 1e9
                      : objective(pose.row, pose.column, pose.angle,
                                  pose.row_scale, pose.col_scale);
          if (value < best - 1e-9) {
            best = value;
            improved = true;
          } else {
            *axis.value = original;
          }
        }
      }
    }
    row_step *= 0.5;
    column_step *= 0.5;
    angle_step *= 0.5;
    scale_step *= 0.5;
  }
  return pose;
}

/// One objective evaluation that also accumulates the Gauss-Newton normal
/// equations for (drow, dcol, dangle, dscale), using the correspondences it
/// already finds. The candidate step is then verified against the plain
/// objective, so exactness does not depend on the linearisation.
struct CorrespondenceObjective {
  double cost = 1e9;
  double a[4][4] = {};
  double b[4] = {};
  int used = 0;

  void add(double jac_row, double jac_col, double jac_angle, double jac_scale,
           double residual) {
    const double jac[4] = {jac_row, jac_col, jac_angle, jac_scale};
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) a[i][j] += jac[i] * jac[j];
      b[i] += jac[i] * residual;
    }
    ++used;
  }
};

CorrespondenceObjective evaluate_with_correspondences(const ShapeModel& model,
                                                      const ScenePyramid& scene,
                                                      double row, double column,
                                                      double angle,
                                                      double row_scale,
                                                      double col_scale,
                                                      double* mean_cost) {
  CorrespondenceObjective out;
  const ModelLevel& level = model.levels[0];
  // The SAME cap the refinement's objective uses. It was hard-coded to 4.0 here while the
  // refinement reads nn_cap(), so the function being minimised and the function being scored
  // were not the same: measured on the 45 deg synthetic scene, the refinement converged to
  // 1.063403 under its own cap while this function read 1.061411 at that pose and 1.031276 at a
  // point 0.28 px away -- a straight line toward which improved it, which a converged descent
  // cannot allow. One cap, or neither number means anything.
  const double cap = nn_cap();
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  constexpr double kGridCell = 2.0;
  const int grid_width = scene.nn_grid_width;
  const int grid_height = scene.nn_grid_height;
  const std::vector<std::vector<int>>& cells = scene.nn_cells;
  double sum = 0.0;
  int counted = 0;
  for (const ModelPoint& point : level.points) {
    const double px =
        col_scale * (cos_a * point.x + sin_a * point.y) + column;
    const double py =
        row_scale * (-sin_a * point.x + cos_a * point.y) + row;
    const int cx0 = static_cast<int>(px / kGridCell);
    const int cy0 = static_cast<int>(py / kGridCell);
    double best = cap;
    double best_row = 0, best_col = 0;
    bool found = false;
    for (int ring = 1; ring <= nn_rings() && best >= cap; ++ring) {
      for (int dy = -ring; dy <= ring; ++dy) {
        for (int dx = -ring; dx <= ring; ++dx) {
          if (std::max(std::abs(dy), std::abs(dx)) != ring) continue;
          const int gx = cx0 + dx, gy = cy0 + dy;
          if (gx < 0 || gy < 0 || gx >= grid_width || gy >= grid_height) continue;
          for (const int index : cells[static_cast<size_t>(gy) * grid_width + gx]) {
            const EdgePoint& target = scene.edge_points[static_cast<size_t>(index)];
            const double dr = target.row - py;
            const double dc = target.col - px;
            const double squared = dr * dr + dc * dc;
            if (squared < best) {
              best = squared;
              best_row = dr;
              best_col = dc;
              found = true;
            }
          }
        }
      }
    }
    sum += best;
    ++counted;
    if (!found) continue;
    const double distance = std::sqrt(best);
    if (distance < 1e-9) continue;
    // unit_* points from the model point toward the observed edge; the Jacobian
    // is that direction against the pose parameters.
    const double unit_row = best_row / distance;
    const double unit_col = best_col / distance;
    const double arm_col = py - row;
    const double arm_row = -(px - column);
    const double jac_angle = unit_row * arm_row + unit_col * arm_col;
    const double jac_scale =
        row_scale > 1e-9
            ? (unit_row * (py - row) + unit_col * (px - column)) / row_scale
            : 0.0;
    out.add(unit_row, unit_col, jac_angle, jac_scale, distance);
  }
  const double mean = counted > 0 ? sum / counted : 1e9;
  out.cost = mean;
  if (mean_cost != nullptr) *mean_cost = mean;
  return out;
}

/// Gauss-Newton refinement against the exact nearest-neighbour objective: each
/// evaluation also yields the normal equations, so a step costs one objective
/// evaluation plus one verification instead of the coordinate descent's ~200.
Candidate refine_distance_gn(const ShapeModel& model, const ScenePyramid& scene,
                            const Candidate& seed, int iterations,
                            double scale_hint) {
  ensure_scene_edges(scene);
  if (scene.edge_points.empty() || model.levels.empty() || scene.fields.empty())
    return seed;
  ensure_nn_grid(scene);
  Candidate pose = seed;
  double cost = 0.0;
  evaluate_with_correspondences(model, scene, pose.row, pose.column, pose.angle,
                                pose.row_scale, pose.col_scale, &cost);
  pose.score = cost;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const CorrespondenceObjective objective = evaluate_with_correspondences(
        model, scene, pose.row, pose.column, pose.angle, pose.row_scale,
        pose.col_scale, nullptr);
    if (objective.used < 12) break;
    // Solve the 4x4 normal equations by Gaussian elimination with partial
    // pivoting; the matrix is small and well conditioned near a good pose.
    double matrix[4][5] = {};
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) matrix[i][j] = objective.a[i][j];
      matrix[i][4] = objective.b[i];
    }
    bool singular = false;
    for (int col = 0; col < 4 && !singular; ++col) {
      int pivot = col;
      for (int row = col + 1; row < 4; ++row)
        if (std::fabs(matrix[row][col]) > std::fabs(matrix[pivot][col]))
          pivot = row;
      if (std::fabs(matrix[pivot][col]) < 1e-9) {
        singular = true;
        break;
      }
      if (pivot != col)
        for (int k = 0; k < 5; ++k) std::swap(matrix[col][k], matrix[pivot][k]);
      for (int row = 0; row < 4; ++row) {
        if (row == col) continue;
        const double factor = matrix[row][col] / matrix[col][col];
        for (int k = col; k < 5; ++k) matrix[row][k] -= factor * matrix[col][k];
      }
    }
    if (singular) break;
    const double step[4] = {matrix[0][4] / matrix[0][0],
                            matrix[1][4] / matrix[1][1],
                            matrix[2][4] / matrix[2][2],
                            matrix[3][4] / matrix[3][3]};
    if (std::fabs(step[0]) > 3.0 || std::fabs(step[1]) > 3.0 ||
        std::fabs(step[2]) > 0.2 || std::fabs(step[3]) > 0.1)
      break;
    // Line search on the exact objective: accept the first step that improves.
    double factor = 1.0;
    bool improved = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
      const double trial_row = pose.row + step[0] * factor;
      const double trial_col = pose.column + step[1] * factor;
      const double trial_angle = pose.angle + step[2] * factor;
      const double trial_scale =
          scale_hint > 0.0 ? pose.scale + step[3] * factor : pose.scale;
      double trial_cost = 0.0;
      evaluate_with_correspondences(model, scene, trial_row, trial_col,
                                    trial_angle, pose.row_scale, pose.col_scale,
                                    &trial_cost);
      if (trial_cost < cost - 1e-9) {
        pose.row = trial_row;
        pose.column = trial_col;
        pose.angle = trial_angle;
        pose.scale = trial_scale;
        cost = trial_cost;
        improved = true;
        break;
      }
      factor *= 0.5;
    }
    if (!improved) break;
  }
  pose.score = score_at_transformed(model, scene, 0, std::cos(pose.angle),
                                    std::sin(pose.angle), pose.scale, pose.row,
                                    pose.column, 0.0);
  return pose;
}

Candidate refine_distance_nn(const ShapeModel& model, const ScenePyramid& scene,
                             const Candidate& seed, int iterations,
                             double scale_hint) {
  ensure_scene_edges(scene);
  if (scene.edge_points.empty() || model.levels.empty() || scene.fields.empty())
    return seed;
  ensure_nn_grid(scene);
  ensure_nn_distance(scene);

  const ModelLevel& level = model.levels[0];
  const double max_distance_squared = nn_cap();  // Cap: a point beyond it contributes a constant and stops pulling, so a half-unmatched model drifts (measured 1.88 px at 45 deg with cap 4 / half the points unmatched).
  // Robust per-iteration threshold (see nn_robust_threshold). It starts at the shipped cap, so with
  // the filter off the objective is bit-identical to before this change.
  double distance_threshold = max_distance_squared;
  // Sub-pixel nearest-neighbour objective via the distance-transform descent (see
  // nearest_edge_distance_squared): exact sub-pixel targets, no dropping of model
  // points, and one grid cell per point instead of a ring search.
  // `stride` subsamples the model points: the coarse passes of the descent only
  // need a representative set, and the final pass uses every point.
  //
  // SM_NN_STRIDE=8 is a measured SPEED option, not the default: it takes the shipped
  // pair from 11.7-12.1 ms to 9.6-10.3 ms (HALCON parity) and leaves every golden
  // detection count and the 0-30 deg accuracy identical, but it costs angle accuracy
  // at 45 deg (the delta against HALCON goes from -0.010 to -0.143 deg), and 0.02 deg
  // is one of the few criteria currently met there. Accuracy outranks speed, so 4
  // stays.
  static const int initial_stride = [] {
    const char* env = std::getenv("SM_NN_STRIDE");
    const int parsed = env == nullptr ? 4 : std::atoi(env);
    return parsed >= 1 ? parsed : 4;
  }();
  int stride = initial_stride;
  long long objective_calls = 0;
  static const bool simd_objective = [] {
    const char* env = std::getenv("SM_NN_SIMD");
    return env == nullptr || std::atoi(env) != 0;
  }();
  static const bool simd_all_strides = [] {
    const char* env = std::getenv("SM_NN_SIMD");
    return env != nullptr && std::atoi(env) == 2;
  }();
  const auto objective = [&](double row, double column, double angle,
                             double row_scale, double col_scale) {
    ++objective_calls;
    const double cos_a = std::cos(angle), sin_a = std::sin(angle);
#if defined(__AVX2__)
    // Only the stride-1 iterations use the SIMD kernel by default. Measured with eight
    // interleaved pairs: SIMD on every stride saves 2.10 ms of the sub-pixel stage but
    // changes the answer (a different local optimum, clip-free 45 deg 0.4554 -> 0.5537),
    // because it resolves the nearest edge from the transform's payload where the scalar
    // path scans the cell grid; SIMD on stride 1 alone saves about 1.0 ms and is
    // bit-identical. SM_NN_SIMD=2 enables every stride for experiments.
    if (simd_objective && (stride == 1 || simd_all_strides)) {
      const double simd = nn_objective_simd(model, scene, level, cos_a, sin_a,
                                            row_scale, col_scale, row, column,
                                            stride);
      if (simd >= 0.0) return simd;
    }
#endif
    double sum = 0.0;
    int counted = 0;
    // With the robust filter on, a point whose squared distance reaches the threshold is an outlier
    // and is DROPPED -- not capped. That is the reference's behaviour (it compacts the survivors and
    // fits the rest) and it is what removes the drift this cap caused: a capped far point still enters
    // the average and biases the pose, whereas a dropped one cannot.
    const double cap = distance_threshold;
    for (size_t i = 0; i < level.points.size(); i += static_cast<size_t>(stride)) {
      const ModelPoint& point = level.points[i];
      const double px =
          col_scale * (cos_a * point.x + sin_a * point.y) + column;
      const double py = row_scale * (-sin_a * point.x + cos_a * point.y) + row;
      const double model_row = -sin_a * point.nx + cos_a * point.ny;
      const double model_col = cos_a * point.nx + sin_a * point.ny;
      double d2;
      if (nn_field_observation()) {
        // The interpolated per-pixel offset IS the signed distance along the normal, so it is the
        // residual directly (see the declaration in model.hpp for the algebra). No lookup, so no jump.
        if (!scene.edge_offset_ready) { ensure_edge_offset_field(scene); }
        const int fw = scene.fields[0].width, fh = scene.fields[0].height;
        double value = 0.0;
        if (px >= 0.0 && py >= 0.0 && px <= fw - 1.0 && py <= fh - 1.0) {
          const int fr0 = static_cast<int>(py), fc0 = static_cast<int>(px);
          const int fr1 = std::min(fr0 + 1, fh - 1), fc1 = std::min(fc0 + 1, fw - 1);
          const double wr = py - fr0, wc = px - fc0;
          const float* f = scene.edge_offset_field.data();
          value = f[static_cast<size_t>(fr0) * fw + fc0] * (1 - wr) * (1 - wc) +
                  f[static_cast<size_t>(fr0) * fw + fc1] * (1 - wr) * wc +
                  f[static_cast<size_t>(fr1) * fw + fc0] * wr * (1 - wc) +
                  f[static_cast<size_t>(fr1) * fw + fc1] * wr * wc;
        }
        // The field's offset is measured along the PIXEL'S OWN gradient direction, while the
        // accumulator wants a distance along the MODEL's normal. Projecting one onto the other is the
        // factor the reference's kernel applies explicitly -- its residual is
        //   |(a1 - a3) * a5 + (a2 - a4) * a6|,  i.e. the difference dotted with the normal a5,a6.
        // Omitting it was measurably wrong: the field observation scored -0.2356 deg of angle error
        // before this factor and 3.6x better than the nearest-neighbour lookup after it, which is what
        // identified the omission.
        float sgx = 0, sgy = 0;
        if (sample_gradient(scene.fields[0], static_cast<float>(py), static_cast<float>(px), &sgx,
                            &sgy)) {
          const double snorm = std::sqrt(static_cast<double>(sgx) * sgx +
                                         static_cast<double>(sgy) * sgy);
          if (snorm > 1e-9) {
            const double dot = (static_cast<double>(sgx) / snorm) * model_col +
                               (static_cast<double>(sgy) / snorm) * model_row;
            value *= dot;
          }
        }
        d2 = value * value;
      } else if (nn_continuous_observation()) {
        // The reference's observation: the distance along the normal to an INTERPOLATED corresponding
        // edge position. Continuous, so it carries no grid-quantisation bias; see section 40.
        const double offset = nn_continuous_offset(model, scene, px, py, model_row,
                                                   model_col, cap);
        d2 = offset * offset;
      } else {
        d2 = nearest_edge_distance_squared(scene, px, py, cap, model_row, model_col);
      }
      if (mad_enabled() && !(d2 < cap)) continue;
      sum += d2;
      ++counted;
    }
    return counted > 0 ? sum / counted : 1e9;
  };

  long long evaluations = 0;
  Candidate pose = seed;
  int stalled = 0;
  double previous_best = 1e30;
  double row_step = 0.5, column_step = 0.5, angle_step = 0.25 * kPi / 180.0;
  double scale_step = scale_hint > 0.0 ? scale_hint : 0.0;
  double best = objective(pose.row, pose.column, pose.angle, pose.row_scale,
                          pose.col_scale);
  for (int iteration = 0; iteration < iterations; ++iteration) {

    // Refresh the robust distance threshold for this iteration's pose. Once per iteration, not once
    // per objective evaluation: the distance distribution moves far more slowly than the pose, and the
    // objective is called a few hundred times inside the loop below.
    if (mad_enabled()) {
      const double cos_t = std::cos(pose.angle), sin_t = std::sin(pose.angle);
      distance_threshold = nn_robust_threshold(model, scene, level, cos_t, sin_t,
                                               pose.row_scale, pose.col_scale, pose.row,
                                               pose.column, stride);
    }
    bool improved = true;
    while (improved) {
      improved = false;
      struct Axis {
        double* value;
        double step;
      };
      const Axis axes[5] = {{&pose.row, row_step},
                            {&pose.column, column_step},
                            {&pose.angle, angle_step},
                            {&pose.row_scale, scale_step},
                            {&pose.col_scale, scale_step}};
      for (const Axis& axis : axes) {
        if (axis.step <= 0.0) continue;
        for (const double direction : {-1.0, 1.0}) {
          const double original = *axis.value;
          *axis.value = original + direction * axis.step;
          const double dr = pose.row - seed.row;
          const double dc = pose.column - seed.column;
          double da = pose.angle - seed.angle;
          while (da > kPi) da -= 2 * kPi;
          while (da < -kPi) da += 2 * kPi;
          // The search's pose is already a full pyramid result; this stage only
          // polishes it. A wider bound lets it correct a coarse-stage landing
          // error (0.9 px at 30 deg) without letting it wander.
          const bool outside = dr * dr + dc * dc > 2.5 * 2.5 ||
                              std::fabs(da) > 0.08;
          const double value =
              outside ? 1e9
                      : objective(pose.row, pose.column, pose.angle,
                                  pose.row_scale, pose.col_scale);
          if (value < best - 1e-9) {
            best = value;
            improved = true;
          } else {
            *axis.value = original;
          }
        }
      }
    }
    row_step *= 0.5;
    column_step *= 0.5;
    angle_step *= 0.5;
    scale_step *= 0.5;
    // Subsample schedule. The old one kept stride 4 for the first iterations and then
    // used EVERY point for the last three, so those three cost 4x each -- about 65% of
    // the stage (measured: the sub-pixel stage is 5.1 ms of an 11.0 ms find, against
    // HALCON's 2.15 ms). SM_NN_SCHEDULE=multi halves down instead (8x, 4x, 2x, then
    // every point for the final iteration), which keeps the last word with the full
    // point set while making the early iterations much cheaper.
    static const bool multi_schedule = [] {
      const char* env = std::getenv("SM_NN_SCHEDULE");
      return env != nullptr && std::strcmp(env, "multi") == 0;
    }();
    if (std::getenv("SM_TIMING") != nullptr)
      std::fprintf(stderr,
                   "  subpixel it%d: stride=%d cost=%.6f objective_calls=%lld\n",
                   iteration + 1, stride, best, objective_calls);
    // Convergence stop. Measured on the shipped pair, the descent reaches its final
    // cost at iteration 6 and the two remaining iterations (which use EVERY model
    // point, the most expensive ones) change nothing: 1.063403 at it6, it7 and it8,
    // and the second refinement of the same match converges on its first iteration.
    // Stopping after `patience` iterations with no improvement is therefore free here
    // and is exactly the standard convergence test.
    // Default 0 (off): the stop was measured and REJECTED -- six interleaved runs gave
    // 11.89 ms with it against 11.53 ms without (i.e. no gain within this machine's
    // +-1.5 ms noise), and it changed the reported pose (244.5000/176.0000/335.666894
    // against 244.5781/176.1250/335.713769). The convergence observation that motivated
    // it was real on that one case (the two full-point iterations changed nothing), but
    // it does not generalise, so the descent keeps its scheduled length.
    static const int patience = [] {
      const char* env = std::getenv("SM_NN_PATIENCE");
      // ADOPTED as the default: the closed-form solve (mode 10). Evidence, all measured in this
      // objective: across 10/20/50 Mpx the ANGLE spread falls from 0.406 deg to 0.107 deg (3.8x
      // tighter) and the POSITION spread from 0.278 px to 0.007 px (40x tighter, upper bound 0.376 px
      // against the descent's 0.524), for a recurring cost of +6.8% (interleaved, n=12) plus a one-time
      // 33 ms per-scene field build. The descent's better 50 Mpx position (0.246) is a lucky lattice
      // landing, not a reason to prefer it: its own 10/20 Mpx results (0.394 / 0.524) are worse than its
      // 50 Mpx one, which the solve is not. SM_REFINE=desc (or any non-empty value) restores the old
      // behaviour, so the previous path stays reachable for comparison.
      if (env == nullptr) return 0;
      const int parsed = std::atoi(env);
      return parsed >= 0 ? parsed : 0;
    }();
    if (best >= previous_best - 1e-12) {
      if (++stalled >= patience && patience > 0) break;
    } else {
      stalled = 0;
    }
    previous_best = best;
    // Cheap objective for the early iterations, exact for the last ones.
    if (std::getenv("SM_NN_DT_ONLY") != nullptr &&
        std::atoi(std::getenv("SM_NN_DT_ONLY")) == 2)
      g_nn_use_cell_search = iteration >= iterations - 3;
    if (multi_schedule) {
      const int remaining = iterations - 1 - iteration;
      if (remaining == 0)
        stride = 1;
      else if (remaining <= 1)
        stride = 2;
      else if (remaining <= 3)
        stride = 4;
      else
        stride = 8;
    } else if (iteration == iterations - 3) {
      // Final iterations use every model point so the estimate is not limited by
      // the subsample.
      stride = 1;
    }
  }

  // One least-squares step off the descent's step lattice.
  //
  // Round 12 measured our answer against the TRUTH pose and found every offset to be an exact integer
  // multiple of this descent's final step (2^-9), while HALCON's offsets are not integer multiples of any
  // such step. A descent returns whichever lattice point it stopped on; a closed-form solve does not. So
  // the refinement ends in a solve here.
  {
    // OFF by default. Round 13 left this ON by default by mistake, which the guard check caught on the
    // next run: the shipped answer changed from 244.5781/176.1250/335.713769/0.833540 to
    // 244.5574/176.1156/335.689135/0.834161. The project's rule is that no measurement instrument may
    // change the default, and this one measurably improves the distance (0.2902 -> 0.2762) while costing
    // the angle (-0.0090 -> -0.0336), so it is not adopted either way. SM_NN_POLISH=1 enables it.
    static const bool polish = [] {
      const char* env = std::getenv("SM_NN_POLISH");
      return env != nullptr && std::atoi(env) != 0;
    }();
    if (polish) {
      ensure_edge_offset_field(scene);
      if (!scene.edge_offset_field.empty()) {
        const GradientField& field = scene.fields[0];
        const int width = field.width, height = field.height;
        const double cos_p = std::cos(pose.angle), sin_p = std::sin(pose.angle);
        const double scale_p = pose.row_scale;
        double m[3][3] = {};
        double rhs[3] = {};
        int used = 0;
        for (const ModelPoint& point : level.points) {
          const double px = scale_p * (cos_p * point.x + sin_p * point.y) + pose.column;
          const double py = scale_p * (-sin_p * point.x + cos_p * point.y) + pose.row;
          const double nc = cos_p * point.nx + sin_p * point.ny;
          const double nr = -sin_p * point.nx + cos_p * point.ny;
          if (py < 1.5 || px < 1.5 || py > height - 2.5 || px > width - 2.5) continue;
          const int r0 = static_cast<int>(py), c0 = static_cast<int>(px);
          const int r1 = std::min(r0 + 1, height - 1), c1 = std::min(c0 + 1, width - 1);
          const double wr = py - r0, wc = px - c0;
          const float* f = scene.edge_offset_field.data();
          double r = f[static_cast<size_t>(r0) * width + c0] * (1 - wr) * (1 - wc) +
                     f[static_cast<size_t>(r0) * width + c1] * (1 - wr) * wc +
                     f[static_cast<size_t>(r1) * width + c0] * wr * (1 - wc) +
                     f[static_cast<size_t>(r1) * width + c1] * wr * wc;
          float sgx = 0, sgy = 0;
          if (sample_gradient(field, static_cast<float>(py), static_cast<float>(px), &sgx, &sgy)) {
            const double sn = std::sqrt(static_cast<double>(sgx) * sgx +
                                        static_cast<double>(sgy) * sgy);
            if (sn > 1e-9)
              r *= (static_cast<double>(sgx) / sn) * nc + (static_cast<double>(sgy) / sn) * nr;
          }
          const double arm_col = py - pose.row;
          const double arm_row = -(px - pose.column);
          const double a[3] = {nr, nc, nc * arm_col + nr * arm_row};
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m[i][j] += a[i] * a[j];
            rhs[i] += a[i] * r;
          }
          ++used;
        }
        if (used >= 12) {
          double aug[3][4];
          bool bad = false;
          for (int i = 0; i < 3 && !bad; ++i) {
            double rowmax = 0.0;
            for (int j = 0; j < 3; ++j)
              rowmax = std::fabs(m[i][j]) > rowmax ? std::fabs(m[i][j]) : rowmax;
            if (rowmax <= 1e-12) { bad = true; break; }
            const double inv = 1.0 / rowmax;
            for (int j = 0; j < 3; ++j) aug[i][j] = m[i][j] * inv;
            aug[i][3] = rhs[i] * inv;
          }
          for (int col = 0; col < 3 && !bad; ++col) {
            int pivot = col;
            for (int r2 = col + 1; r2 < 3; ++r2)
              if (std::fabs(aug[r2][col]) > std::fabs(aug[pivot][col])) pivot = r2;
            if (std::fabs(aug[pivot][col]) < 1e-12) { bad = true; break; }
            if (pivot != col)
              for (int j = 0; j < 4; ++j) std::swap(aug[col][j], aug[pivot][j]);
            for (int r2 = 0; r2 < 3; ++r2) {
              if (r2 == col) continue;
              const double factor = aug[r2][col] / aug[col][col];
              if (factor == 0.0) continue;
              for (int j = col; j < 4; ++j) aug[r2][j] -= factor * aug[col][j];
            }
          }
          if (!bad) {
            const double d_row = aug[0][3] / aug[0][0];
            const double d_col = aug[1][3] / aug[1][1];
            const double d_ang = aug[2][3] / aug[2][2];
            if (std::fabs(d_row) <= 1.0 && std::fabs(d_col) <= 1.0 && std::fabs(d_ang) <= 0.05) {
              pose.row += d_row;
              pose.column += d_col;
              pose.angle += d_ang;
            }
          }
        }
      }
    }
  }

  Candidate refined = pose;
  refined.score = candidate_score(model, scene, refined);
  const double seed_score = candidate_score(model, scene, seed);
  // Safety net: the distance objective can still settle in a spurious basin. The
  // score is a trusted local indicator, so a refinement that visibly damages it
  // is rejected and the search's own pose is kept.
  if (refined.score + 0.02 < seed_score) {
    Candidate fallback = seed;
    fallback.score = seed_score;
    return fallback;
  }
  return refined;
}

}  // namespace

double score_pose(const ShapeModel& model, const ScenePyramid& scene, int level,
                  double row, double column, double angle, double min_score) {
  return score_at(model, scene, level, row, column, angle, min_score);
}

BidirectionalCost bidirectional_cost(const ShapeModel& model,
                                     const ScenePyramid& scene, double row,
                                     double column, double angle) {
  BidirectionalCost result;
  ensure_scene_edges(scene);
  if (scene.edge_points.empty() || model.levels.empty()) return result;
  const ModelLevel& level = model.levels[0];
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  std::vector<double> model_rows, model_cols;
  model_rows.reserve(level.points.size());
  model_cols.reserve(level.points.size());
  for (const ModelPoint& point : level.points) {
    model_cols.push_back(cos_a * point.x + sin_a * point.y + column);
    model_rows.push_back(-sin_a * point.x + cos_a * point.y + row);
  }
  // model -> scene, over the scene's grid
  ensure_nn_grid(scene);
  constexpr double kCell = 2.0;
  const int gw = scene.nn_grid_width, gh = scene.nn_grid_height;
  const std::vector<std::vector<int>>& cells = scene.nn_cells;
  double forward = 0;
  int forward_count = 0;
  for (size_t i = 0; i < model_rows.size(); ++i) {
    const double px = model_cols[i], py = model_rows[i];
    const int cx0 = static_cast<int>(px / kCell), cy0 = static_cast<int>(py / kCell);
    double best = 4.0;
    for (int ring = 1; ring <= 3 && best >= 4.0; ++ring) {
      for (int dy = -ring; dy <= ring; ++dy) {
        for (int dx = -ring; dx <= ring; ++dx) {
          if (std::max(std::abs(dy), std::abs(dx)) != ring) continue;
          const int gx = cx0 + dx, gy = cy0 + dy;
          if (gx < 0 || gy < 0 || gx >= gw || gy >= gh) continue;
          for (const int index : cells[static_cast<size_t>(gy) * gw + gx]) {
            const EdgePoint& target = scene.edge_points[static_cast<size_t>(index)];
            const double dr = target.row - py, dc = target.col - px;
            const double squared = dr * dr + dc * dc;
            if (squared < best) best = squared;
          }
        }
      }
    }
    forward += best;
    ++forward_count;
  }
  // scene -> model, brute force over the model points (the model set is small)
  double backward = 0;
  int backward_count = 0;
  for (const EdgePoint& edge : scene.edge_points) {
    double best = 4.0;
    for (size_t i = 0; i < model_rows.size(); ++i) {
      const double dr = edge.row - model_rows[i];
      const double dc = edge.col - model_cols[i];
      const double squared = dr * dr + dc * dc;
      if (squared < best) best = squared;
    }
    backward += best;
    ++backward_count;
  }
  result.model_to_scene = forward_count ? forward / forward_count : 0;
  result.scene_to_model = backward_count ? backward / backward_count : 0;
  result.model_points_used = forward_count;
  result.scene_points_used = backward_count;
  return result;
}

AngleReport angle_report(const ShapeModel& model, const ScenePyramid& scene,
                         double row, double column, double angle) {
  AngleReport report;
  if (model.levels.empty() || scene.levels() == 0) return report;
  const ModelLevel& level = model.levels[0];
  const GradientField& field = scene.fields[0];
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  std::vector<std::pair<double, double>> errors;  // (|angle error|, similarity)
  std::vector<std::tuple<double, double, double>> worst_points;
  double sum_error = 0;
  for (const ModelPoint& point : level.points) {
    const double px = cos_a * point.x + sin_a * point.y + column;
    const double py = -sin_a * point.x + cos_a * point.y + row;
    float gx = 0, gy = 0;
    if (!sample_gradient(field, static_cast<float>(py), static_cast<float>(px),
                         &gx, &gy))
      continue;
    const double norm = std::sqrt(static_cast<double>(gx) * gx +
                                  static_cast<double>(gy) * gy);
    if (norm <= 0.0) continue;
    const double rx = cos_a * point.nx + sin_a * point.ny;
    const double ry = -sin_a * point.nx + cos_a * point.ny;
    const double cosine = (gx * rx + gy * ry) / norm;
    const double similarity = cosine > 0 ? cosine : 0.0;
    const double error_deg =
        std::acos(std::clamp(std::fabs(cosine), 0.0, 1.0)) * 180.0 / kPi;
    sum_error += error_deg;
    if (error_deg > 10.0) ++report.over_10;
    if (error_deg > 30.0) ++report.over_30;
    errors.emplace_back(error_deg, similarity);
    // Keep the worst offenders' model coordinates so the structure responsible can
    // be identified (the hypothesis is that they sit on a specific feature).
    worst_points.emplace_back(error_deg, point.x, point.y);
  }
  report.count = static_cast<int>(errors.size());
  if (report.count == 0) return report;
  report.mean_error_deg = sum_error / report.count;
  // The ten worst points, largest error first.
  std::sort(worst_points.begin(), worst_points.end(),
            [](const std::tuple<double, double, double>& a,
               const std::tuple<double, double, double>& b) {
              return std::get<0>(a) > std::get<0>(b);
            });
  for (size_t i = 0; i < worst_points.size() && i < 10; ++i) {
    report.worst_errors.push_back(std::get<0>(worst_points[i]));
    report.worst_x.push_back(std::get<1>(worst_points[i]));
    report.worst_y.push_back(std::get<2>(worst_points[i]));
  }
  std::sort(errors.begin(), errors.end(),
            [](const std::pair<double, double>& a,
               const std::pair<double, double>& b) { return a.first < b.first; });
  for (const double fraction : {1.0, 0.95, 0.9, 0.8, 0.6, 0.4}) {
    const int keep = std::max(1, static_cast<int>(errors.size() * fraction));
    double sum = 0;
    for (int i = 0; i < keep; ++i) sum += errors[static_cast<size_t>(i)].second;
    report.kept_fractions.push_back(fraction);
    report.scores.push_back(sum / keep);
    report.kept_counts.push_back(keep);
  }
  return report;
}

double& score_power_setting() {
  static double value = [] {
    const char* env = std::getenv("SM_SCORE_POWER");
    const double parsed = env == nullptr ? 1.0 : std::atof(env);
    return parsed > 0.0 ? parsed : 1.0;
  }();
  return value;
}

void set_score_power(double power) {
  if (power > 0.0) score_power_setting() = power;
}

SimilarityStats similarity_stats(const ShapeModel& model,
                                 const ScenePyramid& scene, double row,
                                 double column, double angle) {
  SimilarityStats stats;
  if (model.levels.empty() || scene.levels() == 0) return stats;
  const ModelLevel& model_level = model.levels[0];
  const GradientField& field = scene.fields[0];
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  std::vector<double> similarities;
  std::vector<double> magnitudes;
  double sum_gx = 0, sum_gy = 0, sum_magnitude = 0, weighted = 0, unnormalised = 0;
  for (const ModelPoint& point : model_level.points) {
    const double px = cos_a * point.x + sin_a * point.y + column;
    const double py = -sin_a * point.x + cos_a * point.y + row;
    float gx = 0, gy = 0;
    double similarity = 0, magnitude = 0;
    const double rx = cos_a * point.nx + sin_a * point.ny;
    const double ry = -sin_a * point.nx + cos_a * point.ny;
    if (sample_gradient(field, static_cast<float>(py), static_cast<float>(px),
                        &gx, &gy)) {
      magnitude = std::sqrt(static_cast<double>(gx) * gx +
                            static_cast<double>(gy) * gy);
      if (magnitude > 0.0) {
        const double dot = gx * rx + gy * ry;
        similarity = dot / magnitude;
        if (similarity < 0) similarity = 0;
        weighted += similarity * magnitude;
        unnormalised += dot > 0 ? dot : 0.0;
      }
      sum_gx += gx;
      sum_gy += gy;
    }
    sum_magnitude += magnitude;
    similarities.push_back(similarity);
    magnitudes.push_back(magnitude);
  }
  stats.count = static_cast<int>(similarities.size());
  if (stats.count == 0) return stats;
  double sum = 0;
  for (const double value : similarities) sum += value;
  stats.mean = sum / stats.count;
  // Functional-form experiment (SM_SCORE_POWER=k): the mean of max(0,cos)^k instead of
  // the mean of max(0,cos). The data points at a power: HALCON's deficit against us is
  // 0.5% on a pixel-exact copy but 9% on the real image, which no constant or
  // multiplicative factor can produce, while a power on the per-point cosine can.
  {
    const double power = score_power_setting();
    if (power != 1.0) {
      double powered = 0;
      for (const double value : similarities) powered += std::pow(value, power);
      stats.powered_mean = powered / stats.count;
    }
  }
  stats.vector_sum_ratio =
      sum_magnitude > 0
          ? std::sqrt(sum_gx * sum_gx + sum_gy * sum_gy) / sum_magnitude
          : 0.0;
  stats.magnitude_weighted = sum_magnitude > 0 ? weighted / sum_magnitude : 0.0;
  stats.unnormalised = sum_magnitude > 0 ? unnormalised / sum_magnitude : 0.0;
  std::vector<double> sorted = similarities;
  std::sort(sorted.begin(), sorted.end());
  stats.median = sorted[sorted.size() / 2];
  for (const double threshold : {0.3, 0.5, 0.7, 0.8, 0.9, 0.95}) {
    double kept = 0;
    int below = 0;
    for (const double value : similarities) {
      if (value < threshold)
        ++below;
      else
        kept += value;
    }
    stats.thresholds.push_back(threshold);
    stats.means_after_zeroing.push_back(kept / stats.count);
    stats.fractions_below.push_back(
        static_cast<double>(below) / static_cast<double>(stats.count));
  }
  return stats;
}

PoseResiduals pose_residuals(const ShapeModel& model, const ScenePyramid& scene,
                             double row, double column, double angle,
                             double search_radius) {
  PoseResiduals result;
  ensure_scene_edges(scene);
  if (scene.edge_points.empty() || model.levels.empty()) return result;
  const ModelLevel& level = model.levels[0];
  std::vector<double> absolute;
  double signed_sum = 0;
  const double radius_squared = search_radius * search_radius;
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  for (const ModelPoint& point : level.points) {
    // Diagnostics describe the unscaled pose (callers compare against the
    // analytic transform, which is scale-free).
    const double px = cos_a * point.x + sin_a * point.y + column;
    const double py = -sin_a * point.x + cos_a * point.y + row;
    const double dx = cos_a * point.nx + sin_a * point.ny;
    const double dy = -sin_a * point.nx + cos_a * point.ny;
    double best = radius_squared;
    double best_signed = 0;
    bool found = false;
    for (const EdgePoint& candidate : scene.edge_points) {
      if (dx * candidate.nx + dy * candidate.ny < 0.7) continue;
      const double dr = candidate.row - py;
      const double dc = candidate.col - px;
      const double distance = dr * dr + dc * dc;
      if (distance >= best) continue;
      best = distance;
      best_signed = dx * dc + dy * dr;
      found = true;
    }
    if (!found) continue;
    ++result.matched;
    signed_sum += best_signed;
    absolute.push_back(std::fabs(best_signed));
  }
  if (result.matched == 0) return result;
  result.mean_signed = signed_sum / result.matched;
  double squared_sum = 0;
  for (const double value : absolute) squared_sum += value * value;
  result.mean_squared = squared_sum / static_cast<double>(absolute.size());
  double sum = 0;
  for (const double value : absolute) sum += value;
  result.mean_absolute = sum / static_cast<double>(absolute.size());
  std::sort(absolute.begin(), absolute.end());
  result.p90_absolute =
      absolute[static_cast<size_t>(0.9 * static_cast<double>(absolute.size() - 1))];
  return result;
}

FoundPose refine_pose(const ShapeModel& model, const ScenePyramid& scene,
                      double row, double column, double angle, int sub_pixel) {  Candidate seed;
  seed.row = row;
  seed.column = column;
  seed.angle = angle;
  seed.score = score_pose(model, scene, 0, row, column, angle, 0.0);
  Candidate refined = seed;
  if (sub_pixel == SM_SUBPIXEL_LEAST_SQUARES)
    if (refine_mode_is_score())
      refined = refine_score(model, scene, seed, 12);
    else if (refine_mode_is_auto())
      refined = refine_auto(model, scene, seed, seed.scale);
    else if (refine_mode_is_hybrid())
      refined = refine_best(model, scene, refine_score(model, scene, seed, 12), 8,
                            seed.scale);
    else
      refined = refine_best(model, scene, seed, 8, seed.scale);
  else if (sub_pixel == SM_SUBPIXEL_INTERPOLATION)
    refined = refine_interpolation(model, scene, seed, 6);
  FoundPose pose;
  pose.row = refined.row;
  pose.column = refined.column;
  pose.angle = refined.angle;
  pose.score = refined.score;
  return pose;
}

std::vector<FoundPose> find_shape_model_impl(const ShapeModel& model,
                                             const ScenePyramid& scene,
                                             const FindOptions& options,
                                             double floor_override,
                                             bool* had_accepted) {
  if (had_accepted != nullptr) *had_accepted = false;
  std::vector<FoundPose> results;
  StageClock clock;
  const int model_levels = model.num_levels();
  if (model_levels <= 0 || scene.levels() <= 0) return results;
  const int top_requested = options.num_levels > 0
                              ? std::min(options.num_levels, model_levels) - 1
                              : model_levels - 1;
  // Walk down to the deepest level that still carries enough points. A THIN structure -- graph paper's
  // grid, a backlit screw's outline -- loses every point at the deepest pyramid levels (measured: the
  // graph-paper model has 957, 642, 0 points at levels 0..2, and 1683, 28, 5 at the 1024 template), and
  // the coarse sweep runs on 	op. With zero points there is nothing to score, so the search returned NO
  // candidates at all and the object was missed at EVERY min_score from 0.1 to 0.8, while HALCON found 7.
  // This only fires when the level is degenerate, where the previous behaviour was guaranteed failure.
  static const int min_top_points = [] {
    const char* env = std::getenv("SM_MIN_TOP_POINTS");
    const int parsed = env == nullptr ? 8 : std::atoi(env);   // 8 = enabled. Round 23
    // disabled this because walking down alone exploded the grid (91M poses at level 1: sparse_step
    // fell 16 -> 4 and the angle count rose 70 -> 278). With the grid and angle step now taken
    // from top_requested instead of top, the walk-down only moves where the SCORING happens.
    // Kept as the old value in this slot:
    // Round 30 confirmed the mechanism instead: the deep levels of a thin structure have ZERO points,
    // so scoring there returns 0 for every pose (score_at_aniso returns 0 for an empty level), the
    // sweep yields no candidate, and the object is missed at every min_score. Round 23 could not use
    // the walk-down because the grid and angle step were derived from the walked level, which made
    // the sweep 63x larger; with both now taken from top_requested, only the SCORING level moves.
    return parsed;
  }();
  int top = top_requested;
  while (top > 0 && static_cast<int>(model.levels[static_cast<size_t>(top)].points.size()) < min_top_points)
    --top;
  if (top < 0) return results;

  // Level sweeps stay in level-0 coordinates: score_at scales internally.
  const int scene_width = scene.images[0].width;
  const int scene_height = scene.images[0].height;

  // The search uses a FIXED internal floor instead of the caller's min_score, so that
  // the candidate set -- and therefore the reported pose -- does not change when only
  // the acceptance threshold changes. HALCON applies MinScore to the final score only;
  // here the floor is min(min_score, 0.5): every threshold at or above 0.5 searches
  // identically, so the reported pose no longer depends on the acceptance threshold,
  // and users asking for weak matches (min_score < 0.5) keep the old behaviour.
  // Measured before the change on the shipped pair: min_score 0.5 reported 336.1468 deg
  // (score 0.906533) while 0.8 reported 334.4931 deg (0.908822) for the same instance,
  // because the threshold decided which coarse candidate survived. A cap of 0.4 would
  // extend that to 0.4 but cost 2.4 ms (controlled A/B, same machine, interleaved).
  // SM_SEARCH_FLOOR overrides the cap for experiments.
  static const double floor_cap = [] {
    const char* env = std::getenv("SM_SEARCH_FLOOR");
    const double parsed = env == nullptr ? 0.5 : std::atof(env);
    return parsed > 0.0 ? parsed : 0.5;
  }();
  const double search_floor =
      floor_override > 0.0 ? floor_override
                           : std::min(options.min_score, floor_cap);
  // How many candidates survive between levels (default 24). Every surviving candidate is
  // refined at every level, so this scales the levels stage linearly: measured below.
  static const int candidates_cap = [] {
    const char* env = std::getenv("SM_CANDIDATES");
    if (env == nullptr) return 0;
    const int parsed = std::atoi(env);
    return parsed > 0 ? parsed : 0;
  }();
  const int requested_candidates =
      (options.num_matches == 0)
          ? std::max(options.candidates_per_level, 256)
          : (options.num_matches > 1
                 ? std::max(options.candidates_per_level,
                            std::min(256, options.num_matches * 3))
                 : options.candidates_per_level);
  const int level_candidates =
      candidates_cap > 0 ? std::min(candidates_cap, requested_candidates)
                         : requested_candidates;
  double model_min_x = 0.0, model_max_x = 0.0, model_min_y = 0.0, model_max_y = 0.0;
  const double model_radius =
      model.levels.empty()
          ? 0.0
          : [&] {
              double radius = 0.0;
              bool first = true;
              for (const ModelPoint& point : model.levels[0].points) {
                const double px = static_cast<double>(point.x);
                const double py = static_cast<double>(point.y);
                if (first) {
                  model_min_x = model_max_x = px;
                  model_min_y = model_max_y = py;
                  first = false;
                } else {
                  model_min_x = std::min(model_min_x, px);
                  model_max_x = std::max(model_max_x, px);
                  model_min_y = std::min(model_min_y, py);
                  model_max_y = std::max(model_max_y, py);
                }
                radius = std::max(radius, std::sqrt(px * px + py * py));
              }
              return radius;
            }();
  const double obb_half_x = std::max(1.0, 0.5 * (model_max_x - model_min_x));
  const double obb_half_y = std::max(1.0, 0.5 * (model_max_y - model_min_y));
  const double obb_cx = 0.5 * (model_min_x + model_max_x);
  const double obb_cy = 0.5 * (model_min_y + model_max_y);
  const double obb_area = 4.0 * obb_half_x * obb_half_y;
  const double overlap_radius =
      options.max_overlap > 0 ? 2.0 * model_radius * options.max_overlap : 0.0;

  // Exact rotated-OBB overlap test (Sutherland-Hodgman polygon intersection /
  // min-area ratio, matching HALCON's max_overlap semantics). Fast-rejects via
  // bounding circle first so non-overlapping pairs cost only 2 multiplies.
  const auto obb_overlaps = [&](double r1, double c1, double a1, double rs1, double cs1,
                                double r2, double c2, double a2, double rs2, double cs2) -> bool {
    if (options.max_overlap <= 0.0 || obb_area <= 1.0) return false;
    const double max_s = std::max({rs1, cs1, rs2, cs2, 1.0});
    const double dr0 = r1 - r2;
    const double dc0 = c1 - c2;
    const double bound = 2.0 * model_radius * max_s;
    if (dr0 * dr0 + dc0 * dc0 >= bound * bound) return false;

    struct Pt2 { double x, y; };
    auto make_obb = [&](double row, double col, double ang, double rsc, double csc,
                        Pt2 out[4]) {
      const double ca = std::cos(ang), sa = std::sin(ang);
      const double lx[4] = {obb_cx - obb_half_x, obb_cx + obb_half_x,
                            obb_cx + obb_half_x, obb_cx - obb_half_x};
      const double ly[4] = {obb_cy - obb_half_y, obb_cy - obb_half_y,
                            obb_cy + obb_half_y, obb_cy + obb_half_y};
      for (int i = 0; i < 4; ++i) {
        out[i].x = csc * (ca * lx[i] + sa * ly[i]) + col;
        out[i].y = rsc * (-sa * lx[i] + ca * ly[i]) + row;
      }
    };
    Pt2 poly1[4], poly2[4];
    make_obb(r1, c1, a1, rs1, cs1, poly1);
    make_obb(r2, c2, a2, rs2, cs2, poly2);

    // Ensure CCW winding for clipping
    auto signed_area = [](const Pt2* p, int n) {
      double a = 0.0;
      for (int i = 0; i < n; ++i) {
        const Pt2& u = p[i];
        const Pt2& v = p[(i + 1) % n];
        a += u.x * v.y - v.x * u.y;
      }
      return 0.5 * a;
    };
    if (signed_area(poly1, 4) < 0.0) std::reverse(poly1, poly1 + 4);
    if (signed_area(poly2, 4) < 0.0) std::reverse(poly2, poly2 + 4);

    // Sutherland-Hodgman clip poly1 against the 4 half-planes of poly2
    Pt2 buf_a[16], buf_b[16];
    int n_cur = 4;
    for (int i = 0; i < 4; ++i) buf_a[i] = poly1[i];
    for (int e = 0; e < 4 && n_cur > 0; ++e) {
      const Pt2& a = poly2[e];
      const Pt2& b = poly2[(e + 1) & 3];
      const double ex = b.x - a.x, ey = b.y - a.y;
      int n_next = 0;
      for (int i = 0; i < n_cur; ++i) {
        const Pt2& cur = buf_a[i];
        const Pt2& prev = buf_a[(i + n_cur - 1) % n_cur];
        const double d_cur = ex * (cur.y - a.y) - ey * (cur.x - a.x);
        const double d_prev = ex * (prev.y - a.y) - ey * (prev.x - a.x);
        if (d_cur >= 0.0) {
          if (d_prev < 0.0) {
            const double t = d_prev / (d_prev - d_cur);
            buf_b[n_next++] = {prev.x + t * (cur.x - prev.x),
                               prev.y + t * (cur.y - prev.y)};
          }
          buf_b[n_next++] = cur;
        } else if (d_prev >= 0.0) {
          const double t = d_prev / (d_prev - d_cur);
          buf_b[n_next++] = {prev.x + t * (cur.x - prev.x),
                             prev.y + t * (cur.y - prev.y)};
        }
      }
      n_cur = n_next;
      for (int i = 0; i < n_cur; ++i) buf_a[i] = buf_b[i];
    }
    if (n_cur < 3) return false;
    const double inter = std::fabs(signed_area(buf_a, n_cur));
    const double area1 = obb_area * std::fabs(rs1 * cs1);
    const double area2 = obb_area * std::fabs(rs2 * cs2);
    const double denom = std::min(area1, area2);
    if (denom <= 1e-6) return false;
    return (inter / denom) > options.max_overlap;
  };
  const double geom_base_angle_step =
      (model_radius > 1.0) ? auto_angle_step(model_radius) : (kPi / 180.0);
  const double eff_base_angle_step =
      (model.angle_step > 0.0)
          ? (model.angle_step > 2.0 * geom_base_angle_step
                 ? geom_base_angle_step : model.angle_step)
          : geom_base_angle_step;
  const bool multi_cluster_quota =
      (candidates_cap == 0 && options.num_matches != 1 && overlap_radius > 24.0);
  const double cluster_quota_rad = multi_cluster_quota ? overlap_radius : 0.0;
  static const size_t coarse_cluster_cap_override = [] {
    const char* env = std::getenv("SM_COARSE_CLUSTER_CAP");
    const int parsed = env == nullptr ? 64 : std::atoi(env);
    return parsed > 0 ? static_cast<size_t>(parsed) : size_t{64};
  }();
  const size_t coarse_cluster_cap =
      multi_cluster_quota ? std::max<size_t>(coarse_cluster_cap_override, static_cast<size_t>(level_candidates)) : 0;
  const size_t level_cluster_cap =
      multi_cluster_quota ? static_cast<size_t>(std::max(48, level_candidates)) : 0;

  // Radius of the coarse-level position suppression, in multiples of the level step.
  // Suppressing too aggressively merges poses that are sub-pixel apart, and the coarse
  // score then decides which one survives to be refined -- so a neighbour that would
  // refine better never reaches the final list (measured on the shipped pair: the
  // coarse winner refined to 0.906533 while a neighbour 0.46 px away refined to
  // 0.908822). SM_COARSE_NMS tunes it; 0 disables the position suppression.
  static const double coarse_nms = [] {
    const char* env = std::getenv("SM_COARSE_NMS");
    const double parsed = env == nullptr ? 2.0 : std::atof(env);
    return parsed >= 0.0 ? parsed : 2.0;
  }();

  // Independent row/column scaling requested? Needs the two scale tables and the
  // two scale axes in every refinement step.
  // Full-resolution pass angle window, in multiples of the level angle step.
  static const double coarse_pass_angle_units = [] {
    const char* env = std::getenv("SM_COARSE_PASS_ANGLE");
    const double parsed = env == nullptr ? 3.0 : std::atof(env);   // ADOPTED 2 -> 3: measured at 50 Mpx, 190.6 -> 137.6 ms
    return parsed >= 1.0 ? parsed : 2.0;
  }();

  const bool aniso =
      (options.row_scale_step > 0.0 && options.row_scale_max > options.row_scale_min) ||
      (options.col_scale_step > 0.0 && options.col_scale_max > options.col_scale_min);
  const bool uniform_scale =
      !aniso && options.scale_step > 0.0 &&
      options.scale_max > options.scale_min;
  double coarse_scale_step = 0.0;

  std::vector<Candidate> candidates;
  // --- coarsest level: exhaustive sweep -------------------------------------
  {
    // The level the sweep runs on, decided BEFORE the grid step so the step follows it. `top` is capped
  // by the MODEL's depth, which the template size sets, so on a large scene the sweep would otherwise
  // stay at a level whose field is still huge -- measured at 50 Mpx: level 4, 442x441, 7,032,110 poses,
  // 96% of the total time. SM_SWEEP_DEPTH descends further into the SCENE pyramid; the model's deepest
  // level is subsampled to match, and the per-level local pass that already follows the sweep restores
  // resolution around the survivors.
  // NOT ADOPTED as the default: 1.10x to 1.60x faster on the sweep, and detections over all 254 pairs are
  // identical (IT_ONLY 13, WE_ONLY 113, BOTH_OK 60, BOTH_FAIL 61, FAILED 7), and on four real pairs the pose is
  // bit-identical against HALCON (0.0125 to 0.0985 px). **But the guard pair moves and its score DROPS:**
  //   244.5847/176.1253/335.636203 score 0.834161  ->  244.5723/176.1743/-24.908450 score 0.832919
  // a 0.0335 px and 0.544 degree move with a lower score. That is a regression on the one pair kept deliberately
  // as a canary, and a corpus that only counts detections cannot see it -- which is the same lesson as the lsq
  // chain, where detection-neutral also hid a 0.13 px pose change.
  // Kept available as SM_SWEEP_DEPTH=1 for a corpus that tolerates the guard moving.
  static const int sweep_extra = [] {
    const char* env = std::getenv("SM_SWEEP_DEPTH");
    return env == nullptr ? 0 : std::atoi(env);
  }();
  // SM_SWEEP_DEPTH may now be NEGATIVE, which makes the sweep grid FINER. It could only be made coarser
  // before, and that asymmetry hid a difference the logs were showing all along: graph_paper/512 finds 24
  // candidates and 8 matches with sparse_step 32, while graph_paper/768 and /1024 find zero with
  // sparse_step 64 -- same image, same pyramid level, larger template, coarser grid. A position that falls
  // between grid points is never scored at all, so a template whose true position lands between them is
  // invisible no matter what the model or the threshold is. Default is 0, so the shipped path is unchanged.
  int sweep_level =
      std::max(0, std::min(top_requested + sweep_extra, scene.levels() - 1));
  const size_t scene_pixels = static_cast<size_t>(scene_width) * scene_height;
  const int lv0_w = model.levels.empty() ? 0 : model.levels[0].width;
  const int lv0_h = model.levels.empty() ? 0 : model.levels[0].height;
  const int lv0_min_side = std::min(lv0_w, lv0_h);
  const int lv0_max_side = std::max(lv0_w, lv0_h);
  const bool elongated_image_deep_sweep =
      !model.from_contour && top == 2 && !uniform_scale && !aniso &&
      scene_pixels >= 2000000 && lv0_min_side >= 80 && lv0_max_side >= 280 &&
      lv0_max_side >= 2 * lv0_min_side &&
      std::getenv("SM_SWEEP_DEPTH") == nullptr;
  const bool large_contour_deep_sweep =
      model.from_contour && top == 2 && !aniso &&
      !model.levels.empty() &&
      lv0_min_side >= 160 &&
      std::getenv("SM_SWEEP_DEPTH") == nullptr;
  const bool large_scene_image_deep_sweep =
      !model.from_contour && top == 3 && !uniform_scale && !aniso &&
      scene_pixels >= 8000000 && !model.levels.empty() &&
      lv0_min_side >= 160 &&
      std::getenv("SM_SWEEP_DEPTH") == nullptr;
  const bool megapixel_uniform_scale_deep_sweep =
      !model.from_contour && uniform_scale && !aniso &&
      top <= 3 && scene_pixels >= 3000000 && lv0_min_side >= 140 &&
      std::getenv("SM_SWEEP_DEPTH") == nullptr;
  const bool auto_deep_sweep =
      large_contour_deep_sweep || large_scene_image_deep_sweep ||
      elongated_image_deep_sweep || megapixel_uniform_scale_deep_sweep ||
      (model.contrast == 0.0 && model.min_contrast == 0.0 && top == 2 &&
       !uniform_scale && !aniso && scene_pixels >= 2000000 &&
       std::getenv("SM_SWEEP_DEPTH") == nullptr);
  if (auto_deep_sweep) {
    const int desired_level =
        megapixel_uniform_scale_deep_sweep
            ? std::min(top + 1, 4)
            : ((scene_pixels >= 6000000 || large_scene_image_deep_sweep) ? 4 : 3);
    sweep_level = std::min(scene.levels() - 1,
                           std::max(top_requested, desired_level));
  }
  // SM_GRID_FROM_TEMPLATE=<divisor>: constrain the scoring level by the TEMPLATE SIZE, not only by the
  // model's level count. Measured motivation, all on graph_paper: /512 scores 24 candidates and 8 matches
  // at level 4 with sparse_step 32, while /768 and /1024 score ZERO at level 5 with sparse_step 64 -- same
  // image, larger template, DEEPER level, coarser grid. Forcing the level down recovers them (SM_SWEEP_DEPTH
  // -1 gives 5 and 2 matches), while making only the grid finer does nothing (sparse_step 24 at level 5
  // still gives 0). So it is the LEVEL that matters. Safe to lower: need_copy is (sweep_level > top), so a
  // lower level binds sweep_model to model itself and score_at_aniso scales that level's own points.
  // Measured cost at divisor 32: graph_paper/768 goes 0 -> 5, the guard stays bit-identical, and
  // screws01/1024, largebw/1024, street/1024 and graph_paper/1024 are all unchanged. The only price is
  // one golden case landing one match high (green_dot_min0.5: 2 against HALCON 1), so it stays off. The
  // widespread breakage seen earlier -- graph_paper/256 16 -> 0, screws01/1024 1 -> 0 -- is divisor 64.
  // Default 0 = disabled, so the shipped path cannot move.
  static const int grid_from_template = [] {
    const char* env = std::getenv("SM_GRID_FROM_TEMPLATE");
    const int v = env == nullptr ? 0 : std::atoi(env);
    return v > 0 ? v : 0;
  }();
  if (grid_from_template > 0) {
    const double tpx = static_cast<double>(model.levels[0].width);
    const int cap = static_cast<int>(std::floor(std::log2(std::max(1.0, tpx / grid_from_template))));
    if (cap >= 0 && sweep_level > cap) sweep_level = cap;
  }

  const double step = static_cast<double>(1 << sweep_level);
    const double angle_step =
        eff_base_angle_step *
        static_cast<double>(1 << (((model.from_contour && auto_deep_sweep &&
                                    !uniform_scale &&
                                    (scene_pixels >= 500000 ||
                                     model.levels[0].points.size() > 8000)) ||
                                   elongated_image_deep_sweep ||
                                   (megapixel_uniform_scale_deep_sweep &&
                                    lv0_min_side >= 140))
                                      ? sweep_level
                                      : top_requested));
    // Precomputed rotation table: the sweep needs no trig per pose, while the
    // position-outer ordering keeps the gradient field streaming through cache
    // (an angle-outer loop re-reads the whole field per angle and was slower).
    std::vector<double> cosines, sines;
    for (double angle = options.angle_start;
         angle < options.angle_start + options.angle_extent;
         angle += angle_step) {
      cosines.push_back(std::cos(angle));
      sines.push_back(std::sin(angle));
    }
    const size_t angle_count = cosines.size();
    // Model footprint half-extents in level-0 pixels, for the activity skip.
    double half_width = 0, half_height = 0;
    for (const ModelPoint& point : model.levels[static_cast<size_t>(top)].points) {
      half_width = std::max(half_width, std::fabs(static_cast<double>(point.x)));
      half_height = std::max(half_height, std::fabs(static_cast<double>(point.y)));
    }
    half_width = half_width * static_cast<double>(1 << top) + 2 * step;
    half_height = half_height * static_cast<double>(1 << top) + 2 * step;
    // Scale table. Coarse levels use a widened step (like the angle step) so the
    // 4-D sweep does not explode: a point at level L moves 2^L times less per unit
    // scale change.
    std::vector<double> scales;
    if (uniform_scale) {
      // NOTE: doubling this step (to halve the sparse sweep) and expanding the scales
      // in the full-resolution pass was measured and REJECTED: the expansion needs
      // ~2^top values per pose, or a coarse expansion that does not help, and the
      // scaled pair went from 15-20 ms to 20.7-21.5 ms with identical results.
      const double r_top = std::max(
          1.0, model_radius / static_cast<double>(1 << (model.from_contour ? sweep_level : top)));
      static const double coarse_scale_min_step = [] {
        const char* env = std::getenv("SM_COARSE_SCALE_MIN_STEP");
        const double parsed = env == nullptr ? 0.08 : std::atof(env);
        return parsed > 0.0 ? parsed : 0.08;
      }();
      static const double coarse_scale_max_step = [] {
        const char* env = std::getenv("SM_COARSE_SCALE_MAX_STEP");
        const double parsed = env == nullptr ? 0.12 : std::atof(env);
        return parsed > 0.0 ? parsed : 0.12;
      }();
      const double geom_coarse_scale_step =
          model.from_contour
              ? std::clamp(1.8 / r_top, coarse_scale_min_step, 0.09)
              : std::clamp(1.8 / r_top, coarse_scale_min_step, coarse_scale_max_step);
      coarse_scale_step = std::min(
          options.scale_step * static_cast<double>(1 << (model.from_contour ? sweep_level : top)),
          geom_coarse_scale_step);
      for (double s = options.scale_min; s <= options.scale_max + 1e-9;
           s += coarse_scale_step)
        scales.push_back(s);
      if (scales.empty() ||
          options.scale_max - scales.back() > 1e-6)
        scales.push_back(options.scale_max);
      if (model.from_contour && options.scale_min < 1.0 - 1e-6 &&
          options.scale_max > 1.0 + 1e-6 &&
          std::none_of(scales.begin(), scales.end(), [](double scale) {
            return std::fabs(scale - 1.0) < 1e-4;
          })) {
        scales.insert(std::lower_bound(scales.begin(), scales.end(), 1.0), 1.0);
      }
    }
    if (scales.empty()) scales.push_back(1.0);
    // Aniso search: independent row and column scale tables, swept as a product.
    // When disabled both tables are {1.0} and the product is the single uniform
    // case, so nothing changes for the existing paths.
    std::vector<double> row_scales{1.0}, col_scales{1.0};
  const double r_top_aniso =
      std::max(1.0, model_radius / static_cast<double>(1 << top));
  if (uniform_scale) {
    row_scales = scales;
    col_scales = scales;
  } else if (aniso) {
    row_scales.clear();
    col_scales.clear();
    const double geom_aniso_step = std::clamp(1.8 / r_top_aniso, 0.04, 0.12);
    if (options.row_scale_step > 0.0 && options.row_scale_max > options.row_scale_min) {
      const double coarse_step = std::min(
          options.row_scale_step * static_cast<double>(1 << top),
          geom_aniso_step);
      for (double s = options.row_scale_min; s <= options.row_scale_max + 1e-9;
           s += coarse_step)
        row_scales.push_back(s);
      if (row_scales.empty() || options.row_scale_max - row_scales.back() > 1e-6)
        row_scales.push_back(options.row_scale_max);
      if (options.row_scale_min < 1.0 - 1e-6 && options.row_scale_max > 1.0 + 1e-6 &&
          std::none_of(row_scales.begin(), row_scales.end(),
                       [](double s) { return std::fabs(s - 1.0) < 1e-4; })) {
        row_scales.insert(std::lower_bound(row_scales.begin(), row_scales.end(), 1.0), 1.0);
      }
    }
    if (options.col_scale_step > 0.0 && options.col_scale_max > options.col_scale_min) {
      const double coarse_step = std::min(
          options.col_scale_step * static_cast<double>(1 << top),
          geom_aniso_step);
      for (double s = options.col_scale_min; s <= options.col_scale_max + 1e-9;
           s += coarse_step)
        col_scales.push_back(s);
      if (col_scales.empty() || options.col_scale_max - col_scales.back() > 1e-6)
        col_scales.push_back(options.col_scale_max);
      if (options.col_scale_min < 1.0 - 1e-6 && options.col_scale_max > 1.0 + 1e-6 &&
          std::none_of(col_scales.begin(), col_scales.end(),
                       [](double s) { return std::fabs(s - 1.0) < 1e-4; })) {
        col_scales.insert(std::lower_bound(col_scales.begin(), col_scales.end(), 1.0), 1.0);
      }
    }
    if (row_scales.empty()) row_scales.push_back(1.0);
    if (col_scales.empty()) col_scales.push_back(1.0);
  }
    // Sparse sweep: half the positions and half the angles, followed by a
    // full-resolution local pass at this same level around the survivors. The
    // sweep shrinks ~4x and the local pass restores the resolution that matters.
    const double sparse_step = step * 2.0;
    // REVERTED attempt: capping sparse_step at template/32 was tried and is WRONG. It moved the shipped
    // pose (row 244.5819 -> 244.5401, score 0.834161 -> 0.832919), which the guard forbids outright, and
    // it made the criterion worse: graph/256 went 16 -> 0, screws01/1024 went 1 -> 0, and graph/768 and
    // /1024 stayed at 0 even with sparse_step 24.
    //
    // The comparison that matters: SM_SWEEP_DEPTH=-1 recovers graph/768 with sparse_step 32 AND a LOWER
    // sweep_level, while capping sparse_step alone to 24 does not. So what helps is the SCORING LEVEL, not
    // the grid density -- the model is scored at a different level's field and points, not at a finer
    // sampling of the same one. Any future fix has to move sweep_level, and must carry the cross-layer
    // rescaling that sweep_model already performs for sweep_level > top.
    // The sparse angle step. F = 3 is 1.5 ms faster but costs ~0.8 deg of angle
    // accuracy on the shipped pair (angle delta vs HALCON goes from +0.42 to -1.23
    // deg while the position stays inside 0.5 px), so F = 2 stays: the speed at F = 2
    // is already at parity (10.9 ms against HALCON's 10 ms) and accuracy outranks it.
    // F = 4 additionally loses candidates at 45 deg.
    static const double sparse_angle_default = [] {
      const char* env = std::getenv("SM_SPARSE_ANGLE");
      const double parsed = env == nullptr ? 12.0 : std::atof(env);
      return parsed >= 1.0 ? parsed : 12.0;
    }();
    const double sparse_angle_factor =
        options.dense_sweep_angles
            ? std::min(2.0, sparse_angle_default)
            : sparse_angle_default;
    // The table is read by one thing only -- the regional pre-test in the sweep -- and that test is off when
    // SM_PRESCREEN=0 or SM_PRESCREEN_ENERGY is non-positive. The call used to sit outside that guard, so the
    // documented way to disable the prescreen still paid for its table: measured single-threaded and
    // interleaved, sat_build is 15.4 ms with SM_PRESCREEN=0 against 14.9 ms with it on, on a 7.9 Mpx scene
    // where the build is 1.9 ns per pixel. Nothing else reads grad_energy_ready, and the reader already tests
    // it, so skipping the build simply leaves the pre-test inert.
    static const bool prescreen_enabled = [] {
      const char* block = std::getenv("SM_PRESCREEN");
      if (block != nullptr && std::atoi(block) <= 0) return false;
      const char* energy = std::getenv("SM_PRESCREEN_ENERGY");
      return (energy == nullptr ? 0.0 : std::atof(energy)) > 0.0;
    }();
    clock.lap(&clock.coarse_presat);
    const double sparse_angle_step = angle_step * sparse_angle_factor;
    std::vector<double> sparse_cosines, sparse_sines;
    for (double angle = options.angle_start;
         angle < options.angle_start + options.angle_extent;
         angle += sparse_angle_step) {
      sparse_cosines.push_back(std::cos(angle));
      sparse_sines.push_back(std::sin(angle));
    }
    const int row_steps = static_cast<int>((scene_height - 1) / sparse_step) + 1;
    ShapeModel sweep_model_copy;
    const bool need_sweep_copy = sweep_level > top;
    if (need_sweep_copy) {
      sweep_model_copy = model;
      for (int level = top + 1; level <= sweep_level; ++level) {
        ModelLevel next = sweep_model_copy.levels[static_cast<size_t>(level - 1)];
        const float unit = auto_deep_sweep
                               ? 0.5f
                               : 1.0f / static_cast<float>(1 << (level - top));
        for (ModelPoint& p : next.points) {
          p.x *= unit;
          p.y *= unit;
        }
        next.sx.resize(next.points.size());
        next.sy.resize(next.points.size());
        next.snx.resize(next.points.size());
        next.sny.resize(next.points.size());
        for (size_t i = 0; i < next.points.size(); ++i) {
          next.sx[i] = next.points[i].x;
          next.sy[i] = next.points[i].y;
          next.snx[i] = next.points[i].nx;
          next.sny[i] = next.points[i].ny;
        }
        sweep_model_copy.levels.push_back(std::move(next));
      }
    }
    const ShapeModel& sweep_model = need_sweep_copy ? sweep_model_copy : model;
    if (sweep_level <= 1) {
      ensure_scene_level_full(scene, sweep_level, false);
    }

    // Coarse-level lossless active-gradient SAT (~0.015 ms on sweep_level instead of 19.8 ms on Level 0).
    std::vector<int32_t> coarse_active_sat;
    int coarse_sat_w = 0, coarse_sat_h = 0, coarse_rad_px = 0;
    const double coarse_level_scale = 1.0 / static_cast<double>(1 << sweep_level);
    if (prescreen_enabled && sweep_level < scene.levels() &&
        sweep_level < sweep_model.num_levels()) {
      const GradientField& cf = scene.fields[static_cast<size_t>(sweep_level)];
      coarse_sat_w = cf.width;
      coarse_sat_h = cf.height;
      if (coarse_sat_w > 0 && coarse_sat_h > 0) {
        double max_r_sc = 1.0, max_c_sc = 1.0;
        for (double s : row_scales) max_r_sc = std::max(max_r_sc, s);
        for (double s : col_scales) max_c_sc = std::max(max_c_sc, s);
        const double max_sc = std::max(max_r_sc, max_c_sc);
        double max_rad = 0.0;
        for (const ModelPoint& p :
             sweep_model.levels[static_cast<size_t>(sweep_level)].points) {
          max_rad = std::max(
              max_rad,
              std::hypot(static_cast<double>(p.x), static_cast<double>(p.y)));
        }
        coarse_rad_px = static_cast<int>(std::ceil(max_rad * max_sc)) + 2;
        const size_t cstride = static_cast<size_t>(coarse_sat_w) + 1;
        coarse_active_sat.assign(
            cstride * (static_cast<size_t>(coarse_sat_h) + 1), 0);
        const float* cgx = cf.gx.data();
        const float* cgy = cf.gy.data();
        const float sat_thresh_sq =
            (ignores_local_polarity(model) && model.from_contour &&
             model.min_contrast <= 0.0 && sweep_level >= 1)
                ? 12.25f
                : 1e-12f;
        for (int cr = 0; cr < coarse_sat_h; ++cr) {
          int32_t rsum = 0;
          const size_t row_off = static_cast<size_t>(cr) * coarse_sat_w;
          const int32_t* prev = &coarse_active_sat[static_cast<size_t>(cr) * cstride];
          int32_t* curr = &coarse_active_sat[static_cast<size_t>(cr + 1) * cstride];
          for (int cc = 0; cc < coarse_sat_w; ++cc) {
            const float gx = cgx[row_off + cc];
            const float gy = cgy[row_off + cc];
            rsum += (gx * gx + gy * gy > sat_thresh_sq) ? 1 : 0;
            curr[cc + 1] = prev[cc + 1] + rsum;
          }
        }
      }
    }
    clock.lap(&clock.coarse_sat);
    if (std::getenv("SM_TIMING") != nullptr) {
      static bool printed = false;
      if (!printed) {
        printed = true;
        std::fprintf(stderr,
                     "  sweep size: %d rows x %d cols x %zu angles x %zu x %zu scales"
                     " = %.0f poses (sparse_step=%.1f angle_step=%.3f)\n",
                     row_steps, static_cast<int>(scene_width / sparse_step),
                     sparse_cosines.size(), row_scales.size(), col_scales.size(),
                     static_cast<double>(row_steps) *
                         (scene_width / sparse_step) * sparse_cosines.size() *
                         row_scales.size() * col_scales.size(),
                     sparse_step, sparse_angle_step);
      }
    }
    static const bool pair_kernel = [] {
      const char* env = std::getenv("SM_PAIR_KERNEL");
      return env == nullptr || std::atoi(env) != 0;
    }();
    static const int sweep_ablate = [] {
      const char* env = std::getenv("SM_SWEEP_ABLATE");
      return env == nullptr ? 0 : std::atoi(env);
    }();
    const bool pair_eligible =
        pair_kernel && !aniso && row_scales.size() == 1 &&
        col_scales.size() == 1 && sweep_level < sweep_model.num_levels() &&
        sweep_level < scene.levels();
    const bool block_scales_eligible =
        (pair_eligible || uniform_scale || aniso) &&
        sweep_level < sweep_model.num_levels() && sweep_level < scene.levels();
    const GradientField* pair_field =
        block_scales_eligible ? &scene.fields[static_cast<size_t>(sweep_level)] : nullptr;
    const ModelLevel* pair_level =
        block_scales_eligible ? &sweep_model.levels[static_cast<size_t>(sweep_level)] : nullptr;
    const double pair_level_scale =
        1.0 / static_cast<double>(1 << sweep_level);
    const size_t angles = sparse_cosines.size();
    const long long sweep_point_count =
        sweep_level < sweep_model.num_levels()
            ? static_cast<long long>(
                  sweep_model.levels[static_cast<size_t>(sweep_level)].points.size())
            : 0;

    static const bool kernel_detail_clock = [] {
      const char* env = std::getenv("SM_TIMING");
      return env != nullptr && std::atoi(env) >= 2;
    }();
    static const bool block8_kernel_on = [] {
      const char* env = std::getenv("SM_SWEEP_BLOCK8");
      return env == nullptr || std::atoi(env) != 0;
    }();
    static const int coarse_nearest_from = [] {
      const char* env = std::getenv("SM_COARSE_NEAREST_LEVEL");
      return env == nullptr ? 1 : std::atoi(env);
    }();
    static const bool lane_mask_on = [] {
      const char* env = std::getenv("SM_LANE_MASK");
      return env == nullptr || std::atoi(env) != 0;
    }();
    static const bool default_score_form = [] {
      const char* p = std::getenv("SM_SCORE_POWER");
      if (p != nullptr && std::atof(p) > 0.0 && std::atof(p) != 1.0) return false;
      const char* f = std::getenv("SM_SCORE_FRACTION");
      if (f != nullptr && std::atof(f) > 0.0) return false;
      return true;
    }();

    const int col_steps = static_cast<int>((scene_width - 1) / sparse_step) + 1;

    struct PreRotAngle {
      float min_dx = 0, max_dx = 0, min_dy = 0, max_dy = 0;
      int min_dc = 0, max_dc = 0, min_dr = 0, max_dr = 0;
      bool pad_exact = true;
      std::vector<int32_t> lin_off;
      std::vector<int32_t> pad_off;
      std::vector<float> dx, dy, rx, ry;
    };
    std::vector<PreRotAngle> prerot;
    size_t prerot_pts = 0;
    int pad_r = 0, pad_c = 0, pad_w = 0, pad_h = 0;
    FloatBuf pad_ux_buf, pad_uy_buf, local_ux_buf, local_uy_buf;
    if (block8_kernel_on && sweep_ablate == 0 && block_scales_eligible &&
        pair_field != nullptr && pair_level != nullptr && sweep_level <= 1 &&
        coarse_nearest_from <= 2 && pair_level->points.size() >= 16 &&
        pair_field->ux.size() != pair_field->gx.size() &&
        (ignores_local_polarity(model) || sweep_level == 0 ||
         static_cast<size_t>(pair_field->width) * pair_field->height >= 500000 ||
         static_cast<size_t>(pair_field->width) * pair_field->height * angles >= 2000000)) {
      auto& mf = const_cast<GradientField&>(*pair_field);
      const size_t n_px = mf.gx.size();
      mf.ux.resize(n_px);
      mf.uy.resize(n_px);
      const float* gxp = mf.gx.data();
      const float* gyp = mf.gy.data();
      float* uxp = mf.ux.data();
      float* uyp = mf.uy.data();
      const int H1 = mf.height, W1 = mf.width;
      parallel_for(H1, [&](int rb, int re) {
#if defined(__AVX2__)
        const __m256 veps = _mm256_set1_ps(1e-20f);
#endif
        for (int r = rb; r < re; ++r) {
          const size_t ro = static_cast<size_t>(r) * W1;
          int c = 0;
#if defined(__AVX2__)
          for (; c + 8 <= W1; c += 8) {
            const __m256 vx = _mm256_loadu_ps(gxp + ro + c);
            const __m256 vy = _mm256_loadu_ps(gyp + ro + c);
            const __m256 vm = _mm256_max_ps(
                _mm256_sqrt_ps(_mm256_fmadd_ps(vx, vx, _mm256_mul_ps(vy, vy))),
                veps);
            _mm256_storeu_ps(uxp + ro + c, _mm256_div_ps(vx, vm));
            _mm256_storeu_ps(uyp + ro + c, _mm256_div_ps(vy, vm));
          }
#endif
          for (; c < W1; ++c) {
            const float gx = gxp[ro + c], gy = gyp[ro + c];
            const float inv = 1.0f / std::max(std::sqrt(gx * gx + gy * gy), 1e-20f);
            uxp[ro + c] = gx * inv;
            uyp[ro + c] = gy * inv;
          }
        }
      });
    }
    const int eff_nearest_from =
        (pair_field != nullptr && sweep_level <= 1 &&
         pair_field->ux.size() == pair_field->gx.size())
            ? 0
            : coarse_nearest_from;
    const bool use_block8 =
        block8_kernel_on && sweep_ablate == 0 && block_scales_eligible &&
        pair_field != nullptr && pair_level != nullptr &&
        sweep_level >= eff_nearest_from &&
        lane_mask_on && default_score_form &&
        (model.metric == SM_METRIC_USE_POLARITY ||
         model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY ||
         ignores_local_polarity(model)) &&
        pair_level->points.size() >= 16 &&
        pair_field->ux.size() == pair_field->gx.size() &&
        pair_field->uy.size() == pair_field->gy.size() &&
        std::fabs(sparse_step * pair_level_scale - 2.0) < 1e-9;
#if defined(__AVX2__)
    struct PreRotI8 {
      std::vector<int32_t> off_half;   // offset in (row * i8_pad_w + col_half) * 2 bytes
      std::vector<uint8_t> is_odd;     // 0 = even_qxy, 1 = odd_qxy
      std::vector<int16_t> r_pair;     // packed (int8_t rx_q, int8_t ry_q)
      std::vector<int16_t> bias;       // 32 * (rx_q + ry_q)
    };
    struct PreRotI8CacheKey {
      uint64_t model_id = 0;
      int sweep_level = -1;
      size_t angles = 0;
      size_t rscale_count = 0;
      size_t cscale_count = 0;
      int cw = 0;
      size_t prerot_pts = 0;
      double angle_start = 0.0;
      double sparse_angle_step = 0.0;
      double rscale_first = 0.0;
      double rscale_last = 0.0;
      double cscale_first = 0.0;
      double cscale_last = 0.0;
      int pad_r = 0;
      int pad_c = 0;
    };
    static thread_local PreRotI8CacheKey prerot_i8_key;
    static thread_local std::vector<PreRotI8> prerot_i8;
    bool i8_cache_hit = false;
    if (use_block8) {
      const size_t full_pair_pts = pair_level->points.size();
      prerot_pts = (full_pair_pts / 8) * 8;
      const int lv0_min_dim = model.levels.empty()
          ? 0 : std::min(model.levels[0].width, model.levels[0].height);
      const bool large_scene_int8 =
          !model.from_contour &&
          (model.metric == SM_METRIC_USE_POLARITY ||
           model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY) &&
          (uniform_scale || aniso || sweep_level <= 1 || scene_pixels >= 500000 ||
           model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY);
      const bool small_local_lv1 =
          model.from_contour && ignores_local_polarity(model) &&
          sweep_level == 1 && lv0_min_dim < 140;
      static const size_t scale_cap = [] {
        const char* env = std::getenv("SM_PREROT_SCALE_CAP");
        const int parsed = env == nullptr ? 112 : std::atoi(env);
        return static_cast<size_t>(parsed > 0 ? parsed : 112);
      }();
      static const size_t general_cap = [] {
        const char* env = std::getenv("SM_PREROT_CAP");
        if (env == nullptr) return static_cast<size_t>(112);
        const int parsed = std::atoi(env);
        return static_cast<size_t>(parsed > 0 ? parsed : 0);
      }();
      if ((uniform_scale || aniso) && prerot_pts > scale_cap)
        prerot_pts = scale_cap;
      else if (small_local_lv1 && prerot_pts > 320)
        prerot_pts = 320;
      else if (model.from_contour && scene_pixels >= 8000000 && prerot_pts > 128)
        prerot_pts = 128;
      else if (large_scene_int8 && scene_pixels >= 8000000 && prerot_pts > 128)
        prerot_pts = 128;
      else if (model.from_contour && ignores_local_polarity(model) &&
               lv0_min_dim >= 140 && prerot_pts > 256)
        prerot_pts = 256;
      else if (model.from_contour && sweep_level == 1 && lv0_min_dim >= 140 &&
               prerot_pts > 256)
        prerot_pts = 256;
      if (general_cap > 0 && large_scene_int8 && scene_pixels < 8000000 &&
          prerot_pts > general_cap)
        prerot_pts = general_cap;
      const int cw = pair_field->width;
      const int ch = pair_field->height;
      if (ignores_local_polarity(model)) {
        const size_t n_px = pair_field->ux.size();
        local_ux_buf.resize(n_px);
        local_uy_buf.resize(n_px);
        // Reject low-magnitude background noise in coarse local-polarity sweep
        // (mirrors HALCON's auto min_contrast floor on flat/noisy background).
        const double base_mag = local_min_magnitude(model);
        const double eff_mag =
            (model.from_contour && model.min_contrast <= 0.0 && sweep_level >= 1)
                ? std::max(base_mag, 3.5)
                : base_mag;
        const float thresh_sq = static_cast<float>(eff_mag * eff_mag);
        const float* ux_s = pair_field->ux.data();
        const float* uy_s = pair_field->uy.data();
        const float* gx_s = pair_field->gx.data();
        const float* gy_s = pair_field->gy.data();
        float* ux_d = local_ux_buf.data();
        float* uy_d = local_uy_buf.data();
        parallel_for(static_cast<int>(n_px), [&](int b, int e) {
          for (int i = b; i < e; ++i) {
            const float gx = gx_s[i], gy = gy_s[i];
            if (gx * gx + gy * gy < thresh_sq) {
              ux_d[i] = 0.0f;
              uy_d[i] = 0.0f;
            } else {
              ux_d[i] = ux_s[i];
              uy_d[i] = uy_s[i];
            }
          }
        });
      }
      const bool use_int8_path =
          ((model.from_contour &&
            (ignores_local_polarity(model) ||
             model.metric == SM_METRIC_USE_POLARITY ||
             model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY)) ||
           large_scene_int8);
      if (use_int8_path && prerot_pts > 480) prerot_pts = 480;
      const size_t rscale_count = row_scales.size();
      const size_t cscale_count = col_scales.size();
      const size_t scale_pair_count =
          aniso ? (rscale_count * cscale_count)
                : (uniform_scale ? rscale_count : 1);
      const size_t total_prerot = angles * scale_pair_count;
      const double rsc_first = row_scales.empty() ? 1.0 : row_scales.front();
      const double rsc_last = row_scales.empty() ? 1.0 : row_scales.back();
      const double csc_first = col_scales.empty() ? 1.0 : col_scales.front();
      const double csc_last = col_scales.empty() ? 1.0 : col_scales.back();
      i8_cache_hit =
          use_int8_path &&
          model.id != 0 &&
          prerot_i8_key.model_id == model.id &&
          prerot_i8_key.sweep_level == sweep_level &&
          prerot_i8_key.angles == angles &&
          prerot_i8_key.rscale_count == rscale_count &&
          prerot_i8_key.cscale_count == cscale_count &&
          prerot_i8_key.cw == cw &&
          prerot_i8_key.prerot_pts == prerot_pts &&
          prerot_i8_key.angle_start == options.angle_start &&
          prerot_i8_key.sparse_angle_step == sparse_angle_step &&
          prerot_i8_key.rscale_first == rsc_first &&
          prerot_i8_key.rscale_last == rsc_last &&
          prerot_i8_key.cscale_first == csc_first &&
          prerot_i8_key.cscale_last == csc_last &&
          prerot_i8.size() == total_prerot;
      if (i8_cache_hit) {
        pad_r = prerot_i8_key.pad_r;
        pad_c = prerot_i8_key.pad_c;
        pad_w = cw + 2 * pad_c;
        pad_h = ch + 2 * pad_r;
      } else {
      prerot.resize(total_prerot);
      PreRotAngle* prerot_data = prerot.data();
      const auto build_prerot_range = [&](int p_beg, int p_end) {
        for (int pidx_i = p_beg; pidx_i < p_end; ++pidx_i) {
          const size_t pidx = static_cast<size_t>(pidx_i);
          const size_t a = pidx % angles;
          const size_t sp_idx = pidx / angles;
          const size_t rs_idx = aniso ? (sp_idx / cscale_count) : sp_idx;
          const size_t cs_idx = aniso ? (sp_idx % cscale_count) : sp_idx;
          const float rsc = static_cast<float>(row_scales[rs_idx]);
          const float csc = static_cast<float>(col_scales[cs_idx]);
          PreRotAngle& pa = prerot_data[pidx];
          const float ca = static_cast<float>(sparse_cosines[a]);
          const float sa = static_cast<float>(sparse_sines[a]);
          pa.dx.resize(prerot_pts);
          pa.dy.resize(prerot_pts);
          pa.rx.resize(prerot_pts);
          pa.ry.resize(prerot_pts);
          if (!use_int8_path) pa.lin_off.resize(prerot_pts);
          pa.pad_exact = true;
          float min_dx = 1e30f, max_dx = -1e30f, min_dy = 1e30f, max_dy = -1e30f;
          int min_dc = 1000000, max_dc = -1000000, min_dr = 1000000, max_dr = -1000000;
          for (size_t i = 0; i < prerot_pts; ++i) {
            const size_t src_i = prerot_pts < (full_pair_pts / 8) * 8
                                     ? (i * full_pair_pts) / prerot_pts : i;
            const float x = pair_level->sx[src_i];
            const float y = pair_level->sy[src_i];
            const float dx = csc * (ca * x + sa * y);
            const float dy = rsc * (ca * y - sa * x);
            const int dc = _mm_cvtss_si32(_mm_set_ss(dx));
            const int dr = _mm_cvtss_si32(_mm_set_ss(dy));
            if (!model.from_contour && !ignores_local_polarity(model) &&
                (std::fabs(dx - static_cast<float>(dc)) >= 0.499f ||
                 std::fabs(dy - static_cast<float>(dr)) >= 0.499f)) {
              pa.pad_exact = false;
            }
            pa.dx[i] = dx;
            pa.dy[i] = dy;
            if (!use_int8_path) pa.lin_off[i] = dr * cw + dc;
            pa.rx[i] = ca * pair_level->snx[src_i] + sa * pair_level->sny[src_i];
            pa.ry[i] = ca * pair_level->sny[src_i] - sa * pair_level->snx[src_i];
            min_dx = std::min(min_dx, dx);
            max_dx = std::max(max_dx, dx);
            min_dy = std::min(min_dy, dy);
            max_dy = std::max(max_dy, dy);
            min_dc = std::min(min_dc, dc);
            max_dc = std::max(max_dc, dc);
            min_dr = std::min(min_dr, dr);
            max_dr = std::max(max_dr, dr);
          }
          pa.min_dx = min_dx;
          pa.max_dx = max_dx;
          pa.min_dy = min_dy;
          pa.max_dy = max_dy;
          pa.min_dc = min_dc;
          pa.max_dc = max_dc;
          pa.min_dr = min_dr;
          pa.max_dr = max_dr;
        }
      };
      if (prerot.size() >= 64) {
        parallel_for(static_cast<int>(prerot.size()), build_prerot_range);
      } else {
        build_prerot_range(0, static_cast<int>(prerot.size()));
      }
      int global_max_abs_dr = 4;
      int global_max_abs_dc = 4;
      for (const PreRotAngle& pa : prerot) {
        global_max_abs_dr =
            std::max(global_max_abs_dr, std::max(-pa.min_dr, pa.max_dr));
        global_max_abs_dc =
            std::max(global_max_abs_dc, std::max(-pa.min_dc, pa.max_dc));
      }
      // Build zero-padded coarse unit-gradient halo copying valid [1..ch-1, 1..cw-1] pixels
      // (row 0, col 0, row >= ch, col >= cw stay 0.0f to match `in_r`: [0.5 .. dim - 0.5]).
      pad_r = global_max_abs_dr + 4;
      pad_c = global_max_abs_dc + 24;
      pad_w = cw + 2 * pad_c;
      pad_h = ch + 2 * pad_r;
      if (!use_int8_path) {
        const size_t pad_total = static_cast<size_t>(pad_w) * pad_h;
        pad_ux_buf.assign(pad_total, 0.0f);
        pad_uy_buf.assign(pad_total, 0.0f);
        if (cw > 1 && ch > 1) {
          for (int r = 1; r < ch; ++r) {
            std::memcpy(pad_ux_buf.data() + static_cast<size_t>(r + pad_r) * pad_w + pad_c + 1,
                        (ignores_local_polarity(model) ? local_ux_buf.data() : pair_field->ux.data()) + static_cast<size_t>(r) * cw + 1,
                        static_cast<size_t>(cw - 1) * sizeof(float));
            std::memcpy(pad_uy_buf.data() + static_cast<size_t>(r + pad_r) * pad_w + pad_c + 1,
                        (ignores_local_polarity(model) ? local_uy_buf.data() : pair_field->uy.data()) + static_cast<size_t>(r) * cw + 1,
                        static_cast<size_t>(cw - 1) * sizeof(float));
          }
        }
        for (size_t a = 0; a < prerot.size(); ++a) {
          PreRotAngle& pa = prerot[a];
          pa.pad_off.resize(prerot_pts);
          for (size_t i = 0; i < prerot_pts; ++i) {
            const int dc = _mm_cvtss_si32(_mm_set_ss(pa.dx[i]));
            const int dr = _mm_cvtss_si32(_mm_set_ss(pa.dy[i]));
            pa.pad_off[i] = dr * pad_w + dc;
          }
        }
      }
      }  // !i8_cache_hit
    }
    // --- Fast 16-column int8 AVX2 coarse sweep for contour models ---
    // Splits padded (ux, uy) into even/odd column halves quantized to int8 (S=32, bias=+32)
    // so 1 single 32B load fetches both ux & uy for 16 consecutive sparse columns (8x less
    // memory bandwidth per column than float32 block8, fitting in L1/L2 cache).
    const bool use_int8_block16 =
        use_block8 &&
        ((model.from_contour &&
          (ignores_local_polarity(model) ||
           model.metric == SM_METRIC_USE_POLARITY ||
           model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY)) ||
         (!model.from_contour &&
          (model.metric == SM_METRIC_USE_POLARITY ||
           model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY) &&
          (uniform_scale || aniso || sweep_level <= 1 || scene_pixels >= 500000 ||
           model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY)));
    int i8_pad_r = 0, i8_pad_c = 0, i8_pad_w = 0;
    static thread_local std::vector<uint8_t, NoInitAllocator<uint8_t>> i8_even_qxy, i8_odd_qxy;
    if (use_int8_block16 && (i8_cache_hit || !prerot.empty())) {
      const int cw = pair_field->width;
      const int ch = pair_field->height;
      const float* src_ux = ignores_local_polarity(model) ? local_ux_buf.data() : pair_field->ux.data();
      const float* src_uy = ignores_local_polarity(model) ? local_uy_buf.data() : pair_field->uy.data();
      i8_pad_r = pad_r;
      const int cw_half = (cw + 1) / 2;
      i8_pad_c = (pad_c + 1) / 2 + 16;
      i8_pad_w = cw_half + 2 * i8_pad_c;
      const int i8_pad_h = ch + 2 * i8_pad_r;
      const size_t i8_bytes = static_cast<size_t>(i8_pad_w) * i8_pad_h * 2;
      i8_even_qxy.resize(i8_bytes);
      i8_odd_qxy.resize(i8_bytes);
      std::memset(i8_even_qxy.data(), 32, i8_bytes);
      std::memset(i8_odd_qxy.data(), 32, i8_bytes);
      if (cw > 1 && ch > 1) {
        uint8_t* ev_data = i8_even_qxy.data();
        uint8_t* od_data = i8_odd_qxy.data();
        parallel_for(ch - 1, [&](int r_beg, int r_end) {
          for (int r = r_beg + 1; r < r_end + 1; ++r) {
            uint8_t* ev_row = ev_data + (static_cast<size_t>(r + i8_pad_r) * i8_pad_w + i8_pad_c) * 2;
            uint8_t* od_row = od_data + (static_cast<size_t>(r + i8_pad_r) * i8_pad_w + i8_pad_c) * 2;
            const float* uxr = src_ux + static_cast<size_t>(r) * cw;
            const float* uyr = src_uy + static_cast<size_t>(r) * cw;
            for (int c = 1; c < cw; ++c) {
              const int qx = std::clamp(static_cast<int>(uxr[c] * 32.0f + (uxr[c] >= 0.0f ? 0.5f : -0.5f)), -32, 32) + 32;
              const int qy = std::clamp(static_cast<int>(uyr[c] * 32.0f + (uyr[c] >= 0.0f ? 0.5f : -0.5f)), -32, 32) + 32;
              uint8_t* dst = ((c & 1) == 0 ? ev_row : od_row) + static_cast<size_t>(c >> 1) * 2;
              dst[0] = static_cast<uint8_t>(qx);
              dst[1] = static_cast<uint8_t>(qy);
            }
          }
        });
      }
      if (!i8_cache_hit) {
        prerot_i8.resize(prerot.size());
        PreRotI8* pi_data = prerot_i8.data();
        const PreRotAngle* pa_src = prerot.data();
        // For image models (row-major points), permute point order by a coprime
        // stride so greedy early-exit sees points spread across the entire shape.
        size_t perm_step = 1;
        if (!model.from_contour && prerot_pts > 16) {
          size_t cand_step = std::max<size_t>(3, prerot_pts / 7) | 1;
          auto gcd_sz = [](size_t a, size_t b) {
            while (b != 0) { size_t t = a % b; a = b; b = t; }
            return a;
          };
          while (gcd_sz(cand_step, prerot_pts) != 1) cand_step += 2;
          perm_step = cand_step;
        }
        parallel_for(static_cast<int>(prerot.size()), [&](int a_beg, int a_end) {
          for (int a = a_beg; a < a_end; ++a) {
            const PreRotAngle& pa = pa_src[static_cast<size_t>(a)];
            PreRotI8& pi = pi_data[static_cast<size_t>(a)];
            pi.off_half.resize(prerot_pts);
            pi.is_odd.resize(prerot_pts);
            pi.r_pair.resize(prerot_pts);
            pi.bias.resize(prerot_pts);
            for (size_t i = 0; i < prerot_pts; ++i) {
              const size_t src = (perm_step == 1) ? i : ((i * perm_step) % prerot_pts);
              const int dc = _mm_cvtss_si32(_mm_set_ss(pa.dx[src]));
              const int dr = _mm_cvtss_si32(_mm_set_ss(pa.dy[src]));
              const int dc_half = dc >> 1;  // arithmetic shift (floor div 2)
              pi.is_odd[i] = static_cast<uint8_t>(dc & 1);
              pi.off_half[i] = (dr * i8_pad_w + dc_half) * 2;
              const float rx_s = pa.rx[src] * 32.0f;
              const float ry_s = pa.ry[src] * 32.0f;
              const int8_t rx_q = static_cast<int8_t>(std::clamp(static_cast<int>(rx_s + (rx_s >= 0.0f ? 0.5f : -0.5f)), -32, 32));
              const int8_t ry_q = static_cast<int8_t>(std::clamp(static_cast<int>(ry_s + (ry_s >= 0.0f ? 0.5f : -0.5f)), -32, 32));
              pi.r_pair[i] = static_cast<int16_t>(static_cast<uint8_t>(rx_q) | (static_cast<uint16_t>(static_cast<uint8_t>(ry_q)) << 8));
              pi.bias[i] = static_cast<int16_t>(32 * (static_cast<int>(rx_q) + static_cast<int>(ry_q)));
            }
          }
        });
        prerot_i8_key.model_id = model.id;
        prerot_i8_key.sweep_level = sweep_level;
        prerot_i8_key.angles = angles;
        prerot_i8_key.rscale_count = row_scales.size();
        prerot_i8_key.cscale_count = col_scales.size();
        prerot_i8_key.cw = cw;
        prerot_i8_key.prerot_pts = prerot_pts;
        prerot_i8_key.angle_start = options.angle_start;
        prerot_i8_key.sparse_angle_step = sparse_angle_step;
        prerot_i8_key.rscale_first = row_scales.empty() ? 1.0 : row_scales.front();
        prerot_i8_key.rscale_last = row_scales.empty() ? 1.0 : row_scales.back();
        prerot_i8_key.cscale_first = col_scales.empty() ? 1.0 : col_scales.front();
        prerot_i8_key.cscale_last = col_scales.empty() ? 1.0 : col_scales.back();
        prerot_i8_key.pad_r = pad_r;
        prerot_i8_key.pad_c = pad_c;
      }
    }
    const uint8_t* i8_ev_ptr = use_int8_block16 ? i8_even_qxy.data() : nullptr;
    const uint8_t* i8_od_ptr = use_int8_block16 ? i8_odd_qxy.data() : nullptr;
    const PreRotI8* prerot_i8_ptr = use_int8_block16 ? prerot_i8.data() : nullptr;
    const size_t prerot_i8_size = use_int8_block16 ? prerot_i8.size() : 0;
#endif

    auto sweep_rows = [&](int begin, int end) {
      std::vector<Candidate> local;
      const bool use_coarse_sat = !coarse_active_sat.empty();
      const size_t cstride = static_cast<size_t>(coarse_sat_w) + 1;

#if defined(__AVX2__)
      if (use_int8_block16 && prerot_i8_size > 0) {
        const uint8_t* ev_p = i8_ev_ptr;
        const uint8_t* od_p = i8_od_ptr;
        const bool is_local = ignores_local_polarity(model);
        const bool is_global_ign = (model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY);
        // Each point contributes [0..64] (shift right by 4 from S*S=1024).
        const int16_t req_sum_i16 = static_cast<int16_t>(
            std::floor(search_floor * 64.0 * static_cast<double>(prerot_pts)) - 2.0);
        const __m256i vreq = _mm256_set1_epi16(req_sum_i16);
        const __m256i vzero = _mm256_setzero_si256();
        const __m256i v48 = _mm256_set1_epi16(48);
        const __m256i v32 = _mm256_set1_epi16(32);
        const float inv_pts64 = 1.0f / (64.0f * static_cast<float>(prerot_pts));
        std::vector<Candidate> blk_hits[16];

        auto emit_i16_hits = [&](__m256i acc, size_t a_idx, double row, int c_idx, int n_cols) {
          const int mask32 = _mm256_movemask_epi8(_mm256_cmpgt_epi16(acc, vreq));
          if (mask32 == 0) return;
          alignas(32) int16_t sums[16];
          _mm256_store_si256(reinterpret_cast<__m256i*>(sums), acc);
          const double ang_val =
              options.angle_start + static_cast<double>(a_idx % angles) * sparse_angle_step;
          const size_t sp_idx = a_idx / angles;
          const size_t csc_n = col_scales.size();
          const double rsc_d = row_scales[aniso ? (sp_idx / csc_n) : sp_idx];
          const double csc_d = col_scales[aniso ? (sp_idx % csc_n) : sp_idx];
          const double sc_geom = aniso ? std::sqrt(rsc_d * csc_d) : rsc_d;
          for (int k = 0; k < n_cols; ++k) {
            if (sums[k] <= req_sum_i16) continue;
            const double sc = static_cast<double>(sums[k]) * static_cast<double>(inv_pts64);
            if (sc <= 0.0 || sc < search_floor) continue;
            Candidate cand;
            cand.row = row;
            cand.column = static_cast<double>(c_idx + k) * sparse_step;
            cand.angle = ang_val;
            cand.score = sc;
            cand.scale = sc_geom;
            cand.row_scale = rsc_d;
            cand.col_scale = csc_d;
            blk_hits[k].push_back(cand);
          }
        };

        const int col_blocks_16 = (col_steps + 15) >> 4;
        for (int flat_b = begin; flat_b < end; ++flat_b) {
          const int r = flat_b / col_blocks_16;
          const int c_idx = (flat_b - r * col_blocks_16) << 4;
          const double row = static_cast<double>(r) * sparse_step;
          const int tr = 2 * r;
          const int n_cols = std::min(16, col_steps - c_idx);
          if (use_coarse_sat) {
            const int r0 = std::max(0, tr - coarse_rad_px);
            const int c0 = std::max(0, 2 * c_idx - coarse_rad_px);
            const int r1 = std::min(coarse_sat_h - 1, tr + coarse_rad_px + 1);
            const int c1 = std::min(coarse_sat_w - 1, 2 * (c_idx + n_cols - 1) + coarse_rad_px + 1);
            if (r1 < r0 || c1 < c0) continue;
            const int32_t active =
                coarse_active_sat[static_cast<size_t>(r1 + 1) * cstride + (c1 + 1)] -
                coarse_active_sat[static_cast<size_t>(r0) * cstride + (c1 + 1)] -
                coarse_active_sat[static_cast<size_t>(r1 + 1) * cstride + c0] +
                coarse_active_sat[static_cast<size_t>(r0) * cstride + c0];
            if (active <= 0) continue;
            // For ignores_local_polarity small-model level-1 fallback, require
            // enough active gradient pixels in the 16-col strip to even reach
            // search_floor (skips empty/flat regions immediately).
            if (ignores_local_polarity(model) && sweep_level == 1 &&
                active < static_cast<int32_t>(search_floor * 0.45 * static_cast<double>(prerot_pts))) {
              continue;
            }
          }
          for (int k = 0; k < n_cols; ++k) blk_hits[k].clear();
          const int base_bytes = ((tr + i8_pad_r) * i8_pad_w + (c_idx + i8_pad_c)) * 2;
          const uint8_t* ev_base = ev_p + base_bytes;
          const uint8_t* od_base = od_p + base_bytes;

          size_t a = 0;
          while (a + 4 <= prerot_i8_size) {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            __m256i acc3 = _mm256_setzero_si256();
            const PreRotI8& p0 = prerot_i8_ptr[a];
            const PreRotI8& p1 = prerot_i8_ptr[a + 1];
            const PreRotI8& p2 = prerot_i8_ptr[a + 2];
            const PreRotI8& p3 = prerot_i8_ptr[a + 3];
            bool alive = true;
            for (size_t p = 0; p < prerot_pts; ++p) {
              auto step_angle = [&](const PreRotI8& pr, __m256i& acc) {
                const uint8_t* ptr = (pr.is_odd[p] ? od_base : ev_base) + pr.off_half[p];
                const __m256i uxy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
                const __m256i rxy = _mm256_set1_epi16(pr.r_pair[p]);
                const __m256i dot = _mm256_sub_epi16(_mm256_maddubs_epi16(uxy, rxy), _mm256_set1_epi16(pr.bias[p]));
                if (is_local) {
                  const __m256i a64 = _mm256_srai_epi16(_mm256_abs_epi16(dot), 4);
                  const __m256i m = _mm256_cmpgt_epi16(a64, v48);
                  const __m256i lin = _mm256_sub_epi16(_mm256_add_epi16(a64, _mm256_srai_epi16(a64, 1)), v32);
                  acc = _mm256_add_epi16(acc, _mm256_and_si256(m, lin));
                } else if (is_global_ign) {
                  acc = _mm256_add_epi16(acc, _mm256_srai_epi16(_mm256_abs_epi16(dot), 4));
                } else {
                  acc = _mm256_add_epi16(acc, _mm256_srai_epi16(_mm256_max_epi16(dot, vzero), 4));
                }
              };
              step_angle(p0, acc0);
              step_angle(p1, acc1);
              step_angle(p2, acc2);
              step_angle(p3, acc3);
              if (((p + 1) & 15) == 0 && p + 1 < prerot_pts) {
                const int p_done = static_cast<int>(p + 1);
                const int rem = static_cast<int>(prerot_pts) - p_done;
                int min_needed = static_cast<int>(req_sum_i16) - rem * 64;
                if (p_done >= 16) {
                  const double frac = p_done < 32 ? 0.25 : (p_done < 64 ? 0.45 : (p_done < 128 ? 0.62 : 0.74));
                  const int g = static_cast<int>(search_floor * frac * 64.0 * p_done);
                  if (g > min_needed) min_needed = g;
                }
                const __m256i m03 = _mm256_max_epi16(_mm256_max_epi16(acc0, acc1), _mm256_max_epi16(acc2, acc3));
                if (_mm256_movemask_epi8(_mm256_cmpgt_epi16(m03, _mm256_set1_epi16(static_cast<int16_t>(min_needed)))) == 0) {
                  alive = false;
                  break;
                }
              }
            }
            if (alive) {
              emit_i16_hits(acc0, a, row, c_idx, n_cols);
              emit_i16_hits(acc1, a + 1, row, c_idx, n_cols);
              emit_i16_hits(acc2, a + 2, row, c_idx, n_cols);
              emit_i16_hits(acc3, a + 3, row, c_idx, n_cols);
            }
            a += 4;
          }
          while (a < prerot_i8_size) {
            __m256i acc = _mm256_setzero_si256();
            const PreRotI8& pr = prerot_i8_ptr[a];
            bool alive = true;
            for (size_t p = 0; p < prerot_pts; ++p) {
              const uint8_t* ptr = (pr.is_odd[p] ? od_base : ev_base) + pr.off_half[p];
              const __m256i uxy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
              const __m256i rxy = _mm256_set1_epi16(pr.r_pair[p]);
              const __m256i dot = _mm256_sub_epi16(_mm256_maddubs_epi16(uxy, rxy), _mm256_set1_epi16(pr.bias[p]));
              if (is_local) {
                const __m256i a64 = _mm256_srai_epi16(_mm256_abs_epi16(dot), 4);
                const __m256i m = _mm256_cmpgt_epi16(a64, v48);
                const __m256i lin = _mm256_sub_epi16(_mm256_add_epi16(a64, _mm256_srai_epi16(a64, 1)), v32);
                acc = _mm256_add_epi16(acc, _mm256_and_si256(m, lin));
              } else if (is_global_ign) {
                acc = _mm256_add_epi16(acc, _mm256_srai_epi16(_mm256_abs_epi16(dot), 4));
              } else {
                acc = _mm256_add_epi16(acc, _mm256_srai_epi16(_mm256_max_epi16(dot, vzero), 4));
              }
              if (((p + 1) & 15) == 0 && p + 1 < prerot_pts) {
                const int p_done = static_cast<int>(p + 1);
                const int rem = static_cast<int>(prerot_pts) - p_done;
                const int min_needed = static_cast<int>(req_sum_i16) - rem * 64;
                if (_mm256_movemask_epi8(_mm256_cmpgt_epi16(acc, _mm256_set1_epi16(static_cast<int16_t>(min_needed)))) == 0) {
                  alive = false;
                  break;
                }
              }
            }
            if (alive) emit_i16_hits(acc, a, row, c_idx, n_cols);
            ++a;
          }
          for (int k = 0; k < n_cols; ++k) {
            if (blk_hits[k].size() > 4) {
              std::nth_element(blk_hits[k].begin(), blk_hits[k].begin() + 4, blk_hits[k].end(),
                               [](const Candidate& lhs, const Candidate& rhs) { return lhs.score > rhs.score; });
              blk_hits[k].resize(4);
            }
            if (!blk_hits[k].empty()) local.insert(local.end(), blk_hits[k].begin(), blk_hits[k].end());
          }
        }
        return local;
      }
      if (use_block8 && !prerot.empty()) {
        const int cw = pair_field->width;
        const int ch = pair_field->height;
        const float* ux_p = ignores_local_polarity(model) ? local_ux_buf.data() : pair_field->ux.data();
        const float* uy_p = ignores_local_polarity(model) ? local_uy_buf.data() : pair_field->uy.data();
        const float* pux_p = pad_ux_buf.data();
        const float* puy_p = pad_uy_buf.data();
        const float inv_pts = 1.0f / static_cast<float>(prerot_pts);
        const float req_sum =
            static_cast<float>(search_floor * static_cast<double>(prerot_pts));
        const __m256 vreq_sum = _mm256_set1_ps(req_sum - 1e-3f);
        const __m256 vzero = _mm256_setzero_ps();
        const auto metric_dot = [&](const __m256 dot) {
          if (!ignores_local_polarity(model)) return _mm256_max_ps(dot, vzero);
          const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), dot);
          return _mm256_and_ps(_mm256_cmp_ps(a, _mm256_set1_ps(0.76604444f), _CMP_GE_OQ),
              _mm256_fmadd_ps(a, _mm256_set1_ps(1.7097258f), _mm256_set1_ps(-0.7097258f)));
        };
        const __m256 vmin_f = _mm256_set1_ps(0.5f);
        const __m256 vmax_cf = _mm256_set1_ps(static_cast<float>(cw) - 0.5f);
        const __m256 vmax_rf = _mm256_set1_ps(static_cast<float>(ch) - 0.5f);
        const __m256i imax_c = _mm256_set1_epi32(cw - 1);
        const __m256i imax_r = _mm256_set1_epi32(ch - 1);
        const __m256i icw = _mm256_set1_epi32(cw);
        std::vector<Candidate> blk_hits[8];

        auto score_single_prerot = [&](const PreRotAngle& pa, int tr, int tc) -> double {
          const __m256 vtr = _mm256_set1_ps(static_cast<float>(tr));
          const __m256 vtc = _mm256_set1_ps(static_cast<float>(tc));
          __m256 acc = _mm256_setzero_ps();
          for (size_t p = 0; p < prerot_pts; p += 8) {
            const __m256 px = _mm256_add_ps(_mm256_loadu_ps(&pa.dx[p]), vtc);
            const __m256 py = _mm256_add_ps(_mm256_loadu_ps(&pa.dy[p]), vtr);
            const __m256 in_r = _mm256_and_ps(
                _mm256_and_ps(_mm256_cmp_ps(px, vmin_f, _CMP_GE_OQ),
                              _mm256_cmp_ps(py, vmin_f, _CMP_GE_OQ)),
                _mm256_and_ps(_mm256_cmp_ps(px, vmax_cf, _CMP_LE_OQ),
                              _mm256_cmp_ps(py, vmax_rf, _CMP_LE_OQ)));
            __m256i c0 = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_cvtps_epi32(px), _mm256_setzero_si256()),
                imax_c);
            __m256i r0 = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_cvtps_epi32(py), _mm256_setzero_si256()),
                imax_r);
            const __m256i idx = _mm256_add_epi32(_mm256_mullo_epi32(r0, icw), c0);
            const __m256 gux = _mm256_i32gather_ps(ux_p, idx, 4);
            const __m256 guy = _mm256_i32gather_ps(uy_p, idx, 4);
            const __m256 vrx = _mm256_loadu_ps(&pa.rx[p]);
            const __m256 vry = _mm256_loadu_ps(&pa.ry[p]);
            const __m256 sim = _mm256_and_ps(
                metric_dot(_mm256_fmadd_ps(gux, vrx, _mm256_mul_ps(guy, vry))),
                in_r);
            acc = _mm256_add_ps(acc, sim);
            if (((p + 8) & 31) == 0 && p + 8 < prerot_pts) {
              const __m128 hi = _mm256_extractf128_ps(acc, 1);
              const __m128 lo = _mm256_castps256_ps128(acc);
              __m128 s4 = _mm_add_ps(lo, hi);
              s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
              s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
              if (_mm_cvtss_f32(s4) + static_cast<float>(prerot_pts - (p + 8)) +
                      1e-3f <
                  req_sum) {
                return 0.0;
              }
            }
          }
          float lanes[8];
          _mm256_storeu_ps(lanes, acc);
          double s = 0.0;
          for (float l : lanes) s += l;
          return s * static_cast<double>(inv_pts);
        };

        auto emit_acc_hits = [&](__m256 acc, size_t a_idx, double row, int c_idx,
                                 int valid_lanes_mask) {
          acc = _mm256_castpd_ps(
              _mm256_permute4x64_pd(_mm256_castps_pd(acc), _MM_SHUFFLE(3, 1, 2, 0)));
          const int pass_mask =
              _mm256_movemask_ps(_mm256_cmp_ps(acc, vreq_sum, _CMP_GE_OQ)) &
              valid_lanes_mask;
          if (pass_mask == 0) return;
          float sums[8];
          _mm256_storeu_ps(sums, acc);
          const double ang_val =
              options.angle_start + static_cast<double>(a_idx % angles) * sparse_angle_step;
          const double rsc_d = row_scales[a_idx / angles];
          const double csc_d = col_scales[a_idx / angles];
          for (int k = 0; k < 8; ++k) {
            if (!(pass_mask & (1 << k))) continue;
            const double sc =
                static_cast<double>(sums[k]) / static_cast<double>(prerot_pts);
            if (sc <= 0.0 || sc < search_floor) continue;
            Candidate cand;
            cand.row = row;
            cand.column = static_cast<double>(c_idx + k) * sparse_step;
            cand.angle = ang_val;
            cand.score = sc;
            cand.scale = rsc_d;
            cand.row_scale = rsc_d;
            cand.col_scale = csc_d;
            blk_hits[k].push_back(cand);
          }
        };

        for (int flat_b = begin; flat_b < end; ++flat_b) {
          const int col_blocks_n = (col_steps + 7) >> 3;
          const int r = flat_b / col_blocks_n;
          const int c_idx = (flat_b - r * col_blocks_n) << 3;
          const double row = static_cast<double>(r) * sparse_step;
          const int tr = 2 * r;
          {
            const int n_cols = std::min(8, col_steps - c_idx);
            const int valid_lanes_mask = (1 << n_cols) - 1;
            if (use_coarse_sat) {
              const int r0 = std::max(0, tr - coarse_rad_px);
              const int c0 = std::max(0, 2 * c_idx - coarse_rad_px);
              const int r1 = std::min(coarse_sat_h - 1, tr + coarse_rad_px + 1);
              const int c1 = std::min(
                  coarse_sat_w - 1, 2 * (c_idx + n_cols - 1) + coarse_rad_px + 1);
              if (r1 < r0 || c1 < c0) continue;
              const int32_t active =
                  coarse_active_sat[static_cast<size_t>(r1 + 1) * cstride + (c1 + 1)] -
                  coarse_active_sat[static_cast<size_t>(r0) * cstride + (c1 + 1)] -
                  coarse_active_sat[static_cast<size_t>(r1 + 1) * cstride + c0] +
                  coarse_active_sat[static_cast<size_t>(r0) * cstride + c0];
              if (active <= 0) continue;
            }
            for (int k = 0; k < n_cols; ++k) blk_hits[k].clear();
            const int tc0 = 2 * c_idx;
            const int pad_base = (tr + pad_r) * pad_w + (tc0 + pad_c);

            const auto interior_pa = [&](const PreRotAngle& pa) {
              return n_cols == 8 &&
                     (static_cast<float>(tr) + pa.min_dy >= 0.5f) &&
                     (static_cast<float>(tr) + pa.max_dy <= static_cast<float>(ch) - 0.5f) &&
                     (tr + pa.min_dr >= 0) && (tr + pa.max_dr <= ch - 1) &&
                     (static_cast<float>(tc0) + pa.min_dx >= 0.5f) &&
                     (static_cast<float>(tc0 + 14) + pa.max_dx <= static_cast<float>(cw) - 0.5f) &&
                     (tc0 + pa.min_dc >= 0) && (tc0 + 14 + pa.max_dc <= cw - 2);
            };

            size_t a = 0;
            while (a < prerot.size()) {
              // 4-angle interleaved zero-gather L1 FMA kernel over padded coarse halo!
              if (a + 4 <= prerot.size() &&
                  (prerot[a].pad_exact || (uniform_scale && interior_pa(prerot[a]))) &&
                  (prerot[a + 1].pad_exact || (uniform_scale && interior_pa(prerot[a + 1]))) &&
                  (prerot[a + 2].pad_exact || (uniform_scale && interior_pa(prerot[a + 2]))) &&
                  (prerot[a + 3].pad_exact || (uniform_scale && interior_pa(prerot[a + 3])))) {
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                const int32_t* off0 = prerot[a].pad_off.data();
                const int32_t* off1 = prerot[a + 1].pad_off.data();
                const int32_t* off2 = prerot[a + 2].pad_off.data();
                const int32_t* off3 = prerot[a + 3].pad_off.data();
                const float* rx0 = prerot[a].rx.data();
                const float* ry0 = prerot[a].ry.data();
                const float* rx1 = prerot[a + 1].rx.data();
                const float* ry1 = prerot[a + 1].ry.data();
                const float* rx2 = prerot[a + 2].rx.data();
                const float* ry2 = prerot[a + 2].ry.data();
                const float* rx3 = prerot[a + 3].rx.data();
                const float* ry3 = prerot[a + 3].ry.data();
                bool alive = true;
                for (size_t p = 0; p < prerot_pts; ++p) {
                  {
                    const int pos = pad_base + off0[p];
                    const __m256 ush = _mm256_shuffle_ps(
                        _mm256_loadu_ps(pux_p + pos),
                        _mm256_loadu_ps(pux_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    const __m256 vsh = _mm256_shuffle_ps(
                        _mm256_loadu_ps(puy_p + pos),
                        _mm256_loadu_ps(puy_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    acc0 = _mm256_add_ps(
                        acc0,
                        metric_dot(
                            _mm256_fmadd_ps(ush, _mm256_set1_ps(rx0[p]),
                                            _mm256_mul_ps(vsh, _mm256_set1_ps(ry0[p])))));
                  }
                  {
                    const int pos = pad_base + off1[p];
                    const __m256 ush = _mm256_shuffle_ps(
                        _mm256_loadu_ps(pux_p + pos),
                        _mm256_loadu_ps(pux_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    const __m256 vsh = _mm256_shuffle_ps(
                        _mm256_loadu_ps(puy_p + pos),
                        _mm256_loadu_ps(puy_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    acc1 = _mm256_add_ps(
                        acc1,
                        metric_dot(
                            _mm256_fmadd_ps(ush, _mm256_set1_ps(rx1[p]),
                                            _mm256_mul_ps(vsh, _mm256_set1_ps(ry1[p])))));
                  }
                  {
                    const int pos = pad_base + off2[p];
                    const __m256 ush = _mm256_shuffle_ps(
                        _mm256_loadu_ps(pux_p + pos),
                        _mm256_loadu_ps(pux_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    const __m256 vsh = _mm256_shuffle_ps(
                        _mm256_loadu_ps(puy_p + pos),
                        _mm256_loadu_ps(puy_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    acc2 = _mm256_add_ps(
                        acc2,
                        metric_dot(
                            _mm256_fmadd_ps(ush, _mm256_set1_ps(rx2[p]),
                                            _mm256_mul_ps(vsh, _mm256_set1_ps(ry2[p])))));
                  }
                  {
                    const int pos = pad_base + off3[p];
                    const __m256 ush = _mm256_shuffle_ps(
                        _mm256_loadu_ps(pux_p + pos),
                        _mm256_loadu_ps(pux_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    const __m256 vsh = _mm256_shuffle_ps(
                        _mm256_loadu_ps(puy_p + pos),
                        _mm256_loadu_ps(puy_p + pos + 8),
                        _MM_SHUFFLE(2, 0, 2, 0));
                    acc3 = _mm256_add_ps(
                        acc3,
                        metric_dot(
                            _mm256_fmadd_ps(ush, _mm256_set1_ps(rx3[p]),
                                            _mm256_mul_ps(vsh, _mm256_set1_ps(ry3[p])))));
                  }
                  if (((p + 1) & 15) == 0 && p + 1 < prerot_pts) {
                    const __m256 m01 = _mm256_max_ps(acc0, acc1);
                    const __m256 m23 = _mm256_max_ps(acc2, acc3);
                    const __m256 m03 = _mm256_max_ps(m01, m23);
                    const float p_done = static_cast<float>(p + 1);
                    float min_needed = req_sum - static_cast<float>(prerot_pts - (p + 1));
                    if (model.from_contour &&
                        (uniform_scale || ignores_local_polarity(model)) &&
                        p_done >= 16.0f) {
                      const float greedy_min =
                          static_cast<float>(search_floor) *
                          (p_done < 32.0f
                               ? 0.25f
                               : (p_done < 64.0f
                                      ? 0.45f
                                      : (p_done < 128.0f ? 0.62f : 0.74f))) *
                          p_done;
                      if (greedy_min > min_needed) min_needed = greedy_min;
                    }
                    if (_mm256_movemask_ps(
                            _mm256_cmp_ps(m03, _mm256_set1_ps(min_needed), _CMP_GE_OQ)) == 0) {
                      alive = false;
                      break;
                    }
                  }
                }
                if (alive) {
                  emit_acc_hits(acc0, a, row, c_idx, valid_lanes_mask);
                  emit_acc_hits(acc1, a + 1, row, c_idx, valid_lanes_mask);
                  emit_acc_hits(acc2, a + 2, row, c_idx, valid_lanes_mask);
                  emit_acc_hits(acc3, a + 3, row, c_idx, valid_lanes_mask);
                }
                a += 4;
                continue;
              }

              const PreRotAngle& pa = prerot[a];
              const bool interior =
                  n_cols == 8 &&
                  (static_cast<float>(tr) + pa.min_dy >= 0.5f) &&
                  (static_cast<float>(tr) + pa.max_dy <= static_cast<float>(ch) - 0.5f) &&
                  (tr + pa.min_dr >= 0) && (tr + pa.max_dr <= ch - 1) &&
                  (static_cast<float>(tc0) + pa.min_dx >= 0.5f) &&
                  (static_cast<float>(tc0 + 14) + pa.max_dx <= static_cast<float>(cw) - 0.5f) &&
                  (tc0 + pa.min_dc >= 0) && (tc0 + 14 + pa.max_dc <= cw - 2);
              if (pa.pad_exact || interior) {
                __m256 acc = _mm256_setzero_ps();
                const int32_t* loff = pa.pad_off.data();
                const float* prx = pa.rx.data();
                const float* pry = pa.ry.data();
                bool alive = true;
                for (size_t p = 0; p < prerot_pts; ++p) {
                  const int pos = pad_base + loff[p];
                  const __m256 u0 = _mm256_loadu_ps(pux_p + pos);
                  const __m256 u1 = _mm256_loadu_ps(pux_p + pos + 8);
                  const __m256 ush =
                      _mm256_shuffle_ps(u0, u1, _MM_SHUFFLE(2, 0, 2, 0));
                  const __m256 v0 = _mm256_loadu_ps(puy_p + pos);
                  const __m256 v1 = _mm256_loadu_ps(puy_p + pos + 8);
                  const __m256 vsh =
                      _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
                  const __m256 sim = metric_dot(
                      _mm256_fmadd_ps(ush, _mm256_set1_ps(prx[p]),
                                      _mm256_mul_ps(vsh, _mm256_set1_ps(pry[p]))));
                  acc = _mm256_add_ps(acc, sim);
                  if (((p + 1) & 15) == 0 && p + 1 < prerot_pts) {
                    const __m256 max_poss = _mm256_add_ps(
                        acc, _mm256_set1_ps(static_cast<float>(prerot_pts - (p + 1))));
                    if (_mm256_movemask_ps(
                            _mm256_cmp_ps(max_poss, vreq_sum, _CMP_GE_OQ)) == 0) {
                      alive = false;
                      break;
                    }
                  }
                }
                if (alive) {
                  emit_acc_hits(acc, a, row, c_idx, valid_lanes_mask);
                }
              } else {
                const double ang_val =
                    options.angle_start + static_cast<double>(a % angles) * sparse_angle_step;
                const double rsc_d = row_scales[a / angles];
                const double csc_d = col_scales[a / angles];
                for (int k = 0; k < n_cols; ++k) {
                  const double sc = score_single_prerot(pa, tr, tc0 + 2 * k);
                  if (sc <= 0.0 || sc < search_floor) continue;
                  Candidate cand;
                  cand.row = row;
                  cand.column = static_cast<double>(c_idx + k) * sparse_step;
                  cand.angle = ang_val;
                  cand.score = sc;
                  cand.scale = rsc_d;
                  cand.row_scale = rsc_d;
                  cand.col_scale = csc_d;
                  blk_hits[k].push_back(cand);
                }
              }
              ++a;
            }
            for (int k = 0; k < n_cols; ++k) {
              if ((uniform_scale || ignores_local_polarity(model)) &&
                  blk_hits[k].size() > 4) {
                std::nth_element(
                    blk_hits[k].begin(), blk_hits[k].begin() + 4,
                    blk_hits[k].end(),
                    [](const Candidate& lhs, const Candidate& rhs) {
                      return lhs.score > rhs.score;
                    });
                blk_hits[k].resize(4);
              }
              if (!blk_hits[k].empty()) {
                local.insert(local.end(), blk_hits[k].begin(), blk_hits[k].end());
              }
            }
          }
        }
        return local;
      }
#endif

      for (int r = begin; r < end; ++r) {
        const double row = static_cast<double>(r) * sparse_step;
        for (double column = 0; column <= scene_width - 1;
             column += sparse_step) {
          if (use_coarse_sat) {
            const int cr = static_cast<int>(std::floor(row * coarse_level_scale));
            const int cc = static_cast<int>(std::floor(column * coarse_level_scale));
            const int r0 = std::max(0, cr - coarse_rad_px);
            const int c0 = std::max(0, cc - coarse_rad_px);
            const int r1 = std::min(coarse_sat_h - 1, cr + coarse_rad_px + 1);
            const int c1 = std::min(coarse_sat_w - 1, cc + coarse_rad_px + 1);
            if (r1 < r0 || c1 < c0) continue;
            const int32_t active =
                coarse_active_sat[static_cast<size_t>(r1 + 1) * cstride + (c1 + 1)] -
                coarse_active_sat[static_cast<size_t>(r0) * cstride + (c1 + 1)] -
                coarse_active_sat[static_cast<size_t>(r1 + 1) * cstride + c0] +
                coarse_active_sat[static_cast<size_t>(r0) * cstride + c0];
            if (active <= 0) continue;
            // For ignores_local_polarity small-model level-1 fallback, require
            // enough active gradient pixels in the 16-col strip to even reach
            // search_floor (skips empty/flat regions immediately).
            if (ignores_local_polarity(model) && sweep_level == 1 &&
                active < static_cast<int32_t>(search_floor * 0.45 * static_cast<double>(prerot_pts))) {
              continue;
            }
          }
          size_t a = 0;
          for (; a < angles; ++a) {
            for (const double row_scale : row_scales) {
              const int col_count = aniso ? static_cast<int>(col_scales.size()) : 1;
              for (int col_index = 0; col_index < col_count; ++col_index) {
                const double col_scale =
                    aniso ? col_scales[static_cast<size_t>(col_index)] : row_scale;
                if (sweep_ablate == 1) {
                  if (clock.enabled) {
                    clock.evaluations += 2;
                    clock.coarse_evals += 2;
                  }
                  ++a;
                  continue;
                }
                const auto sweep_kernel_begin =
                    kernel_detail_clock ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
                double scores[2] = {0.0, 0.0};
                int produced = 0;
                if (pair_eligible && a + 1 < angles &&
                    score_pair_nearest_simd(
                        model, *pair_field, *pair_level, sparse_cosines[a],
                        sparse_sines[a], sparse_cosines[a + 1], sparse_sines[a + 1],
                        row_scale, col_scale, row * pair_level_scale,
                        column * pair_level_scale, &scores[0], &scores[1])) {
                  produced = 2;
                  if (clock.enabled) {
                    clock.evaluations += 2;
                    clock.coarse_evals += 2;
                  }
                } else {
                  scores[0] = score_at_aniso(sweep_model, scene, sweep_level,
                                             sparse_cosines[a], sparse_sines[a], row_scale,
                                             col_scale, row, column, search_floor);
                  produced = 1;
                  if (clock.enabled) {
                    ++clock.evaluations;
                    ++clock.coarse_evals;
                  }
                }
                for (int k = 0; k < produced; ++k) {
                  const double score = scores[k];
                  if (score <= 0 || score < search_floor) continue;
                  Candidate candidate;
                  candidate.row = row;
                  candidate.column = column;
                  candidate.angle = options.angle_start +
                                     static_cast<double>(a + k) * sparse_angle_step;
                  candidate.score = score;
                  candidate.scale = aniso ? 1.0 : row_scale;
                  candidate.row_scale = row_scale;
                  candidate.col_scale = col_scale;
                  local.push_back(candidate);
                }
                if (kernel_detail_clock) {
                  clock.sweep_kernel_ns +=
                      std::chrono::duration<double, std::nano>(
                          std::chrono::steady_clock::now() - sweep_kernel_begin)
                          .count();
                  clock.sweep_points += static_cast<long long>(produced) * sweep_point_count;
                }
                if (produced == 2) ++a;
              }
            }
          }
        }
      }
      return local;
    };
    // Everything from entry to here is "setup": the level walk, the scene pyramid's derived fields,
    // the sparse angle table and the grid. The ablated sweep showed that this half is not the pose loop
    // (28 ns per pose at 545,280 poses against 190 ns per pose at 16,320, so it runs the wrong way to be
    // per-pose), and it had never been split. This is that split.
    clock.lap(&clock.coarse_setup);
    if (use_block8 && (prerot_i8_size > 0 || !prerot.empty()) && col_steps > 0 && row_steps > 0) {
      const int col_blocks_n =
          use_int8_block16 ? ((col_steps + 15) >> 4) : ((col_steps + 7) >> 3);
      const int total_blks = row_steps * col_blocks_n;
      const int n_th = worker_threads();
      if (n_th > 1 && total_blks > 4) {
        constexpr int kGrain = 4;
        const int n_tasks = (total_blks + kGrain - 1) / kGrain;
        std::vector<std::vector<Candidate>> task_out(static_cast<size_t>(n_tasks));
        std::atomic<int> next_task{0};
        parallel_for(std::min(n_th, n_tasks), [&](int, int) {
          while (true) {
            const int tid = next_task.fetch_add(1, std::memory_order_relaxed);
            if (tid >= n_tasks) break;
            const int b0 = tid * kGrain;
            const int b1 = std::min(total_blks, b0 + kGrain);
            task_out[static_cast<size_t>(tid)] = sweep_rows(b0, b1);
          }
        });
        for (auto& part : task_out) {
          if (!part.empty())
            candidates.insert(candidates.end(), part.begin(), part.end());
        }
      } else {
        candidates = sweep_rows(0, total_blks);
      }
    } else {
      for (auto& part : parallel_chunks(row_steps, sweep_rows))
        candidates.insert(candidates.end(), part.begin(), part.end());
    }
    clock.lap(&clock.coarse_sweep);

    // Two-phase coarse level (SM_COARSE_RESCORE=1 together with
    // SM_COARSE_NEAREST_LEVEL): the sweep above screened every pose with the cheap
    // nearest-neighbour kernel; the survivors are rescored with bilinear sampling, so
    // the cheap pass costs accuracy only if a pose it rejects would have passed the
    // accurate score. Measured on the shipped pair the screen pass is 2.2 ms against
    // 3.3 ms for bilinear over the whole 5760-pose sweep, and the rescore touches only
    // the survivors.
    static const bool coarse_rescore = [] {
      const char* env = std::getenv("SM_COARSE_RESCORE");
      return env != nullptr && std::atoi(env) != 0;
    }();
    if (coarse_rescore) {
      std::vector<Candidate> rescored;
      rescored.reserve(candidates.size());
      for (Candidate candidate : candidates) {
        const double accurate = score_at_aniso_forced(
            model, scene, top, std::cos(candidate.angle),
            std::sin(candidate.angle), candidate.row_scale, candidate.col_scale,
            candidate.row, candidate.column, search_floor, 0);
        if (accurate > 0.0 && accurate >= search_floor) {
          candidate.score = accurate;
          rescored.push_back(candidate);
        }
      }
      candidates.swap(rescored);
    }
    if (candidates.size() > 4096) {
      const size_t keep_top = std::max<size_t>(
          3072, static_cast<size_t>(level_candidates) * 16);
      if (candidates.size() > keep_top) {
        std::nth_element(
            candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(keep_top),
            candidates.end(),
            [](const Candidate& lhs, const Candidate& rhs) {
              return lhs.score > rhs.score;
            });
        candidates.resize(keep_top);
      }
    }
    static const size_t coarse_nms_topk = [] {
      const char* env = std::getenv("SM_COARSE_NMS_TOPK");
      const int parsed = env == nullptr ? 128 : std::atoi(env);
      return parsed > 0 ? static_cast<size_t>(parsed) : size_t{128};
    }();
    if (coarse_nms_topk > 0 && candidates.size() > coarse_nms_topk) {
      std::nth_element(candidates.begin(),
                       candidates.begin() + static_cast<ptrdiff_t>(coarse_nms_topk),
                       candidates.end(),
                       [](const Candidate& lhs, const Candidate& rhs) {
                         return lhs.score > rhs.score;
                       });
      candidates.resize(coarse_nms_topk);
    }
    if (coarse_nms > 0.0)
      suppress(candidates, coarse_nms * sparse_step, sparse_angle_step,
               static_cast<size_t>(level_candidates) *
                   (ignores_local_polarity(model) && sweep_level == 1 ? 2 : 4),
               cluster_quota_rad, multi_cluster_quota ? 16 : 0,
               coarse_cluster_cap,
               uniform_scale ? coarse_scale_step * 1.5 : 0.0);
    clock.lap(&clock.coarse_nms);
    // Second pass at full resolution at this same level, around the survivors of
    // the sparse sweep: recovers the poses the doubling skipped.
    {
      // Gated. Both of these ran on EVERY find, and the shipped DLL writes stderr synchronously, so a caller
      // paid for them per call and any caller parsing output met two extra lines it did not ask for.
      if (std::getenv("SM_TIMING") != nullptr)
        std::fprintf(stderr, "  coarse sweep produced %zu surviving candidates\n", candidates.size());
  const auto polish_begin = std::chrono::steady_clock::now();
  const size_t polished_before = candidates.size();
  std::vector<Candidate> polished;
      // The second pass refines every survivor over a (2u+1)^2 position window times
      // (2u+1) angles, so its cost is survivors * (2u+1)^3 evaluations -- with 92
      // survivors and u = 2 that is 11,500 evaluations, twice the sparse sweep itself.
      // SM_COARSE_PASS_UNITS shrinks the window for measurement.
      static const int coarse_pass_units = [] {
        const char* env = std::getenv("SM_COARSE_PASS_UNITS");
        // Default 1 (a 3x3 position window, 45 evaluations per survivor) rather than 2
        // (5x5, 125): measured single-threaded, the second pass costs 0.90 ms of a 1.5 ms
        // coarse stage at 2 and 0.20 ms at 1, with an interleaved A/B of the full pipeline
        // giving -1.03 ms over eight pairs and BIT-IDENTICAL results -- both the real
        // image's two matches and the whole clip-free table. The sparse sweep already
        // places a survivor within half a sparse step, so a single step either side is
        // enough to recover the poses the doubling skipped.
        if (env == nullptr) return 1;
        const int parsed = std::atoi(env);
        return parsed >= 1 ? parsed : 1;
      }();
      static const double polish_skip_ratio = [] {
        const char* env = std::getenv("SM_POLISH_SKIP_RATIO");
        const double parsed = env == nullptr ? 0.9 : std::atof(env);
        return parsed > 0.0 ? parsed : 0.9;
      }();
      double polish_top_score = 0.0;
      for (const Candidate& c : candidates)
        polish_top_score = std::max(polish_top_score, c.score);
      auto polish_slice = [&](int begin_idx, int end_idx) {
        std::vector<Candidate> slice;
        for (int idx = begin_idx; idx < end_idx; ++idx) {
          const Candidate& candidate = candidates[static_cast<size_t>(idx)];
          if (polish_skip_ratio > 0.0 &&
              candidate.score < polish_skip_ratio * polish_top_score) {
            slice.push_back(candidate);
            continue;
          }
          Candidate best = candidate;
          if (auto_deep_sweep)
            best.score = score_at_aniso(
                model, scene, top, std::cos(best.angle), std::sin(best.angle),
                best.row_scale, best.col_scale, best.row, best.column, 0.0);
          struct PolishAng {
            double angle;
            double cos_a;
            double sin_a;
          };
          std::vector<PolishAng> polish_angles;
          for (double angle = candidate.angle - coarse_pass_angle_units * angle_step;
               angle <= candidate.angle + coarse_pass_angle_units * angle_step;
               angle += angle_step) {
            polish_angles.push_back({angle, std::cos(angle), std::sin(angle)});
          }
          for (double row = candidate.row - coarse_pass_units * step;
               row <= candidate.row + coarse_pass_units * step; row += step) {
            for (double column = candidate.column - coarse_pass_units * step;
                 column <= candidate.column + coarse_pass_units * step; column += step) {
              for (const PolishAng& pa : polish_angles) {
                const double angle = pa.angle;
                const double cos_a = pa.cos_a, sin_a = pa.sin_a;
                static const bool polish_scales = [] {
                  const char* env = std::getenv("SM_POLISH_SCALES");
                  return env != nullptr && std::atoi(env) != 0;
                }();
                const int scale_lo = (uniform_scale && polish_scales) ? -1 : 0;
                const int scale_hi = (uniform_scale && polish_scales) ? 1 : 0;
                for (int si = scale_lo; si <= scale_hi; ++si) {
                  const double rsc = uniform_scale
                      ? std::clamp(candidate.row_scale + si * 0.5 * coarse_scale_step,
                                   options.scale_min, options.scale_max)
                      : candidate.row_scale;
                  const double csc = uniform_scale ? rsc : candidate.col_scale;
                  const double score = score_at_aniso(
                      model, scene, top, cos_a, sin_a, rsc, csc, row, column,
                      std::max(search_floor, best.score));
                  if (score > best.score) {
                    best.score = score;
                    best.row = row;
                    best.column = column;
                    best.angle = angle;
                    best.scale = rsc;
                    best.row_scale = rsc;
                    best.col_scale = csc;
                  }
                }
              }
            }
          }
          if (best.score >= search_floor) slice.push_back(best);
        }
        return slice;
      };
      for (auto& part : parallel_chunks(static_cast<int>(candidates.size()), polish_slice))
        polished.insert(polished.end(), part.begin(), part.end());
      if (coarse_nms > 0.0)
        suppress(polished, coarse_nms * step, angle_step,
                 static_cast<size_t>(level_candidates),
                 cluster_quota_rad, multi_cluster_quota ? 6 : 0,
                 level_cluster_cap,
                 uniform_scale ? coarse_scale_step : 0.0);
      candidates.swap(polished);
      if (std::getenv("SM_TIMING") != nullptr)
        std::fprintf(stderr, "  second pass: %.2f ms\n",
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - polish_begin)
                         .count());
    }
    if (auto_deep_sweep && sweep_level > top) {
      for (int transition = sweep_level - 1; transition >= top; --transition) {
        const double transition_step = static_cast<double>(1 << transition);
        auto transition_slice = [&](int begin, int end) {
          std::vector<Candidate> local;
          for (int i = begin; i < end; ++i) {
            const Candidate& seed = candidates[static_cast<size_t>(i)];
            Candidate best = seed;
            for (int dr = -1; dr <= 1; ++dr)
              for (int dc = -1; dc <= 1; ++dc)
                for (int da = -1; da <= 1; ++da) {
                  const double row = seed.row + dr * transition_step;
                  const double col = seed.column + dc * transition_step;
                  const double angle = seed.angle + da * angle_step;
                  const double score = score_at_aniso(
                      model, scene, top, std::cos(angle), std::sin(angle),
                      seed.row_scale, seed.col_scale, row, col, search_floor);
                  if (score > best.score) {
                    best.row = row;
                    best.column = col;
                    best.angle = angle;
                    best.score = score;
                  }
                }
            if (best.score >= search_floor) local.push_back(best);
          }
          return local;
        };
        std::vector<Candidate> transitioned;
        for (auto& part : parallel_chunks(static_cast<int>(candidates.size()),
                                          transition_slice))
          transitioned.insert(transitioned.end(), part.begin(), part.end());
        suppress(transitioned, 2.0 * transition_step, angle_step,
                 static_cast<size_t>(level_candidates), cluster_quota_rad,
                 multi_cluster_quota ? 6 : 0, level_cluster_cap);
        candidates.swap(transitioned);
      }
    }
    clock.lap(&clock.coarse_polish);
  }
  clock.lap(&clock.coarse);
  // The checksum is a 31 MB pass, so it runs after the last lap: inside the coarse span it showed up as 28 ms
  // of "setup_after_sat", which would have read as a regression in the thing being measured.
  if (clock.enabled && !scene.grad_energy_sat.empty()) {
    clock.sat_hash = fnv1a_bytes(scene.grad_energy_sat.data(), scene.grad_energy_sat.size());
    clock.mark = std::chrono::steady_clock::now();
  }

  // --- finer levels: refine every surviving candidate -----------------------
  // DEFAULT 2: skip LEVEL-0 discrete refinement. With the GN centroid window at 10
  // steps the sub-pixel stage absorbs the level-1 pose, so the level-0 window search
  // is redundant (gates pass); SM_LEVEL_ABLATE=0 restores it for A/B.
  static const int level_zero_ablate = [] {
    const char* env = std::getenv("SM_LEVEL_ABLATE");
    return env == nullptr ? 2 : std::atoi(env);
  }();
  const auto uniform_level_scale_step = [&](int level) {
    const double r_level = std::max(
        1.0, model_radius / static_cast<double>(1 << level));
    const double geom_step = std::clamp(1.0 / r_level, 0.005, 0.06);
    return std::min(options.scale_step, geom_step);
  };
  const auto uniform_level_scale_radius = [&](int level) {
    return level == top - 1
               ? std::max(coarse_scale_step,
                          uniform_level_scale_step(level) * 2.0)
               : std::max(uniform_level_scale_step(level + 1),
                          uniform_level_scale_step(level) * 2.0);
  };
  auto prepare_candidates_tiles = [&](int level, const std::vector<Candidate>& cands,
                                      bool need_mag) {
    if (level > 1 || !scene.lazy_tiles_enabled || cands.empty() ||
        level >= model.num_levels() || level >= scene.levels()) {
      return;
    }
    const ModelLevel& mlv = model.levels[static_cast<size_t>(level)];
    const double lv_scale = 1.0 / static_cast<double>(1 << level);
    const double lv_ang_step =
        eff_base_angle_step * static_cast<double>(1 << level);
    const double sc_eff =
        aniso ? std::max(options.row_scale_step, options.col_scale_step)
              : options.scale_step;
    const double da_slack =
        need_mag ? std::max(0.11, lv_ang_step * 2.0) : (lv_ang_step * 1.5 + 0.01);
    const double dsc_base =
        uniform_scale
            ? std::max(uniform_level_scale_step(level),
                       uniform_level_scale_radius(level))
            : sc_eff;
    const double dsc_slack =
        dsc_base * (need_mag ? 4.5 : 1.5) + (need_mag ? 0.06 : 0.01);
    const int margin = need_mag ? 28 : 10;
    std::vector<std::array<int, 4>> boxes(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
      boxes[i] = compute_rotated_candidate_box(
          mlv, cands[i].row * lv_scale, cands[i].column * lv_scale,
          cands[i].angle, cands[i].row_scale, cands[i].col_scale, da_slack,
          dsc_slack, margin);
    }
    ensure_scene_level_rois(scene, level,
                            reinterpret_cast<const int (*)[4]>(boxes.data()),
                            static_cast<int>(boxes.size()), need_mag);
  };

  for (int level = top - 1; level >= 0; --level) {
    if (level == 0 && level_zero_ablate == 2) continue;
    static const double level_pre_prune_ratio = [] {
      const char* env = std::getenv("SM_LEVEL_PRE_PRUNE_RATIO");
      const double parsed = env == nullptr ? 0.9 : std::atof(env);
      return parsed > 0.0 ? parsed : 0.9;
    }();
    if (level_pre_prune_ratio > 0.0 && options.num_matches == 1 &&
        candidates.size() > 1) {
      double best_in = 0.0;
      for (const Candidate& c : candidates)
        best_in = std::max(best_in, c.score);
      std::vector<Candidate> kept_in;
      kept_in.reserve(candidates.size());
      for (const Candidate& c : candidates) {
        if (c.score >= level_pre_prune_ratio * best_in)
          kept_in.push_back(c);
      }
      if (!kept_in.empty()) candidates.swap(kept_in);
    } else if (level_pre_prune_ratio > 0.0 && options.num_matches > 1 &&
               candidates.size() > 1) {
      double best_in = 0.0;
      for (const Candidate& c : candidates)
        best_in = std::max(best_in, c.score);
      const size_t min_keep = std::min(
          candidates.size(), static_cast<size_t>(options.num_matches) + 2);
      std::vector<Candidate> kept_in, dropped;
      kept_in.reserve(candidates.size());
      dropped.reserve(candidates.size());
      for (const Candidate& c : candidates) {
        if (c.score >= level_pre_prune_ratio * best_in)
          kept_in.push_back(c);
        else
          dropped.push_back(c);
      }
      if (kept_in.size() < min_keep) {
        std::sort(dropped.begin(), dropped.end(),
                  [](const Candidate& a, const Candidate& b) {
                    return a.score > b.score;
                  });
        const size_t need = min_keep - kept_in.size();
        for (size_t i = 0; i < need && i < dropped.size(); ++i)
          kept_in.push_back(dropped[i]);
      }
      if (!kept_in.empty()) candidates.swap(kept_in);
    }
    const ModelLevel* level_override =
        level == 0 && candidates.size() > 4 &&
                !model.fast_level0.points.empty()
            ? &model.fast_level0 : nullptr;
    prepare_candidates_tiles(level, candidates, false);
    const double step = static_cast<double>(1 << level);
    const auto level_begin = std::chrono::steady_clock::now();
    const double angle_step =
        eff_base_angle_step * static_cast<double>(1 << level);
    static const int env_field_scale = [] {
      const char* env = std::getenv("SM_FIELD_SCALE");
      if (env == nullptr) return -1;
      return std::atoi(env) != 0 ? 1 : 0;
    }();
    const bool gn_refines_scale =
        uniform_scale && (env_field_scale < 0 || env_field_scale != 0);
    const bool skip_level_scale = gn_refines_scale && !options.retry_dense_scale;
    const double level_scale_step =
        (uniform_scale && !skip_level_scale) ? uniform_level_scale_step(level) : 0.0;
    const double level_scale_radius =
        (uniform_scale && !skip_level_scale) ? uniform_level_scale_radius(level) : 0.0;
    // Candidates are independent, so the refinement is spread over the workers
    // exactly like the coarse sweep.
    auto refine_slice = [&](int begin, int end) {
      std::vector<Candidate> local;
      for (int i = begin; i < end; ++i) {
        // Position and angle windows around a candidate, in units of the level's
        // step. SM_REFINE_POS / SM_REFINE_ANGLE shrink them for a cost measurement:
        // each unit of each window costs (2u+1)^2 * (2v+1) score evaluations per
        // candidate per level, which is what the levels stage spends its time on.
        static const double position_units = [] {
          const char* env = std::getenv("SM_REFINE_POS");
          const double parsed = env == nullptr ? 1.0 : std::atof(env);
          return parsed > 0.0 ? parsed : 1.0;
        }();
        static const double angle_units = [] {
          const char* env = std::getenv("SM_REFINE_ANGLE");
          const double parsed = env == nullptr ? 1.0 : std::atof(env);
          return parsed > 0.0 ? parsed : 1.0;
        }();
        // The scale radius must follow whichever scaling the search uses: with aniso
        // enabled options.scale_step is 0 and the aniso steps carry the information,
        // otherwise the refinement would leave the scales on the coarse grid.
        const double scale_step_effective =
            aniso ? std::max(options.row_scale_step, options.col_scale_step)
                  : (uniform_scale ? level_scale_step : options.scale_step);
        // A level-appropriate prune: proportional to the level's own expected score
        // deficit, so the user's threshold only decides acceptance, never which
        // candidate survives to be refined further.
        // A flat floor at every intermediate level: the threshold independence comes
        // from this value being CONSTANT, not from a level-shaped formula, and a flat
        // floor prunes harder (measured faster than the level-shaped variant).
        const double level_prune = level == 0 ? 0.0 : search_floor;
        // Diagnostic ablation: skip the per-candidate window search, leaving the level
        // loop and the suppression, so each level's time can be split between "refining
        // candidates" and everything else.
        static const int level_ablate = [] {
          const char* env = std::getenv("SM_LEVEL_ABLATE");
          return env == nullptr ? 0 : std::atoi(env);
        }();
        Candidate best;
        if (level_ablate == 1) {
          best = candidates[static_cast<size_t>(i)];
        } else {
          const bool widen_top_win =
              level == top - 1 &&
              ((model.from_contour && uniform_scale) ||
               (!model.from_contour &&
                static_cast<size_t>(scene_width) * scene_height >= 8000000));
          best = refine_candidate(
              model, scene, level, candidates[static_cast<size_t>(i)],
              search_floor,
              (widen_top_win ? 2.0 * position_units : position_units) * step,
              (widen_top_win ? 2.0 * angle_units : angle_units) * angle_step,
              angle_step,
              uniform_scale ? level_scale_radius : scale_step_effective,
              scale_step_effective, aniso, level_prune,
              aniso ? options.row_scale_min : options.scale_min,
              aniso ? options.row_scale_max : options.scale_max,
              aniso ? options.col_scale_min : options.scale_min,
              aniso ? options.col_scale_max : options.scale_max,
              level_override);
        }
        if (best.score > 0) local.push_back(best);
      }
      return local;
    };
    std::vector<Candidate> refined;
    const int n_cands = static_cast<int>(candidates.size());
    const int n_th_lv = worker_threads();
    static const double pos_u_lv = [] {
      const char* env = std::getenv("SM_REFINE_POS");
      const double parsed = env == nullptr ? 1.0 : std::atof(env);
      return parsed > 0.0 ? parsed : 1.0;
    }();
    static const double ang_u_lv = [] {
      const char* env = std::getenv("SM_REFINE_ANGLE");
      const double parsed = env == nullptr ? 1.0 : std::atof(env);
      return parsed > 0.0 ? parsed : 1.0;
    }();
    static const int lv_ablate_outer = [] {
      const char* env = std::getenv("SM_LEVEL_ABLATE");
      return env == nullptr ? 0 : std::atoi(env);
    }();
    static const bool lv_nearest_outer = [] {
      const char* env = std::getenv("SM_LEVEL_NEAREST");
      return env != nullptr && std::atoi(env) != 0;
    }();
    const double sc_step_eff =
        aniso ? std::max(options.row_scale_step, options.col_scale_step)
              : options.scale_step;

    if (n_th_lv > 1 && n_cands > 0 && n_cands < n_th_lv &&
        sc_step_eff <= 0.0 && lv_ablate_outer == 0 && !lv_nearest_outer) {
      // Fine-grained 2D parallelization over (candidate, row_offset, col_offset) when few candidates remain:
      // engages all 12 cores at Level 1 & Level 0 while preserving exact evaluation values and tie-breaking order!
      const double lv_prune = level == 0 ? 0.0 : search_floor;
      const bool widen_top_lv =
          level == top - 1 && !model.from_contour &&
          static_cast<size_t>(scene_width) * scene_height >= 8000000;
      const double pos_rad = (widen_top_lv ? 2.0 * pos_u_lv : pos_u_lv) * step;
      const double ang_rad = (widen_top_lv ? 2.0 * ang_u_lv : ang_u_lv) * angle_step;
      struct CandGrid {
        std::vector<double> rows;
        std::vector<double> cols;
        std::vector<double> angs;
        std::vector<double> cos_a;
        std::vector<double> sin_a;
        double seed_score = -1.0;
      };
      std::vector<CandGrid> grids(static_cast<size_t>(n_cands));
      struct CellTask {
        int cid;
        int ri;
        int ci;
      };
      std::vector<CellTask> tasks;
      tasks.reserve(static_cast<size_t>(n_cands) * 16);
      for (int i = 0; i < n_cands; ++i) {
        const Candidate& sd = candidates[static_cast<size_t>(i)];
        CandGrid& g = grids[static_cast<size_t>(i)];
        for (double r = sd.row - pos_rad; r <= sd.row + pos_rad; r += step)
          g.rows.push_back(r);
        for (double c = sd.column - pos_rad; c <= sd.column + pos_rad; c += step)
          g.cols.push_back(c);
        for (double a = sd.angle - ang_rad; a <= sd.angle + ang_rad; a += angle_step) {
          g.angs.push_back(a);
          g.cos_a.push_back(std::cos(a));
          g.sin_a.push_back(std::sin(a));
        }
        for (int ri = 0; ri < static_cast<int>(g.rows.size()); ++ri) {
          for (int ci = 0; ci < static_cast<int>(g.cols.size()); ++ci) {
            tasks.push_back({i, ri, ci});
          }
        }
      }
      // Evaluate seed scores first so every cell enjoys at least `max(seed_score, lv_prune)` early-exit bar!
      parallel_for(n_cands, [&](int b, int e) {
        for (int i = b; i < e; ++i) {
          const Candidate& sd = candidates[static_cast<size_t>(i)];
          grids[static_cast<size_t>(i)].seed_score = score_at_aniso(
              model, scene, level, std::cos(sd.angle), std::sin(sd.angle),
              sd.row_scale, sd.col_scale, sd.row, sd.column, lv_prune,
              level_override);
        }
      });
      struct CellBest {
        double score = -1.0;
        int best_ai = -1;
      };
      const int n_tasks = static_cast<int>(tasks.size());
      std::vector<CellBest> cell_out(static_cast<size_t>(n_tasks));
      std::atomic<int> next_cell{0};
      parallel_for(std::min(n_th_lv, n_tasks), [&](int, int) {
        while (true) {
          const int tid = next_cell.fetch_add(1, std::memory_order_relaxed);
          if (tid >= n_tasks) break;
          const CellTask& ct = tasks[static_cast<size_t>(tid)];
          const Candidate& sd = candidates[static_cast<size_t>(ct.cid)];
          const CandGrid& g = grids[static_cast<size_t>(ct.cid)];
          const double r = g.rows[static_cast<size_t>(ct.ri)];
          const double c = g.cols[static_cast<size_t>(ct.ci)];
          double loc_best = std::max(g.seed_score, lv_prune);
          CellBest cb;
          for (int ai = 0; ai < static_cast<int>(g.angs.size()); ++ai) {
            const double ang = g.angs[static_cast<size_t>(ai)];
            if (std::fabs(r - sd.row) < 1e-12 &&
                std::fabs(c - sd.column) < 1e-12 &&
                std::fabs(ang - sd.angle) < 1e-12) {
              continue;
            }
            const double sc = score_at_aniso(
                model, scene, level, g.cos_a[static_cast<size_t>(ai)],
                g.sin_a[static_cast<size_t>(ai)], sd.row_scale, sd.col_scale,
                r, c, loc_best, level_override);
            if (sc > cb.score && sc > loc_best) {
              cb.score = sc;
              cb.best_ai = ai;
              loc_best = sc;
            }
          }
          cell_out[static_cast<size_t>(tid)] = cb;
        }
      });
      int cursor = 0;
      for (int i = 0; i < n_cands; ++i) {
        const Candidate& sd = candidates[static_cast<size_t>(i)];
        const CandGrid& g = grids[static_cast<size_t>(i)];
        Candidate best = sd;
        best.score = g.seed_score;
        const int n_cells =
            static_cast<int>(g.rows.size() * g.cols.size());
        for (int k = 0; k < n_cells; ++k) {
          const CellTask& ct = tasks[static_cast<size_t>(cursor + k)];
          const CellBest& cb = cell_out[static_cast<size_t>(cursor + k)];
          if (cb.best_ai >= 0 && cb.score > best.score) {
            best.score = cb.score;
            best.row = g.rows[static_cast<size_t>(ct.ri)];
            best.column = g.cols[static_cast<size_t>(ct.ci)];
            best.angle = g.angs[static_cast<size_t>(cb.best_ai)];
          }
        }
        cursor += n_cells;
        if (lv_prune > 0.0 && best.score < lv_prune) best.score = -1.0;
        if (best.score > 0) refined.push_back(best);
      }
    } else if (n_th_lv > 1 && n_cands >= n_th_lv) {
      std::vector<std::vector<Candidate>> slot_out(static_cast<size_t>(n_cands));
      std::atomic<int> next_c{0};
      parallel_for(std::min(n_th_lv, n_cands), [&](int, int) {
        while (true) {
          const int cid = next_c.fetch_add(1, std::memory_order_relaxed);
          if (cid >= n_cands) break;
          slot_out[static_cast<size_t>(cid)] = refine_slice(cid, cid + 1);
        }
      });
      for (auto& part : slot_out) {
        if (!part.empty()) refined.insert(refined.end(), part.begin(), part.end());
      }
    } else {
      for (auto& part : parallel_chunks(n_cands, refine_slice))
        refined.insert(refined.end(), part.begin(), part.end());
    }
    suppress(refined, 2.0 * step, 2.0 * angle_step,
             static_cast<size_t>(level_candidates),
             cluster_quota_rad, multi_cluster_quota ? 6 : 0,
             level_cluster_cap,
             uniform_scale ? 2.0 * level_scale_step : 0.0);
    // NOTE: score-based pruning between levels was measured and REJECTED: it cut
    // the levels stage from 14.6 ms to 8.3 ms but the sub-pixel stage is
    // pose-dependent, so the total stayed at 36-38 ms against a 35 ms baseline,
    // and it changed the shipped pair's second instance.
    candidates.swap(refined);
    if (std::getenv("SM_TIMING") != nullptr) {
      const double level_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - level_begin)
                                  .count();
      std::fprintf(stderr, "  level %d report: candidates=%zu kept=%zu step=%.1f ms=%.1f\n",
                   level, candidates.size(), refined.size(), step, level_ms);
    }
    if (candidates.empty()) break;
  }
  clock.lap(&clock.levels);

  // --- final suppression by score and overlap ------------------------------
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  std::vector<Candidate> accepted;
  // With SM_SCORE_HALCON=1 the acceptance decision uses the same criterion as the reported
  // score: the search's internals keep the mean of cosines (the better objective to
  // optimise), but what is compared against min_score is the value HALCON's semantics
  // produce. Without this the detection counts stay at 25 of 28 while the reported score
  // already matches.
  static const bool accept_under_criterion = [] {
    // DEFAULT ON: the criterion the oracle identified (a point counts when an edge is
    // present at the model's own min_contrast and the direction agrees) is what makes the
    // reported score match HALCON's to 0.0084 and the golden detection counts match 28 of 28,
    // while leaving the pose and the synthetic accuracy bit-identical -- and it is 1.5 ms
    // FASTER, because the stricter acceptance refines fewer candidates. SM_SCORE_HALCON=0
    // restores the plain mean of cosines for comparison.
    const char* env = std::getenv("SM_SCORE_HALCON");
    return env == nullptr || std::atoi(env) != 0;
  }();
  static const bool soft_crit_check = [] {
    const char* env = std::getenv("SM_SOFT_CRITERION");
    return env != nullptr && std::atoi(env) != 0;
  }();
  static const bool eval_crit_check = [] {
    const char* env = std::getenv("SM_CRITERION_EVALUATED");
    return env != nullptr && std::atoi(env) != 0;
  }();
  for (const Candidate& candidate : candidates) {
    bool duplicate = false;
    if (overlap_radius > 0) {
      for (const Candidate& other : accepted) {
        if ((uniform_scale || aniso) &&
            std::max(std::fabs(other.row_scale - candidate.row_scale),
                     std::fabs(other.col_scale - candidate.col_scale)) >
                (uniform_scale ? 2.0 * uniform_level_scale_step(0)
                               : 2.0 * std::max(options.row_scale_step,
                                                options.col_scale_step)))
          continue;
        // For near-symmetric parts (e.g. 90°/180° rotational symmetry), do not let a
        // slightly-higher pre-refinement angle suppress a distinct orientation at the
        // same position; both survive into sub-pixel refinement and final OBB NMS
        // picks the true higher-scoring orientation.
        if (std::fabs(std::remainder(other.angle - candidate.angle, 2.0 * kPi)) > 0.35)
          continue;
        if (obb_overlaps(other.row, other.column, other.angle,
                         other.row_scale, other.col_scale,
                         candidate.row, candidate.column, candidate.angle,
                         candidate.row_scale, candidate.col_scale)) {
          duplicate = true;
          break;
        }
      }
    }
    if (duplicate) continue;
    static const double accept_prefilter = [] {
      const char* env = std::getenv("SM_ACCEPT_PREFILTER");
      const double parsed = env == nullptr ? 1.3 : std::atof(env);
      return parsed > 0.0 ? parsed : 1.3;
    }();
    if (accept_under_criterion && !soft_crit_check && !eval_crit_check &&
        level_zero_ablate != 2 &&
        candidate.score + 1e-4 < accept_prefilter * options.min_score) {
      continue;
    }
    if (accept_under_criterion &&
        scene.lazy_tiles_enabled && !model.levels.empty()) {
      const auto box = compute_rotated_candidate_box(
          model.levels[0], candidate.row, candidate.column, candidate.angle,
          candidate.row_scale, candidate.col_scale, 0.05, 0.1, 16);
      const int b1[1][4] = {{box[0], box[1], box[2], box[3]}};
      ensure_scene_level_rois(scene, 0, b1, 1, false);
    }
    const double acceptance_score =
        accept_under_criterion
            ? score_under_halcon_criterion(model, scene, 0, candidate.row,
                                           candidate.column, candidate.angle,
                                           candidate.row_scale, candidate.col_scale)
            : candidate.score;
    const bool pre_refine_slack =
        (options.sub_pixel != SM_SUBPIXEL_NONE) &&
        (uniform_scale || aniso || floor_override > 0.0);
    const double acceptance_floor =
        (uniform_scale || aniso)
            ? std::max(0.0, options.min_score -
                                (model.from_contour ? 0.20 : 0.08))
            : (pre_refine_slack
                   ? std::max(0.0, options.min_score - 0.10)
                   : options.min_score);
    if (acceptance_score < acceptance_floor) continue;
    accepted.push_back(candidate);
    const size_t accepted_limit = (uniform_scale || aniso)
        ? static_cast<size_t>(std::max(options.num_matches > 0
                                          ? options.num_matches * 4 : 16, 8))
        : (options.num_matches > 0
               ? static_cast<size_t>(std::max(options.num_matches * 2,
                                              options.num_matches + 2))
               : std::numeric_limits<size_t>::max());
    if (accepted.size() >= accepted_limit)
      break;
  }
  if (had_accepted != nullptr && !uniform_scale && !aniso)
    *had_accepted = !accepted.empty();

  results.reserve(accepted.size());
  // Diagnostic, printed only under SM_TIMING and changing no behaviour: how many candidates actually reach
  // the refinement. The per-candidate cost of the sub-pixel stage could not be established from the trace,
  // because the `level N report` counts belong to the LEVELS stage and evaluations are all attributed to the
  // coarse sweep. Two attempts to infer this number from nearby evidence gave 1-2 (from a comment at the
  // prune) and 20 (from the level reports), which differ by ten times in what they imply about the pruning.
  if (std::getenv("SM_TIMING") != nullptr)
    std::fprintf(stderr,
                 "  accepted candidates: %zu of %zu survivors, refine_best calls=%ld\n",
                 accepted.size(), candidates.size(), g_refine_best_calls.load());
  if (!accepted.empty()) {
    // Pre-populate Level-0 gx, gy, and mag tiles for all accepted candidates BEFORE parallel workers run!
    prepare_candidates_tiles(0, accepted, true);
  }
  // Final sub-pixel refinement, parallel over the accepted candidates.
  auto refine_final = [&](int begin, int end) {
    std::vector<FoundPose> local;
    for (int i = begin; i < end; ++i) {
      const Candidate& candidate = accepted[static_cast<size_t>(i)];
      // Prune before refining. The sub-pixel stage dominates the run time (measured: level 3
      // 0.7 + level 2 0.5 + level 1 0.8 + level 0 1.7 + sub-pixel about 4.3 ms of an 8.35 ms
      // find) and the timing trace showed a SECOND candidate being refined through its whole
      // schedule and then rejected by the acceptance criterion (0.39 against min_score 0.5).
      // When the criterion is in use its value at the unrefined pose is the same quantity the
      // acceptance compares, so candidates that cannot pass can be dropped before the
      // refinement instead of after it. The slack below is pruning, not accuracy: a candidate
      // the refinement could lift over the bar is kept.
      // Note: when accept_under_criterion is true, candidates entering `accepted`
      // already passed `acceptance_score >= options.min_score` right above, so re-evaluating
      // `early < options.min_score * prune_ratio` (with prune_ratio <= 1.0) is provably redundant.
      static const bool prune_before_refine = [] {
        const char* env = std::getenv("SM_PRUNE_BEFORE_REFINE");
        return env == nullptr || std::atoi(env) != 0;
      }();
      static const double prune_ratio = [] {
        const char* env = std::getenv("SM_PRUNE_RATIO");
        const double parsed = env == nullptr ? 0.9 : std::atof(env);
        return parsed > 0.0 ? parsed : 0.9;
      }();
      if (prune_before_refine && accept_under_criterion && prune_ratio > 1.0) {
        const double early = score_under_halcon_criterion(
            model, scene, 0, candidate.row, candidate.column, candidate.angle,
            candidate.row_scale, candidate.col_scale);
        if (early < options.min_score * prune_ratio) continue;
      }
      Candidate final_pose = candidate;
      // Diagnostic ablation: skip the refinement entirely, leaving the stage's setup
      // (transform construction, correspondence caches) to be measured on its own.
      static const int subpixel_ablate = [] {
        const char* env = std::getenv("SM_SUBPIXEL_ABLATE");
        return env == nullptr ? 0 : std::atoi(env);
      }();
      if (subpixel_ablate == 1) {
        if ((uniform_scale || aniso) && final_pose.score < options.min_score)
          continue;
        FoundPose pose;
        pose.row = final_pose.row;
        pose.column = final_pose.column;
        pose.angle = final_pose.angle;
        pose.score = final_pose.score;
        pose.scale = 1.0;
        pose.row_scale = 1.0;
        pose.col_scale = 1.0;
        local.push_back(pose);
        continue;
      }
      const double final_scale_hint =
          options.retry_dense_scale
              ? 0.0
              : (uniform_scale
                     ? std::min(options.scale_step, 0.02)
                     : (options.scale_step > 0
                            ? options.scale_step
                            : std::max(options.row_scale_step,
                                       options.col_scale_step)));
      if (options.sub_pixel == SM_SUBPIXEL_LEAST_SQUARES)
        if (refine_mode_is_score())
        final_pose = refine_score(model, scene, candidate, 12);
      else if (refine_mode_is_auto())
        final_pose = refine_auto(model, scene, candidate, final_scale_hint);
      else if (refine_mode_is_hybrid())
        final_pose = refine_best(model, scene,
                                 refine_score(model, scene, candidate, 12), 8,
                                 final_scale_hint);
      else {
        static const int gn_iters = [] {
          const char* env = std::getenv("SM_GN_ITERS");
          const int parsed = env == nullptr ? 6 : std::atoi(env);
          return parsed > 0 ? parsed : 6;
        }();
        final_pose = refine_best(model, scene, candidate, gn_iters, final_scale_hint);
      }
      else if (options.sub_pixel == SM_SUBPIXEL_INTERPOLATION)
        final_pose = refine_interpolation(model, scene, candidate, 6);
      if (uniform_scale) {
        const double scale = std::clamp(
            0.5 * (final_pose.row_scale + final_pose.col_scale),
            options.scale_min, options.scale_max);
        final_pose.row_scale = scale;
        final_pose.col_scale = scale;
        final_pose.scale = scale;
      } else if (aniso) {
        final_pose.row_scale = std::clamp(final_pose.row_scale,
                                          options.row_scale_min,
                                          options.row_scale_max);
        final_pose.col_scale = std::clamp(final_pose.col_scale,
                                          options.col_scale_min,
                                          options.col_scale_max);
        final_pose.scale =
            std::sqrt(final_pose.row_scale * final_pose.col_scale);
      }
      // The reported score uses the criterion the oracle identified; the search above never
      // saw it. DEFAULT ON, like the acceptance below: this is what makes the reported score
      // match HALCON's to 0.0084 (against 0.082 for the mean of cosines) with the pose and the
      // synthetic accuracy bit-identical. SM_SCORE_HALCON=0 restores the mean for comparison.
      static const bool report_criterion = [] {
        const char* env = std::getenv("SM_SCORE_HALCON");
        return env == nullptr || std::atoi(env) != 0;
      }();
      if (report_criterion)
        final_pose.score = score_under_halcon_criterion(
            model, scene, 0, final_pose.row, final_pose.column, final_pose.angle,
            final_pose.row_scale, final_pose.col_scale);
      if ((uniform_scale || aniso || floor_override > 0.0) &&
          final_pose.score < options.min_score)
        continue;
      FoundPose pose;
      pose.row = final_pose.row;
      pose.column = final_pose.column;
      pose.angle = final_pose.angle;
      pose.score = final_pose.score;
      pose.scale = std::sqrt(final_pose.row_scale * final_pose.col_scale);
      pose.row_scale = final_pose.row_scale;
      pose.col_scale = final_pose.col_scale;
      local.push_back(pose);
    }
    return local;
  };
  if (accepted.size() <= 4) {
    // Run accepted candidates sequentially on the calling thread so extract_edges_roi,
    // build_dt_features_patch, and refine_field_gn each engage ALL 12 worker threads in L2 cache!
    results = refine_final(0, static_cast<int>(accepted.size()));
  } else {
    for (auto& part : parallel_chunks(static_cast<int>(accepted.size()), refine_final))
      results.insert(results.end(), part.begin(), part.end());
  }
  clock.lap(&clock.subpixel);

  // The overlap suppression earlier compared COARSE scores, so in a flat basin the
  // surviving pose is not necessarily the one that refines best (measured on the
  // shipped pair: the coarse winner refined to 0.906533 while a neighbour inside the
  // same radius refined to 0.908822). De-duplicate again on the FINAL scores so the
  // better pose wins regardless of the coarse ordering.
  if (overlap_radius > 0.0 && results.size() > 1) {
    std::sort(results.begin(), results.end(),
              [](const FoundPose& a, const FoundPose& b) {
                return a.score > b.score;
              });
    std::vector<FoundPose> unique;
    unique.reserve(results.size());
    for (const FoundPose& pose : results) {
      bool duplicate = false;
      for (const FoundPose& kept : unique) {
        if (obb_overlaps(kept.row, kept.column, kept.angle,
                         kept.row_scale, kept.col_scale,
                         pose.row, pose.column, pose.angle,
                         pose.row_scale, pose.col_scale)) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) unique.push_back(pose);
    }
    if (unique.size() != results.size()) results.swap(unique);
  }
  if (!results.empty()) {
    std::sort(results.begin(), results.end(),
              [](const FoundPose& a, const FoundPose& b) {
                return a.score > b.score;
              });
    if (options.num_matches > 0 &&
        results.size() > static_cast<size_t>(options.num_matches))
      results.resize(static_cast<size_t>(options.num_matches));
    if (had_accepted != nullptr && (uniform_scale || aniso))
      *had_accepted = !results.empty();
  }

  clock.report();
  // Printed here rather than before the refinement loop: the earlier print reads zero because the
  // refinement has not run yet, which led to the false conclusion that refine_best was never called.
  if (std::getenv("SM_TIMING") != nullptr)
    std::fprintf(stderr, "  refine_best calls=%ld at return\n", g_refine_best_calls.load());
  // model.cpp:1789 defines this and nothing ever called it, so the exact hit counts of the
  // three scoring paths (simd_ok / simd_reject / scalar) were never reported. They answer
  // "which path is taken" by counting, instead of by sampling the stack.
  if (std::getenv("SM_TIMING") != nullptr) sm::print_simd_stats();
  // How much the level-0 transforms are actually read, against the ~175 ms it costs to build them. This is the
  // trade the round has to settle: a million reads justify a full-resolution transform, a few thousand do not.
  if (std::getenv("SM_NN_COUNT") != nullptr)
    std::fprintf(stderr,
                 "  distance/feature reads: nearest_edge_distance_squared=%ld (nn_distance taps=%ld) "
                 "nn_objective_simd=%ld calls / %ld points, nn_nearest taps=%ld\n",
                 g_nn_dist_calls.load(), g_nn_dt_taps.load(), g_nn_simd_calls.load(),
                 g_nn_simd_points.load(), g_nn_feature_taps.load());
  return results;
}

std::vector<FoundPose> find_shape_model(const ShapeModel& model,
                                        const ScenePyramid& scene,
                                        const FindOptions& options) {
  const char* floor_env = std::getenv("SM_SEARCH_FLOOR");
  const bool aniso =
      (options.row_scale_step > 0.0 && options.row_scale_max > options.row_scale_min) ||
      (options.col_scale_step > 0.0 && options.col_scale_max > options.col_scale_min);
  const bool uniform_scale = !aniso && options.scale_step > 0.0 && options.scale_max > options.scale_min;
  const bool forced_two_level =
      !aniso && !uniform_scale && model.num_levels() >= 2 &&
      (options.num_levels == 0 || options.num_levels >= 3) &&
      !model.levels.empty() &&
      std::min(model.levels[0].width, model.levels[0].height) < 140;
  bool had_accepted = false;
  std::vector<FoundPose> results =
      find_shape_model_impl(model, scene, options, 0.0, &had_accepted);
  bool retried_with_lower_floor = false;
  const size_t scene_px_total =
      scene.images.empty()
          ? 0
          : static_cast<size_t>(scene.images[0].width) * scene.images[0].height;
  if (results.empty() && !had_accepted && floor_env == nullptr &&
      !(model.from_contour && !uniform_scale && !aniso &&
        model.metric == SM_METRIC_USE_POLARITY &&
        ((!model.levels.empty() &&
          std::min(model.levels[0].width, model.levels[0].height) < 140) ||
         scene_px_total >= 16000000))) {
    const double floor_cap = 0.5;
    const double search_floor = std::min(options.min_score, floor_cap);
    const double retry_floor =
        std::min(options.min_score,
                 std::clamp(options.min_score - 0.25, 0.22, 0.42));
    const bool allow_auto_retry =
        (model.contrast == 0.0 && model.min_contrast == 0.0) ||
        (!model.from_contour && !uniform_scale && !aniso &&
         options.greediness > 0.55);
    if (allow_auto_retry &&
        (search_floor > retry_floor + 1e-9 || options.greediness > 0.65)) {
      // Adaptive blur / partial-occlusion rescue pass: relax internal coarse
      // pruning floor and greediness while keeping the final acceptance
      // threshold strictly at options.min_score (zero extra FP on negatives).
      FindOptions retry_opts = options;
      if (retry_opts.greediness > 0.55) {
        retry_opts.greediness = std::max(0.45, retry_opts.greediness - 0.30);
      }
      // Keep the rescue retry lightweight even when num_matches == 0 so a
      // genuine 0-hit negative does not flood coarse NMS / level refinement
      // with 256+ junk candidates.
      retry_opts.candidates_per_level = std::min(retry_opts.candidates_per_level, 24);
      if (retry_opts.num_matches == 0) {
        retry_opts.num_matches = 8;
      }
      results = find_shape_model_impl(model, scene, retry_opts, retry_floor, nullptr);
      retried_with_lower_floor = true;
    }
  }
  // Phase 2: 0-hit coarse-angle fallback. The default sweep uses a 2.2x sparse
  // angle step (about 9% fewer sweep angles) to shorten the coarse stage; if
  // that leaves no accepted pose, redo the search once with the dense 2.0x
  // angle step. Only empty-result paths pay for the denser sweep.
  if (results.empty() && !options.dense_sweep_angles) {
    FindOptions dense_opts = options;
    dense_opts.dense_sweep_angles = true;
    results = find_shape_model_impl(model, scene, dense_opts, 0.0, &had_accepted);
  }
  static const int env_field_scale = [] {
    const char* env = std::getenv("SM_FIELD_SCALE");
    if (env == nullptr) return -1;
    return std::atoi(env) != 0 ? 1 : 0;
  }();
  const bool gn_scale_fast_path =
      uniform_scale && (env_field_scale < 0 || env_field_scale != 0);
  if (results.empty() && gn_scale_fast_path && !options.retry_dense_scale) {
    FindOptions scale_opts = options;
    scale_opts.retry_dense_scale = true;
    results = find_shape_model_impl(model, scene, scale_opts, 0.0, &had_accepted);
  }
  if (retried_with_lower_floor && model.from_contour && !uniform_scale && !aniso &&
      model.metric == SM_METRIC_USE_POLARITY) {
    std::vector<FoundPose> structurally_valid;
    structurally_valid.reserve(results.size());
    for (const FoundPose& pose : results) {
      if (contour_structure_score(model, scene, pose.row, pose.column,
                                  pose.angle, pose.row_scale, pose.col_scale) >= 0.0)
        structurally_valid.push_back(pose);
    }
    results.swap(structurally_valid);
  }
  if (!results.empty() || !model.from_contour ||
      model.metric != SM_METRIC_USE_POLARITY)
    return results;

  // Studio contour models keep their normal polarity search byte-for-byte as
  // the first path.  Only an empty result enters this local-polarity retry.
  // For wide multi-scale contour sweeps (e.g. 0.5-2.0x) or megapixel scenes
  // (>= 8MP), skip the redundant unsigned fallback on 0-hit negatives so
  // worst-case latency stays strictly under 50 ms.
  if ((uniform_scale && (options.scale_max - options.scale_min) > 0.25) || aniso ||
      scene_px_total >= 8000000)
    return results;

  ShapeModel fallback = model;
  fallback.metric = SM_METRIC_IGNORE_LOCAL_POLARITY;
  FindOptions fallback_options = options;
  const bool fallback_two_level = forced_two_level || options.num_levels == 2;
  fallback_options.min_score = std::min(options.min_score, 0.42);
  fallback_options.num_matches =
      std::max(options.num_matches, fallback_two_level ? 16 : 8);
  fallback_options.candidates_per_level =
      std::max(options.candidates_per_level, 40);
  fallback_options.sub_pixel = SM_SUBPIXEL_NONE;
  std::vector<FoundPose> validated;
  const auto search_and_validate = [&] {
    const auto local = find_shape_model_impl(fallback, scene, fallback_options,
                                             fallback_options.min_score, nullptr);
    for (size_t local_index = 0; local_index < local.size(); ++local_index) {
      FoundPose pose = local[local_index];
      bool rescued = false;
      double structure = contour_structure_score(
          fallback, scene, pose.row, pose.column, pose.angle,
          pose.row_scale, pose.col_scale);
      if (structure < 0.0 &&
          ((!uniform_scale && !aniso && local_index < 2 && pose.score >= 0.42) ||
           ((uniform_scale || aniso) && local_index < 2 && pose.score >= 0.48))) {
        Candidate rescue_seed;
        rescue_seed.row = pose.row;
        rescue_seed.column = pose.column;
        rescue_seed.angle = pose.angle;
        rescue_seed.score = pose.score;
        rescue_seed.scale = pose.scale;
        rescue_seed.row_scale = pose.row_scale;
        rescue_seed.col_scale = pose.col_scale;
        const double final_scale_hint =
            uniform_scale ? std::min(options.scale_step, 0.02)
                          : (options.scale_step > 0 ? options.scale_step
                              : std::max(options.row_scale_step, options.col_scale_step));
        Candidate rescued_pose = refine_field_gn(fallback, scene, rescue_seed, 8, final_scale_hint);
        // Only invoke expensive NN-DT rescue if GN made plausible progress
        // (avoids wasting ~5ms building DT patches on pure background clutter).
        if (contour_structure_score(fallback, scene, rescued_pose.row, rescued_pose.column,
                                    rescued_pose.angle, rescued_pose.row_scale,
                                    rescued_pose.col_scale) < 0.0 &&
            rescued_pose.score >= 0.45) {
          static thread_local NnSpatialPatch rescue_patch;
          const auto box = compute_rotated_candidate_box(
              fallback.levels[0], rescue_seed.row, rescue_seed.column,
              rescue_seed.angle, rescue_seed.row_scale, rescue_seed.col_scale,
              0.10, 0.05, 24);
          build_nn_spatial_patch(scene, box[0], box[1], box[2], box[3],
                                 &rescue_patch, &fallback.levels[0],
                                 &rescue_seed);
          rescued_pose = refine_distance_nn_patch(
              fallback, scene, rescue_patch, rescue_seed, 8, final_scale_hint);
          rescued_pose = refine_field_gn(fallback, scene, rescued_pose, 8, final_scale_hint);
        }
        if (uniform_scale) {
          rescued_pose.scale = std::clamp(0.5 * (rescued_pose.row_scale + rescued_pose.col_scale),
                                          options.scale_min, options.scale_max);
          rescued_pose.row_scale = rescued_pose.col_scale = rescued_pose.scale;
        } else if (aniso) {
          rescued_pose.row_scale = std::clamp(rescued_pose.row_scale, options.row_scale_min,
                                              options.row_scale_max);
          rescued_pose.col_scale = std::clamp(rescued_pose.col_scale, options.col_scale_min,
                                              options.col_scale_max);
          rescued_pose.scale = std::sqrt(rescued_pose.row_scale * rescued_pose.col_scale);
        }
        pose.row = rescued_pose.row;
        pose.column = rescued_pose.column;
        pose.angle = rescued_pose.angle;
        pose.scale = rescued_pose.scale;
        pose.row_scale = rescued_pose.row_scale;
        pose.col_scale = rescued_pose.col_scale;
        pose.score = rescued_pose.score;
        structure = contour_structure_score(
            fallback, scene, pose.row, pose.column, pose.angle,
            pose.row_scale, pose.col_scale);
        rescued = structure >= 0.0;
      }
      if (structure < 0.0) continue;
      if (options.sub_pixel != SM_SUBPIXEL_NONE && !rescued) {
        Candidate candidate;
        candidate.row = pose.row;
        candidate.column = pose.column;
        candidate.angle = pose.angle;
        candidate.score = pose.score;
        candidate.scale = pose.scale;
        candidate.row_scale = pose.row_scale;
        candidate.col_scale = pose.col_scale;
        const double final_scale_hint =
            uniform_scale ? std::min(options.scale_step, 0.02)
                          : (options.scale_step > 0 ? options.scale_step
                              : std::max(options.row_scale_step, options.col_scale_step));
        Candidate refined = candidate;
        if (options.sub_pixel == SM_SUBPIXEL_LEAST_SQUARES) {
          if (refine_mode_is_score())
            refined = refine_score(fallback, scene, candidate, 12);
          else if (refine_mode_is_auto())
            refined = refine_auto(fallback, scene, candidate, final_scale_hint);
          else if (refine_mode_is_hybrid())
            refined = refine_best(fallback, scene,
                                  refine_score(fallback, scene, candidate, 12),
                                  8, final_scale_hint);
          else {
            // Try fast direct Gauss-Newton (~0.3ms) first; only fall back to
            // NN-DT patch refine_best (~4ms) if GN fails structure check.
            Candidate gn_pose = refine_field_gn(fallback, scene, candidate, 8, final_scale_hint);
            if (contour_structure_score(fallback, scene, gn_pose.row, gn_pose.column,
                                        gn_pose.angle, gn_pose.row_scale,
                                        gn_pose.col_scale) >= 0.0) {
              refined = gn_pose;
            } else {
              refined = refine_best(fallback, scene, candidate, 8, final_scale_hint);
            }
          }
        } else if (options.sub_pixel == SM_SUBPIXEL_INTERPOLATION) {
          refined = refine_interpolation(fallback, scene, candidate, 6);
        }
        if (uniform_scale) {
          refined.scale = std::clamp(0.5 * (refined.row_scale + refined.col_scale),
                                     options.scale_min, options.scale_max);
          refined.row_scale = refined.col_scale = refined.scale;
        } else if (aniso) {
          refined.row_scale = std::clamp(refined.row_scale, options.row_scale_min,
                                         options.row_scale_max);
          refined.col_scale = std::clamp(refined.col_scale, options.col_scale_min,
                                         options.col_scale_max);
          refined.scale = std::sqrt(refined.row_scale * refined.col_scale);
        }
        pose.row = refined.row;
        pose.column = refined.column;
        pose.angle = refined.angle;
        pose.scale = refined.scale;
        pose.row_scale = refined.row_scale;
        pose.col_scale = refined.col_scale;
        if (contour_structure_score(fallback, scene, pose.row, pose.column,
                                    pose.angle, pose.row_scale, pose.col_scale) < 0.0)
          continue;
      }
      // If the candidate still has strong original polarity, refine with the
      // original objective.  This improves noisy copies without forcing a
      // polarity assumption on genuinely inverted cross-frame edges.
      FoundPose signed_pose = pose;
      auto signed_score = [&](const FoundPose& p) {
        return score_at_aniso(model, scene, 0, std::cos(p.angle), std::sin(p.angle),
                              p.row_scale, p.col_scale, p.row, p.column, 0.0,
                              model.fast_level0.points.empty() ? nullptr : &model.fast_level0);
      };
      double signed_best = signed_score(signed_pose);
      if (signed_best >= 0.35) {
        for (int dr = -4; dr <= 4; dr += 2) for (int dc = -4; dc <= 4; dc += 2)
          for (int da = -4; da <= 4; da += 2) {
            FoundPose trial = pose;
            trial.row += dr; trial.column += dc; trial.angle += da * kPi / 180.0;
            const double score = signed_score(trial);
            if (score > signed_best) { signed_best = score; signed_pose = trial; }
          }
        if (signed_best >= 0.55) {
        for (int iteration = 0; iteration < 8; ++iteration) {
          FoundPose best = signed_pose;
          for (int axis = 0; axis < 3; ++axis) for (int direction : {-1, 1}) {
            FoundPose trial = signed_pose;
            if (axis == 0) trial.row += direction;
            else if (axis == 1) trial.column += direction;
            else trial.angle += direction * kPi / 180.0;
            const double score = signed_score(trial);
            if (score > signed_best) { signed_best = score; best = trial; }
          }
          if (best.row == signed_pose.row && best.column == signed_pose.column && best.angle == signed_pose.angle) break;
          signed_pose = best;
        }
        if (signed_best >= 0.70 &&
            score_at_aniso(model, scene, 0, std::cos(signed_pose.angle),
                           std::sin(signed_pose.angle), signed_pose.row_scale,
                           signed_pose.col_scale, signed_pose.row, signed_pose.column,
                           0.0) >= 0.70 &&
            contour_structure_score(fallback, scene, signed_pose.row,
            signed_pose.column, signed_pose.angle, signed_pose.row_scale, signed_pose.col_scale) >= 0.0)
          pose = signed_pose;
        }
      }
      pose.score = score_local_polarity_ridge(fallback, scene, 0, std::cos(pose.angle),
          std::sin(pose.angle), pose.row_scale, pose.col_scale, pose.row, pose.column);
      if (pose.score + 1e-9 >= options.min_score) {
        validated.push_back(pose);
        // For contour polarity fallback, once a structurally-validated match
        // cleanly clears min_score and caller only wants 1 match (or we hit
        // the cap), stop validating weaker clutter candidates.
        if (options.num_matches > 0 &&
            validated.size() >= static_cast<size_t>(options.num_matches))
          break;
        if (fallback_two_level && validated.size() >= 1 &&
            pose.score >= options.min_score + 0.12)
          break;
      }
    }
  };
  if (forced_two_level) fallback_options.num_levels = 2;
  search_and_validate();
  const int min_dim = model.levels.empty() ? 0 :
      std::min(model.levels[0].width, model.levels[0].height);
  const int prev_levels = fallback_options.num_levels > 0
      ? std::min(fallback_options.num_levels, model.num_levels()) : model.num_levels();
  if (validated.empty() && !forced_two_level && !aniso && !uniform_scale) {
    if (prev_levels >= 4) {
      fallback_options.num_levels = 3;
      search_and_validate();
    }
    if (validated.empty() && min_dim < 180 && model.num_levels() >= 3) {
      fallback_options.num_levels = 2;
      search_and_validate();
    }
  }
  std::sort(validated.begin(), validated.end(),
            [](const FoundPose& a, const FoundPose& b) { return a.score > b.score; });
  if (options.num_matches > 0 && validated.size() > static_cast<size_t>(options.num_matches))
    validated.resize(static_cast<size_t>(options.num_matches));
  return validated;
}

double nn_objective_value(const ShapeModel& model, const ScenePyramid& scene,
                          double row, double column, double angle, double row_scale,
                          double col_scale) {
  ensure_scene_edges(scene);
  if (scene.edge_points.empty() || model.levels.empty() || scene.fields.empty())
    return 1e9;
  ensure_nn_grid(scene);
  constexpr double kGridCell = 2.0;
  const int grid_width = scene.nn_grid_width;
  const int grid_height = scene.nn_grid_height;
  const std::vector<std::vector<int>>& cells = scene.nn_cells;
  const ModelLevel& level = model.levels[0];
  const double cap = 4.0;
  const double cos_a = std::cos(angle), sin_a = std::sin(angle);
  double sum = 0.0;
  int counted = 0;
  for (const ModelPoint& point : level.points) {
    const double px =
        col_scale * (cos_a * point.x + sin_a * point.y) + column;
    const double py =
        row_scale * (-sin_a * point.x + cos_a * point.y) + row;
    if (px < 0.0 || py < 0.0 || px > grid_width * kGridCell ||
        py > grid_height * kGridCell)
      continue;
    const int cx0 = static_cast<int>(px / kGridCell);
    const int cy0 = static_cast<int>(py / kGridCell);
    double best = cap;
    for (int ring = 1; ring <= nn_rings() && best >= cap; ++ring) {
      for (int dy = -ring; dy <= ring; ++dy) {
        for (int dx = -ring; dx <= ring; ++dx) {
          if (std::max(std::abs(dy), std::abs(dx)) != ring) continue;
          const int gx = cx0 + dx, gy = cy0 + dy;
          if (gx < 0 || gy < 0 || gx >= grid_width || gy >= grid_height) continue;
          for (const int index : cells[static_cast<size_t>(gy) * grid_width + gx]) {
            const EdgePoint& target = scene.edge_points[static_cast<size_t>(index)];
            const double dr = target.row - py;
            const double dc = target.col - px;
            const double squared = dr * dr + dc * dc;
            if (squared < best) best = squared;
          }
        }
      }
    }
    sum += best;
    ++counted;
  }
  return counted > 0 ? sum / counted : 1e9;
}

}  // namespace sm






















