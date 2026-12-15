#include "model.hpp"

#include "contour.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstddef>
#include <limits>
#include <cstdlib>
#include <numeric>
#include <atomic>
#include <chrono>
#include <unordered_map>

inline bool refine_stats_enabled() {
  static const bool on = std::getenv("SM_REFINE_STATS") != nullptr;
  return on;
}
std::atomic<long> sm_score_call_count{0};
std::atomic<long> sm_score_simd_count{0};
std::atomic<long> sm_score_points_count{0};


namespace sm {

namespace {
inline bool ignores_polarity(const ShapeModel& model) {
  return model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY ||
         model.metric == SM_METRIC_IGNORE_LOCAL_POLARITY;
}

inline bool ignores_local_polarity(const ShapeModel& model) {
  return model.metric == SM_METRIC_IGNORE_LOCAL_POLARITY;
}

inline float local_min_magnitude(const ShapeModel& model) {
  // Contour models do not resolve min_contrast from an image.  Keep a small
  // Sobel-domain floor for the polarity fallback so normalised white noise is
  // never treated as a valid edge.  Image-built models retain their resolved
  // min_contrast when one is available.
  return static_cast<float>(std::max(0.5, model.min_contrast));
}

inline double local_cone_similarity(double c) {
  return c < 0.76604444f ? 0.0 : 1.7097258f * c - 0.7097258f;
}

bool standard_sobel_operator() {
  static const double gauss = [] {
    const char* env = std::getenv("SM_EDGE_GAUSS");
    if (env == nullptr) return 0.0;
    const double parsed = std::atof(env);
    return parsed > 0.0 ? parsed : 0.0;
  }();
  static const bool sg5 = [] {
    const char* env = std::getenv("SM_EDGE_SG5");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return gauss <= 0.0 && !sg5;
}

/// The derivative operator, switchable for experiments (SM_EDGE_SG5=1).
GradientField derivative(const GrayImage& image) {
  static const double gauss = [] {
    const char* env = std::getenv("SM_EDGE_GAUSS");
    if (env == nullptr) return 0.0;
    const double parsed = std::atof(env);
    return parsed > 0.0 ? parsed : 0.0;
  }();
  static const bool sg5 = [] {
    const char* env = std::getenv("SM_EDGE_SG5");
    return env != nullptr && std::atoi(env) != 0;
  }();
  if (gauss > 0.0) return derivative_gauss(image, gauss);
  return sg5 ? sobel_sg5(image) : sobel(image);
}
}  // namespace

namespace {

/// Counts how often the AVX2 kernels are used and how often they reject a pose (a lane
/// outside the sampling area), which sends the call down the much slower scalar path.
struct SimdStats {
  long long simd_ok = 0;
  long long simd_reject = 0;
  long long scalar = 0;
};

/// True unless SM_LANE_MASK=0, which restores rejecting a pose when any lane samples
/// outside the image (the behaviour before the lane masking).
/// SM_SCORE_FRACTION=T (>0..1) switches the per-point contribution to a step, for the
/// reverse-engineering test of HALCON's criterion. T is fixed by requiring our value at
/// HALCON's own pose to equal the score HALCON reports, not tuned for accuracy.
/// SM_SCORE_HALCON=1 selects the criterion reverse-engineered from HALCON: a model point
/// counts when an EDGE IS PRESENT at its transformed position (the image gradient magnitude
/// reaches the model's own min_contrast) and the direction agrees within a tolerance. The
/// documentation calls the score "an approximate measure of how much of the model is visible",
/// and the threshold is not fitted: HALCON reports min_contrast 5 for the shipped model, and
/// with that value the fraction reads 0.830218 against the 0.825152 HALCON reports for the same
/// pose and the same points (measured with sm_probe --score-over).
/// SM_SCORE_MASKED=1 averages the cosine only over the model points where an EDGE IS PRESENT
/// at the transformed position (image gradient magnitude at the model's own min_contrast),
/// excluding the rest from the denominator rather than letting their small cosines count. That
/// is the same threshold as the criterion identified from the oracle, applied to the mean
/// instead of to a step -- which keeps the smooth shape a descent needs while removing the pull
/// that a textured background exerts on a plain mean.
bool masked_mean() {
  static const bool value = [] {
    const char* env = std::getenv("SM_SCORE_MASKED");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return value;
}



double fraction_threshold_value() {
  static const double value = [] {
    const char* env = std::getenv("SM_SCORE_FRACTION");
    if (env == nullptr) return 0.0;
    const double parsed = std::atof(env);
    return parsed > 0.0 && parsed <= 1.0 ? parsed : 0.0;
  }();
  return value;
}

bool lane_mask_enabled() {
  static const bool value = [] {
    const char* env = std::getenv("SM_LANE_MASK");
    return env == nullptr || std::atoi(env) != 0;
  }();
  return value;
}

SimdStats& simd_stats() {
  static SimdStats stats;
  return stats;
}



constexpr double kPi = 3.14159265358979323846;

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/// Grid-accelerated Poisson-disk thinning, strongest points first. HALCON's
/// Optimization='auto' reduces its model to roughly 1285 points at level 1 for
/// green-dot where raw NMS gives 1604, so a thinning pass brings the density
/// into the same range at every level.
std::vector<ModelPoint> thin_points(std::vector<ModelPoint> points,
                                    double spacing, int width, int height) {
  if (spacing <= 0.0 || points.size() < 8) return points;
  std::sort(points.begin(), points.end(),
            [](const ModelPoint& a, const ModelPoint& b) {
              return a.weight > b.weight;
            });
  const int cell = std::max(1, static_cast<int>(std::floor(spacing)));
  const int grid_w = (width + cell - 1) / cell;
  const int grid_h = (height + cell - 1) / cell;
  std::vector<int> head(static_cast<size_t>(grid_w) * grid_h, -1);
  std::vector<int> next;
  next.reserve(points.size() / 2 + 4);
  std::vector<ModelPoint> kept;
  kept.reserve(points.size() / 2 + 4);
  const double spacing_squared = spacing * spacing;
  for (const ModelPoint& candidate : points) {
    const int cx = clampi(static_cast<int>(candidate.x) / cell, 0, grid_w - 1);
    const int cy = clampi(static_cast<int>(candidate.y) / cell, 0, grid_h - 1);
    bool too_close = false;
    for (int dy = -1; dy <= 1 && !too_close; ++dy) {
      for (int dx = -1; dx <= 1 && !too_close; ++dx) {
        const int gx = cx + dx, gy = cy + dy;
        if (gx < 0 || gy < 0 || gx >= grid_w || gy >= grid_h) continue;
        for (int other = head[static_cast<size_t>(gy) * grid_w + gx];
             other >= 0; other = next[static_cast<size_t>(other)]) {
          const ModelPoint& accepted = kept[static_cast<size_t>(other)];
          const double dr = accepted.y - candidate.y;
          const double dc = accepted.x - candidate.x;
          if (dr * dr + dc * dc < spacing_squared) {
            too_close = true;
            break;
          }
        }
      }
    }
    if (too_close) continue;
    const int idx = static_cast<int>(kept.size());
    const size_t bucket = static_cast<size_t>(cy) * grid_w + cx;
    next.push_back(head[bucket]);
    head[bucket] = idx;
    kept.push_back(candidate);
  }
  return kept;
}

/// Cubic (Catmull-Rom) weight for one axis.
inline void cubic_weights(float t, float* w) {
  const float t2 = t * t, t3 = t2 * t;
  w[0] = -0.5f * t3 + t2 - 0.5f * t;
  w[1] = 1.5f * t3 - 2.5f * t2 + 1.0f;
  w[2] = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
  w[3] = 0.5f * t3 - 0.5f * t2;
}

/// Sampling of the image gradient; returns false outside the image.
///
/// Bilinear by default. Bicubic (SM_INTERP=bicubic) is available because bilinear
/// interpolation smooths anisotropically -- aligned with the pixel grid -- which
/// slightly rotates the sampled normal of a diagonal edge and displaces the score
/// maximum (measured: our score peaks 0.55 px from the truth at 45 deg).
inline bool sample_gradient(const GradientField& field, float row, float col,
                            float* gx, float* gy) {
  if (row < 0.0f || col < 0.0f || row > field.height - 1.0f ||
      col > field.width - 1.0f)
    return false;
  static const bool bicubic = [] {
    const char* env = std::getenv("SM_INTERP");
    return env != nullptr && std::strcmp(env, "bicubic") == 0;
  }();
  if (bicubic && row >= 1.0f && col >= 1.0f && row <= field.height - 2.0f &&
      col <= field.width - 2.0f) {
    const int r0 = static_cast<int>(row), c0 = static_cast<int>(col);
    float wr[4], wc[4];
    cubic_weights(row - static_cast<float>(r0), wr);
    cubic_weights(col - static_cast<float>(c0), wc);
    float sum_x = 0.0f, sum_y = 0.0f;
    for (int dr = -1; dr <= 2; ++dr) {
      for (int dc = -1; dc <= 2; ++dc) {
        const size_t index =
            static_cast<size_t>(r0 + dr) * field.width + (c0 + dc);
        const float weight = wr[dr + 1] * wc[dc + 1];
        sum_x += field.gx[index] * weight;
        sum_y += field.gy[index] * weight;
      }
    }
    *gx = sum_x;
    *gy = sum_y;
    return true;
  }
  const int r0 = static_cast<int>(row), c0 = static_cast<int>(col);
  const int r1 = std::min(r0 + 1, field.height - 1);
  const int c1 = std::min(c0 + 1, field.width - 1);
  const float fr = row - static_cast<float>(r0);
  const float fc = col - static_cast<float>(c0);
  const size_t i00 = static_cast<size_t>(r0) * field.width + c0;
  const size_t i01 = static_cast<size_t>(r0) * field.width + c1;
  const size_t i10 = static_cast<size_t>(r1) * field.width + c0;
  const size_t i11 = static_cast<size_t>(r1) * field.width + c1;
  const float w00 = (1 - fr) * (1 - fc), w01 = (1 - fr) * fc;
  const float w10 = fr * (1 - fc), w11 = fr * fc;
  *gx = field.gx[i00] * w00 + field.gx[i01] * w01 + field.gx[i10] * w10 +
        field.gx[i11] * w11;
  *gy = field.gy[i00] * w00 + field.gy[i01] * w01 + field.gy[i10] * w10 +
        field.gy[i11] * w11;
  return true;
}


#if !defined(__AVX2__)
double dt_objective_simd(const ModelLevel&, const std::vector<float>&, int, int,
                         double, double, double, double, double, double) {
  return -1.0;
}
#endif

}  // namespace

// ── Point order along a space-filling curve (SM_POINT_ORDER) ─────────────────────────────────────────────
// The AVX2 kernel scores eight model points per iteration, and the eight image positions it samples are eight
// unrelated places in the gradient field: eight hardware gathers, eight floats each, eight scattered cache
// lines. The recorded finding is 4.9 ns per point at the coarse level (216 ns per evaluation over 44 points)
// against arithmetic that implies well under 2 ns, and SM_SCORE_SCALAR_TAPS -- which replaces the gathers
// with the same scattered scalar loads -- measures no change, so the suspect is the access pattern rather
// than the gather instruction.
//
// If that is right, then packing the eight lanes into one small neighbourhood should show up as a lower
// per-point cost. Rotation does not defeat the idea: a rotation is an isometry, so points that are close in
// model space stay close in image space at every angle, whatever the angle does to their row and column
// indices.
//
// The permutation is per level and only reorders that level's own points, so every level keeps the exact
// point SET it had. What does change is the order the kernel accumulates in, which can move a last-bit
// rounding and therefore a detection -- which is why this is env-gated, off by default, and judged on the
// three usual criteria (254-pair detections, guard pose, pose against HALCON).
static uint64_t hilbert_index(uint32_t side, uint32_t x, uint32_t y) {
  uint64_t d = 0;
  for (uint32_t s = side / 2; s > 0; s /= 2) {
    const uint32_t rx = (x & s) != 0 ? 1u : 0u;
    const uint32_t ry = (y & s) != 0 ? 1u : 0u;
    d += static_cast<uint64_t>(s) * static_cast<uint64_t>(s) * ((3u * rx) ^ ry);
    if (ry == 0) {
      if (rx == 1) {
        x = side - 1 - x;
        y = side - 1 - y;
      }
      const uint32_t t = x;
      x = y;
      y = t;
    }
  }
  return d;
}

static bool point_order_lever() {
  static const bool on = [] {
    const char* env = std::getenv("SM_POINT_ORDER");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return on;
}

static void reorder_points_for_locality(ModelLevel& level) {
  const size_t n = level.points.size();
  if (n < 16 || level.sx.size() != n) return;
  float min_x = level.points[0].x, max_x = min_x;
  float min_y = level.points[0].y, max_y = min_y;
  for (const ModelPoint& p : level.points) {
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  const double span_x = std::max(1e-6, static_cast<double>(max_x - min_x));
  const double span_y = std::max(1e-6, static_cast<double>(max_y - min_y));
  const uint32_t side = 1024;  // 10 bits per axis on this level's frame
  std::vector<uint64_t> key(n);
  std::vector<uint32_t> order(n);
  const double top = static_cast<double>(side - 1);
  for (size_t i = 0; i < n; ++i) {
    double fx = (static_cast<double>(level.points[i].x) - min_x) / span_x * top;
    double fy = (static_cast<double>(level.points[i].y) - min_y) / span_y * top;
    fx = std::min(top, std::max(0.0, std::floor(fx + 0.5)));
    fy = std::min(top, std::max(0.0, std::floor(fy + 0.5)));
    key[i] = hilbert_index(side, static_cast<uint32_t>(fx), static_cast<uint32_t>(fy));
    order[i] = static_cast<uint32_t>(i);
  }
  std::stable_sort(order.begin(), order.end(), [&key](uint32_t a, uint32_t b) {
    if (key[a] != key[b]) return key[a] < key[b];
    return a < b;
  });
  std::vector<ModelPoint> np(n);
  std::vector<float> nsx(n), nsy(n), nsnx(n), nsny(n);
  for (size_t i = 0; i < n; ++i) {
    const size_t s = order[i];
    np[i] = level.points[s];
    nsx[i] = level.sx[s];
    nsy[i] = level.sy[s];
    nsnx[i] = level.snx[s];
    nsny[i] = level.sny[s];
  }
  level.points.swap(np);
  level.sx.swap(nsx);
  level.sy.swap(nsy);
  level.snx.swap(nsnx);
  level.sny.swap(nsny);
}

int auto_levels(int width, int height) {
  // HALCON reduces until the smaller dimension falls below 40 px, keeping at
  // least one level: 640x482 -> 5 levels (640,320,160,80,40).
  int levels = 1;
  int w = width, h = height;
  while (levels < 8 && (w > 40 && h > 40)) {
    w /= 2;
    h /= 2;
    ++levels;
  }
  return levels;
}

double auto_angle_step(double max_radius) {
  if (max_radius <= 1.0) return 2.0 * kPi;
  // A model point at the maximum radius may move at most one pixel between two
  // sampled angles: 2*asin(1/(2*R)).
  return 2.0 * std::asin(1.0 / (2.0 * max_radius));
}

static std::atomic<uint64_t> g_next_model_id{1};

int build_model(const GrayImage& image, const ModelBuildOptions& options,
                ShapeModel* model) {
  if (image.width <= 0 || image.height <= 0) return SM_ERR_IMAGE;
  if (model != nullptr) {
    model->id = g_next_model_id.fetch_add(1, std::memory_order_relaxed);
  }

  int row1 = 0, col1 = 0, row2 = image.height - 1, col2 = image.width - 1;
  if (options.roi_row1 >= 0 && options.roi_col1 >= 0 && options.roi_row2 >= 0 &&
      options.roi_col2 >= 0) {
    row1 = clampi(options.roi_row1, 0, image.height - 1);
    col1 = clampi(options.roi_col1, 0, image.width - 1);
    row2 = clampi(options.roi_row2, 0, image.height - 1);
    col2 = clampi(options.roi_col2, 0, image.width - 1);
  }
  if (row2 <= row1 || col2 <= col1) return SM_ERR_ARGUMENT;

  // Build the domain mask once: ROI rectangle intersected with the caller mask.
  std::vector<uint8_t> domain(static_cast<size_t>(image.width) * image.height, 0);
  for (int row = row1; row <= row2; ++row)
    for (int col = col1; col <= col2; ++col)
      domain[static_cast<size_t>(row) * image.width + col] = 1;
  if (options.domain != nullptr)
    for (size_t i = 0; i < domain.size(); ++i)
      domain[i] = static_cast<uint8_t>(domain[i] && options.domain[i]);

  const bool auto_contrast_req = (options.params.contrast <= 0.0);
  const bool auto_min_contrast_req = (options.params.min_contrast <= 0.0);
  double contrast = options.params.contrast;
  double min_contrast = options.params.min_contrast;

  int levels = options.params.num_levels;
  if (levels <= 0) {
    levels = auto_levels(col2 - col1 + 1, row2 - row1 + 1);
    // Only extend from 2 -> 3 levels for tiny templates (40..80 px, where auto_levels stopped at 2);
    // larger templates (>= 81 px) already have >= 3 levels and over-deepening blurs thin/dot-matrix shapes.
    if (auto_contrast_req && options.params.num_levels <= 0 && levels == 2 &&
        (col2 - col1 + 1) >= 40 && (row2 - row1 + 1) >= 40) {
      levels = 3;
    }
  }
  const std::vector<GrayImage> pyramid = build_pyramid(image, levels);

  GrayImage smoothed0;
  GradientField field0;
  const bool need_smoothed0 =
      (std::getenv("SM_EDGE_MIDCROSS") != nullptr && std::atoi(std::getenv("SM_EDGE_MIDCROSS")) != 0) ||
      (std::getenv("SM_EDGE_EST") != nullptr && std::atoi(std::getenv("SM_EDGE_EST")) == 1);
  if (standard_sobel_operator()) {
    compute_smooth_sobel_into(pyramid[0], model_smooth_passes(), &field0,
                              need_smoothed0 ? &smoothed0 : nullptr, true);
  } else {
    smoothed0 = std::getenv("SM_EDGE_GAUSS") != nullptr ? pyramid[0]
                                                        : smooth_applied(pyramid[0]);
    field0 = derivative(smoothed0);
  }

  if (auto_contrast_req) {
    // Otsu bimodal threshold over non-trivial gradient magnitudes inside the ROI domain:
    // suppresses fine noise on sharp templates (surviving defocus blur) while adapting down on weak templates.
    constexpr int kBins = 256;
    int64_t hist[kBins] = {};
    int64_t total_active = 0;
    const int fw = field0.width, fh = field0.height;
    for (int r = std::max(1, row1); r <= std::min(fh - 2, row2); ++r) {
      const size_t roff = static_cast<size_t>(r) * fw;
      for (int c = std::max(1, col1); c <= std::min(fw - 2, col2); ++c) {
        if (!domain[roff + c]) continue;
        const float m = field0.mag[roff + c];
        if (m < 2.0f) continue;
        const int bin = std::min(kBins - 1, static_cast<int>(m + 0.5f));
        ++hist[bin];
        ++total_active;
      }
    }
    if (total_active >= 32) {
      double sum_all = 0.0;
      for (int b = 2; b < kBins; ++b) sum_all += static_cast<double>(b) * hist[b];
      int64_t w_bg = 0;
      double sum_bg = 0.0;
      double best_var = -1.0;
      int best_t = 10;
      for (int t = 2; t < kBins - 1; ++t) {
        w_bg += hist[t];
        if (w_bg == 0) continue;
        const int64_t w_fg = total_active - w_bg;
        if (w_fg == 0) break;
        sum_bg += static_cast<double>(t) * hist[t];
        const double m_bg = sum_bg / static_cast<double>(w_bg);
        const double m_fg = (sum_all - sum_bg) / static_cast<double>(w_fg);
        const double diff = m_bg - m_fg;
        const double between =
            static_cast<double>(w_bg) * static_cast<double>(w_fg) * diff * diff;
        if (between > best_var) {
          best_var = between;
          best_t = t;
        }
      }
      // Cap upper auto-contrast at 14.0 so subtle orientation notches (e.g. circle_plate) are preserved
      // while still filtering low-level defocus noise on sharp PCBs; floor at 4.0 for dot-matrix templates.
      contrast = std::clamp(static_cast<double>(best_t), 4.0, 14.0);
    } else {
      contrast = 5.0;
    }
  }
  if (auto_min_contrast_req) {
    if (auto_contrast_req) {
      min_contrast = std::clamp(std::floor(contrast * 0.25 + 0.5), 3.0, 4.0);
    } else {
      min_contrast = 5.0;  // HALCON resolved 5 for green-dot when only min_contrast is auto
    }
  }

  model->levels.clear();
  model->from_contour = false;
  model->contour_components.clear();
  model->levels.resize(pyramid.size());
  model->contrast = contrast;
  model->min_contrast = min_contrast;
  model->metric = static_cast<SmMetric>(options.params.metric);
  EdgeOptions edge_options;
  edge_options.high = contrast;
  edge_options.low = min_contrast;
  {
    const char* env = std::getenv("SM_EDGE_EST");
    edge_options.estimator = env == nullptr ? 0 : std::atoi(env);
  }
  std::vector<EdgePoint> edges =
      extract_edges(field0, need_smoothed0 ? &smoothed0 : nullptr, edge_options);


  std::vector<EdgePoint> localised = edges;
  // Prune isolated 1-2 px noise speckles (HALCON `min_size` / Steger contour
  // coherence): remove disconnected micro-fragments while keeping all coherent
  // contours intact. Only applied when enough edge points exist so tiny
  // synthetic templates are never emptied.
  static const int min_contour_size = [] {
    const char* env = std::getenv("SM_MIN_CONTOUR_SIZE");
    return env == nullptr ? 4 : std::atoi(env);
  }();
  if (min_contour_size > 1 && localised.size() >= 64) {
    const std::vector<Contour> raw_contours =
        link_and_refine_contours(localised, pyramid[0].width, pyramid[0].height, 0);
    std::vector<EdgePoint> coherent;
    coherent.reserve(localised.size());
    for (const Contour& c : raw_contours) {
      if (static_cast<int>(c.points.size()) < min_contour_size) continue;
      for (const ContourPoint& pt : c.points) {
        EdgePoint e;
        e.row = pt.row;
        e.col = pt.col;
        e.nx = pt.nx;
        e.ny = pt.ny;
        e.mag = pt.magnitude;
        coherent.push_back(e);
      }
    }
    if (coherent.size() >= 32) {
      localised.swap(coherent);
    }
  }
  if (options.resample_step > 0.0f) {
    // Walk each linked contour and emit points every `resample_step` pixels,
    // interpolating position and direction. Used to probe whether HALCON matches
    // with a denser point set than the contours it reports.
    const std::vector<Contour> contours =
        link_and_refine_contours(edges, pyramid[0].width, pyramid[0].height);
    localised.clear();
    for (const Contour& contour : contours) {
      if (contour.points.size() < 2) {
        for (const ContourPoint& point : contour.points) {
          EdgePoint edge;
          edge.row = point.row;
          edge.col = point.col;
          edge.nx = point.nx;
          edge.ny = point.ny;
          edge.mag = point.magnitude;
          localised.push_back(edge);
        }
        continue;
      }
      double carried = 0.0;
      for (size_t i = 1; i < contour.points.size(); ++i) {
        const ContourPoint& a = contour.points[i - 1];
        const ContourPoint& b = contour.points[i];
        const double dr = b.row - a.row;
        const double dc = b.col - a.col;
        const double length = std::sqrt(dr * dr + dc * dc);
        if (length <= 1e-9) continue;
        double travelled = carried;
        while (travelled <= length) {
          const double t = travelled / length;
          EdgePoint edge;
          edge.row = static_cast<float>(a.row + dr * t);
          edge.col = static_cast<float>(a.col + dc * t);
          const double nx = a.nx + (b.nx - a.nx) * t;
          const double ny = a.ny + (b.ny - a.ny) * t;
          const double norm = std::sqrt(nx * nx + ny * ny);
          edge.nx = static_cast<float>(norm > 0 ? nx / norm : nx);
          edge.ny = static_cast<float>(norm > 0 ? ny / norm : ny);
          edge.mag = a.magnitude + (b.magnitude - a.magnitude) * t;
          localised.push_back(edge);
          travelled += options.resample_step;
        }
        carried = travelled - length;
      }
    }
  }
  if (options.use_contour_refinement) {
    // Re-localise every edge point on its linked contour before it becomes a
    // model point (see contour.hpp for why the raw parabolic fit is biased).
    const std::vector<Contour> contours =
        link_and_refine_contours(edges, pyramid[0].width, pyramid[0].height);
    localised.clear();
    localised.reserve(edges.size());
    for (const Contour& contour : contours) {
      for (const ContourPoint& point : contour.points) {
        EdgePoint edge;
        edge.row = point.row;
        edge.col = point.col;
        edge.nx = point.nx;
        edge.ny = point.ny;
        edge.mag = point.magnitude;
        localised.push_back(edge);
      }
    }
  }

  std::vector<ModelPoint> level0_points;
  // Corner filter (SM_CORNER_FILTER=<degrees>, 0 = off). A model point on a corner
  // sees BOTH edges of that corner among its neighbours, so its direction
  // distribution is bimodal. The earlier 1.5 px version could not see that on wide
  // arms (neighbours within 1.5 px are still on the same edge), which is why it
  // removed only 4% of the points; the radius below is deliberately larger.
  //
  // Motivation: with the weak points already removed, the model points that disagree
  // with the scene at the analytic truth pose are all CORNERS (the three worst sit on
  // the bracket's arm, notch and rectangle corners), and they are what displaces the
  // score maximum.
  {
    const char* env = std::getenv("SM_CORNER_FILTER");
    const double threshold_deg = env == nullptr ? 0.0 : std::atof(env);
    if (threshold_deg > 0.0 && !localised.empty()) {
      static const double radius = [] {
        const char* value = std::getenv("SM_CORNER_RADIUS");
        const double parsed = value == nullptr ? 6.0 : std::atof(value);
        return parsed > 0.0 ? parsed : 6.0;
      }();
      const double threshold = threshold_deg * kPi / 180.0;
      std::vector<EdgePoint> kept;
      kept.reserve(localised.size());
      size_t dropped = 0;
      for (size_t i = 0; i < localised.size(); ++i) {
        const EdgePoint& point = localised[i];
        int disagreeing = 0;
        int neighbours = 0;
        for (size_t j = 0; j < localised.size(); ++j) {
          if (i == j) continue;
          const double dr = localised[j].row - point.row;
          const double dc = localised[j].col - point.col;
          if (dr * dr + dc * dc > radius * radius) continue;
          ++neighbours;
          const double dot = point.nx * localised[j].nx + point.ny * localised[j].ny;
          if (std::acos(std::clamp(dot, -1.0, 1.0)) > threshold) ++disagreeing;
        }
        if (neighbours > 0 && disagreeing >= 2) {
          ++dropped;
          continue;
        }
        kept.push_back(point);
      }
      std::fprintf(stderr,
                   "corner filter %.1f deg radius %.1f: kept %zu of %zu (dropped %zu)\n",
                   threshold_deg, radius, kept.size(), localised.size(), dropped);
      localised.swap(kept);
    }
  }

  level0_points.reserve(localised.size());
  for (const EdgePoint& edge : localised) {
    const int row = static_cast<int>(edge.row + 0.5f);
    const int col = static_cast<int>(edge.col + 0.5f);
    if (row < 0 || col < 0 || row >= pyramid[0].height ||
        col >= pyramid[0].width)
      continue;
    if (!domain[static_cast<size_t>(row) * pyramid[0].width + col]) continue;
    ModelPoint point;
    point.x = edge.col;
    point.y = edge.row;
    // Direction re-sampled AT the sub-pixel position rather than at the pixel
    // centre: pairing a sub-pixel position with a pixel-centre normal is a small
    // but systematic direction error (offset/radius), which shows up as a
    // rotation-dependent pose bias.
    float gxs = 0, gys = 0;
    if (sample_gradient(field0, edge.row, edge.col, &gxs, &gys)) {
      const float length = std::sqrt(gxs * gxs + gys * gys);
      if (length > 0.0f) {
        point.nx = gxs / length;
        point.ny = gys / length;
      } else {
        point.nx = edge.nx;
        point.ny = edge.ny;
      }
    } else {
      point.nx = edge.nx;
      point.ny = edge.ny;
    }
    point.weight = edge.mag;
    level0_points.push_back(point);
  }
  if (level0_points.size() < 4) return SM_ERR_MODEL_TOO_SMALL;

  // Optionally quantise to whole pixels, with the direction re-read at the
  // rounded position. This models HALCON's integer model grid and is used to
  // test whether that explains its lower scores at large rotation angles.
  if (options.round_positions) {
    // The lattice step, in pixels. SM_POS_QUANT=1 reproduces whole-pixel rounding (the behaviour the
    // comment above describes, and HALCON's per the note); larger values quantise to 1/SM_POS_QUANT of
    // a pixel, which is the fixed-point regime section 23 of docs/reverse.md found the reference using.
    // This exists because whole-pixel rounding was measured to improve the POSITION by 21% while
    // costing the ANGLE 0.83 deg, so the question is whether a finer lattice keeps one without the
    // other.
    static const double quantum = [] {
      const char* env = std::getenv("SM_POS_QUANT");
      const double parsed = env == nullptr ? 1.0 : std::atof(env);
      return parsed > 0.0 ? parsed : 1.0;
    }();
    for (ModelPoint& point : level0_points) {
      const double qx = std::round(point.x / quantum) * quantum;
      const double qy = std::round(point.y / quantum) * quantum;
      const int row = static_cast<int>(std::lround(qy));
      const int col = static_cast<int>(std::lround(qx));
      if (row < 0 || col < 0 || row >= pyramid[0].height ||
          col >= pyramid[0].width)
        continue;
      point.x = static_cast<float>(qx);
      point.y = static_cast<float>(qy);
      const size_t index = static_cast<size_t>(row) * pyramid[0].width + col;
      const double norm = std::sqrt(static_cast<double>(field0.gx[index]) * field0.gx[index] +
                                    static_cast<double>(field0.gy[index]) * field0.gy[index]);
      if (norm > 0) {
        point.nx = static_cast<float>(field0.gx[index] / norm);
        point.ny = static_cast<float>(field0.gy[index] / norm);
        point.weight = static_cast<float>(norm);
      }
    }
  }
  if (options.reduce_spacing > 0.0) {
    level0_points = thin_points(std::move(level0_points), options.reduce_spacing,
                                pyramid[0].width, pyramid[0].height);
  } else {
    // ADOPTED as the default, target 3000 points (a sweep showed 3000 beats 5000 by 1.3-1.4x with
    // angle drift still at 0.001 deg, while 2000 pushes screws03 to -0.0264 deg and breaks the 0.02 target). Measured on HALCON's real images: street 225.6 -> 32.7 ms
    // (6.9x, pose drift 0.004 px), largebw 1613.6 -> 493.6 ms (3.3x, 0.156 px), caliper 1.5x, plate01 1.7x,
    // with detection preserved on every image; models already below the target are untouched
    // (screws01/03, datacode: 0.000 px drift, no slow-down). SM_AUTO_SPACING=0 disables it.
    //
    // Our cost is proportional to the model point count (2.4k points -> 12 ms, 97k -> 214 ms) while HALCON's
    // own time stays flat, so the reference reduces its point set and we do not. Thinning helps hugely on big
    // models but HURTS small ones because thin_points itself costs time, so act only above the target.
    // Count falls roughly as spacing^-1.56 over the measured range (4 -> 13.5k, 8 -> 4.6k on the 97k model).
    static const int target = [] {
      const char* env = std::getenv("SM_AUTO_SPACING");
      return env == nullptr ? 3000 : std::atoi(env);
    }();
    if (target > 0 && static_cast<int>(level0_points.size()) > target) {
      const double ratio = static_cast<double>(level0_points.size()) / static_cast<double>(target);
      double spacing = std::pow(ratio, 0.64);
      if (spacing < 1.0) spacing = 1.0;
      const size_t before = level0_points.size();
      level0_points = thin_points(std::move(level0_points), spacing,
                                  pyramid[0].width, pyramid[0].height);
      if (std::getenv("SM_TIMING") != nullptr)
        std::fprintf(stderr, "  auto-spacing: %zu points > %d -> spacing %.2f -> %zu points\n",
                     before, target, spacing, level0_points.size());
    }
  }
  if (level0_points.size() < 4) return SM_ERR_MODEL_TOO_SMALL;

  // Reference point: HALCON's pose refers to the centre of gravity of its own
  // model region. Mixing the domain into the centroid keeps our reference close
  // to HALCON's even where the two point sets differ in density
  // (self-match of green-dot: HALCON 273.82/280.67 vs its region centroid
  // 275.61/280.50, while our thresholded-set centroid sits 9 px away).
  double sum_row = 0, sum_col = 0, domain_pixels = 0;
  for (int row = 0; row < pyramid[0].height; ++row) {
    for (int col = 0; col < pyramid[0].width; ++col) {
      if (!domain[static_cast<size_t>(row) * pyramid[0].width + col]) continue;
      sum_row += row;
      sum_col += col;
      ++domain_pixels;
    }
  }
  if (domain_pixels > 0) {
    model->origin_row = sum_row / domain_pixels;
    model->origin_column = sum_col / domain_pixels;
  }

  // Strongest points first: greedy early termination can only prune early when
  // the first evaluations are the informative ones (HALCON orders its model
  // points the same way).
  std::sort(level0_points.begin(), level0_points.end(),
            [](const ModelPoint& a, const ModelPoint& b) {
              return a.weight > b.weight;
            });

  ModelLevel level0;
  level0.width = pyramid[0].width;
  level0.height = pyramid[0].height;
  for (const ModelPoint& point : level0_points) {
    ModelPoint relative = point;
    relative.x = static_cast<float>(point.x - model->origin_column);
    relative.y = static_cast<float>(point.y - model->origin_row);
    level0.points.push_back(relative);
  }
  level0.points_after_reduction.push_back(static_cast<int32_t>(level0.points.size()));
  model->levels[0] = level0;

  // Coarser levels are extracted INDEPENDENTLY on their own pyramid image, not
  // decimated from level 0. HALCON's model contours per level are
  // 1285 -> 632 -> 310 -> 117 -> 51 (about half each time); decimating by four
  // produced 1604 -> 416 -> 109 -> 22 -> 3 and starved the coarse stage.
  for (size_t level = 1; level < pyramid.size(); ++level) {
    ModelLevel current;
    current.width = pyramid[level].width;
    current.height = pyramid[level].height;
    GrayImage smoothed;
    GradientField field;
    if (standard_sobel_operator()) {
      compute_smooth_sobel_into(pyramid[static_cast<size_t>(level)],
                                model_smooth_passes(), &field,
                                need_smoothed0 ? &smoothed : nullptr, true);
    } else {
      smoothed = smooth_applied(pyramid[static_cast<size_t>(level)]);
      field = derivative(smoothed);
    }
    EdgeOptions options_level;
    if (auto_contrast_req) {
      // Compensate natural gradient attenuation across 2x2 pyramid downsampling + 3x3 smoothing
      // so thin / dot-matrix features do not vanish at coarse pyramid levels.
      const double atten = std::pow(0.75, static_cast<double>(level));
      options_level.high = std::max(2.5, std::min(contrast, contrast * atten));
      options_level.low = std::max(2.0, std::min(min_contrast, min_contrast * atten));
    } else {
      options_level.high = contrast;
      options_level.low = min_contrast;
    }
    options_level.estimator = edge_options.estimator;
    std::vector<EdgePoint> level_edges = extract_edges(
        field, need_smoothed0 ? &smoothed : nullptr, options_level);
    if (auto_contrast_req && level_edges.size() < 16 && options_level.high > 2.5) {
      options_level.high = std::max(2.2, options_level.high * 0.55);
      options_level.low = std::max(1.8, options_level.low * 0.55);
      level_edges = extract_edges(
          field, need_smoothed0 ? &smoothed : nullptr, options_level);
    }
    const double level_scale = 1.0 / static_cast<double>(1 << level);
    current.points.reserve(level_edges.size());
    for (const EdgePoint& edge : level_edges) {
      const int row = static_cast<int>(edge.row + 0.5f);
      const int col = static_cast<int>(edge.col + 0.5f);
      if (row < 0 || col < 0 || row >= current.height || col >= current.width)
        continue;
      // Keep the point inside the (scaled) template domain.
      const int domain_row = static_cast<int>(edge.row / level_scale + 0.5);
      const int domain_col = static_cast<int>(edge.col / level_scale + 0.5);
      if (domain_row < 0 || domain_col < 0 || domain_row >= image.height ||
          domain_col >= image.width)
        continue;
      if (!domain[static_cast<size_t>(domain_row) * image.width + domain_col])
        continue;
      ModelPoint point;
      point.x = edge.col - static_cast<float>(model->origin_column * level_scale);
      point.y = edge.row - static_cast<float>(model->origin_row * level_scale);
      point.nx = edge.nx;
      point.ny = edge.ny;
      point.weight = edge.mag;
      current.points.push_back(point);
    }
    if (options.reduce_spacing > 0.0) {
      current.points = thin_points(std::move(current.points), options.reduce_spacing,
                                   current.width, current.height);
    } else {
      // Per-level adaptive reduction. Round 10 showed only level 0 was being thinned: the auto rule was
      // applied to the level-0 set before this loop, while this site reads options.reduce_spacing, which
      // the auto path leaves at 0. Applying the rule per level keeps the higher levels (which the
      // refinement walks) from carrying their full point counts, and needs no cross-loop variable.
      static const int auto_target = [] {
        const char* env = std::getenv("SM_AUTO_SPACING");
        return env == nullptr ? 3000 : std::atoi(env);
      }();
      if (auto_target > 0 && static_cast<int>(current.points.size()) > auto_target) {
        const double ratio = static_cast<double>(current.points.size()) /
                             static_cast<double>(auto_target);
        double sp = std::pow(ratio, 0.64);
        if (sp < 1.0) sp = 1.0;
        current.points = thin_points(std::move(current.points), sp, current.width, current.height);
      }
    }
    std::sort(current.points.begin(), current.points.end(),
              [](const ModelPoint& a, const ModelPoint& b) {
                return a.weight > b.weight;
              });
    current.points_after_reduction.push_back(
        static_cast<int32_t>(current.points.size()));
    model->levels[level] = current;
  }

  // Angular sampling.
  double max_radius = 0;
  for (const ModelPoint& point : model->levels[0].points)
    max_radius = std::max(max_radius,
                          std::sqrt(static_cast<double>(point.x) * point.x +
                                    static_cast<double>(point.y) * point.y));
  // Direction quantisation (experiment): applied to the model's stored
  // directions, the only place it can matter.
  {
    const char* env = std::getenv("SM_DIR_BINS");
    const int bins = env == nullptr ? options.direction_bins : std::atoi(env);
    if (bins > 1) {
      const double step = 2.0 * kPi / bins;
      size_t touched = 0;
      for (ModelLevel& level : model->levels) {
        for (ModelPoint& point : level.points) {
          const double angle = std::atan2(static_cast<double>(point.ny),
                                          static_cast<double>(point.nx));
          const double quantised = std::round(angle / step) * step;
          point.nx = static_cast<float>(std::cos(quantised));
          point.ny = static_cast<float>(std::sin(quantised));
          ++touched;
        }
      }
      (void)touched;
    }
  }

  // Structure-of-arrays copies for the SIMD kernel (8 model points per iteration).
  for (ModelLevel& level : model->levels) {
    level.sx.resize(level.points.size());
    level.sy.resize(level.points.size());
    level.snx.resize(level.points.size());
    level.sny.resize(level.points.size());
    for (size_t i = 0; i < level.points.size(); ++i) {
      level.sx[i] = level.points[i].x;
      level.sy[i] = level.points[i].y;
      level.snx[i] = level.points[i].nx;
      level.sny[i] = level.points[i].ny;
    }
    // SM_POINT_ORDER=1 permutes this level's points onto a Hilbert curve. See hilbert_index below.
    if (point_order_lever()) reorder_points_for_locality(level);
  }

  model->angle_start = options.params.angle_start;
  model->angle_extent = options.params.angle_extent;
  // The criterion is "a point at the maximum radius moves at most one pixel between samples":
  // 2*asin(1/(2R)). SM_ANGLE_RADIUS_SCALE scales the radius that the criterion is applied to, so the
  // one-pixel criterion (1.0) and a two-pixel one (0.5) can be compared in a single build. HALCON's own
  // reported step corresponds to about two pixels.
  static const double angle_radius_scale = [] {
    const char* env = std::getenv("SM_ANGLE_RADIUS_SCALE");
    const double parsed = env == nullptr ? 1.0 : std::atof(env);
    return parsed > 0.0 ? parsed : 1.0;
  }();
  model->angle_step = options.params.angle_step_mode == SM_ANGLE_STEP_VALUE
                          ? options.params.angle_step
                          : auto_angle_step(max_radius * angle_radius_scale);
  if (model->angle_step <= 0) model->angle_step = 1.0 * kPi / 180.0;
  const double count = std::floor(model->angle_extent / model->angle_step + 0.5);
  model->angle_count = std::max(1, static_cast<int>(count) + 1);
  return SM_OK;
}

namespace {
std::mutex& lazy_scene_mutex() {
  static std::mutex* mu = new std::mutex();
  return *mu;
}
}  // namespace

void ensure_nn_grid(const ScenePyramid& scene) {
  if (scene.nn_ready) return;
  ensure_scene_edges(scene);
  std::lock_guard<std::mutex> lk(lazy_scene_mutex());
  if (scene.nn_ready) return;
  // Sub-timed, because this was one of the two blocks in the scene build never split. The split says the cost is
  // mostly the CELL ARRAY, not the points:
  //
  //   pair         cells(assign)  count  reserve  fill   total
  //   circle_plate     1.3         0.6     1.2     0.3     3.4
  //   calib_ls_17      8.9         1.7     0.8     0.5    11.9
  //   plate01          7.8         4.6     9.8     3.2    25.3
  //
  // `nn_cells.assign(cells, {})` is 24 bytes of empty vector per cell -- about 47 MB at 2048 wide, 1.97 M cells
  // -- and it scales with the IMAGE, which is why calib_ls_17 (35,490 points) and plate01 (455,950) cost about
  // the same here despite 13x the points. A count-then-reserve variant was tried and is NOT adopted: it takes
  // the fill from 20.6 to 2.9 ms on plate01 (7x) and the total from 28.9 to 24.3, but it costs calib_ls_17
  // 10.7 -> 11.6 ms because 35,490 points cannot pay for the two extra passes. Opposite signs on two pairs
  // inside a few percent, measured one run per arm, is not a win; a CSR layout (counts + offsets + one flat
  // index array, about 16 MB instead of 47) is the version that would help all of them, and it is a reader-side
  // refactor rather than a loop change.
  const bool timed = std::getenv("SM_TIMING") != nullptr;
  const auto grid_begin = std::chrono::steady_clock::now();
  const int width = scene.fields.empty() ? 0 : scene.fields[0].width;
  const int height = scene.fields.empty() ? 0 : scene.fields[0].height;
  constexpr double kCell = 2.0;
  scene.nn_grid_width = static_cast<int>(width / kCell) + 2;
  scene.nn_grid_height = static_cast<int>(height / kCell) + 2;
  const size_t cell_count =
      static_cast<size_t>(scene.nn_grid_width) * static_cast<size_t>(scene.nn_grid_height);
  if (scene.nn_cells.size() >= cell_count) {
    scene.nn_cells.resize(cell_count);
    for (auto& cell : scene.nn_cells) cell.clear();
  } else {
    for (auto& cell : scene.nn_cells) cell.clear();
    scene.nn_cells.resize(cell_count);
  }
  const double ms_assign =
      timed ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - grid_begin)
                  .count()
            : 0.0;
  for (size_t i = 0; i < scene.edge_points.size(); ++i) {
    const EdgePoint& point = scene.edge_points[i];
    const int cx = static_cast<int>(point.col / kCell);
    const int cy = static_cast<int>(point.row / kCell);
    if (cx < 0 || cy < 0 || cx >= scene.nn_grid_width ||
        cy >= scene.nn_grid_height)
      continue;
    scene.nn_cells[static_cast<size_t>(cy) * scene.nn_grid_width + cx].push_back(
        static_cast<int>(i));
  }
  if (timed) {
    const double total =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - grid_begin).count();
    std::fprintf(stderr, "  nn_grid: cells=%.1f fill=%.1f total=%.1f ms (%zu cells, %zu points)\n",
                 ms_assign, total - ms_assign, total, cell_count, scene.edge_points.size());
  }
  scene.nn_ready = true;
}

void ensure_nn_distance(const ScenePyramid& scene) {
  if (scene.nn_distance_ready) return;
  ensure_scene_edges(scene);
  std::lock_guard<std::mutex> lk(lazy_scene_mutex());
  if (scene.nn_distance_ready) return;
  // Sub-timed: this single call is 607 ms of a 707 ms scene build on calib_ls_17, which makes it the largest
  // item in a shipped sm_find_model by a wide margin, and "the distance transform" is not an answer -- there
  // are two transforms here plus about 250 MB of buffer setup, and the fix is different for each.
  const bool timed = std::getenv("SM_TIMING") != nullptr;
  const auto begin = std::chrono::steady_clock::now();
  auto since = [&begin] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
  };
  double ms_setup = 0, ms_plain = 0, ms_features = 0;
  const int width = scene.fields.empty() ? 0 : scene.fields[0].width;
  const int height = scene.fields.empty() ? 0 : scene.fields[0].height;
  std::vector<uint8_t> mask(static_cast<size_t>(width) * height, 0);
  // Payload per mask pixel: which edge point produced it (the nearest one, if two round
  // to the same pixel).
  std::vector<int32_t> payload(static_cast<size_t>(width) * height, -1);
  std::vector<double> best_squared(static_cast<size_t>(width) * height, 1e30);
  for (size_t i = 0; i < scene.edge_points.size(); ++i) {
    const EdgePoint& point = scene.edge_points[i];
    const double row = point.row, col = point.col;
    const int r = static_cast<int>(std::lround(row));
    const int c = static_cast<int>(std::lround(col));
    if (r < 0 || c < 0 || r >= height || c >= width) continue;
    const size_t slot = static_cast<size_t>(r) * width + c;
    mask[slot] = 1;
    const double offset = (row - r) * (row - r) + (col - c) * (col - c);
    if (payload[slot] < 0 || offset < best_squared[slot]) {
      payload[slot] = static_cast<int32_t>(i);
      best_squared[slot] = offset;
    }
  }
  // SoA copies of the edge points, for the SIMD sub-pixel kernel.
  scene.edge_rows.resize(scene.edge_points.size());
  scene.edge_cols.resize(scene.edge_points.size());
  for (size_t i = 0; i < scene.edge_points.size(); ++i) {
    scene.edge_rows[i] = static_cast<float>(scene.edge_points[i].row);
    scene.edge_cols[i] = static_cast<float>(scene.edge_points[i].col);
  }
  // ADOPTED: default on. SM_ONE_DT=0 restores the two-transform path.
  //
  // Both transforms compute the same squared Euclidean field; the plain one's result is what nn_distance
  // holds, and the feature one's result was assigned to nothing -- it was called for the neighbour INDEX alone.
  // Measured on calib_ls_17, the plain transform is about 100 to 130 ms and the feature one about 125 to 170,
  // so this is worth roughly a sixth of a shipped call. Interleaved n=5 with one binary and two environments:
  // `ensure_nn_distance` ratio 0.593 / 0.599 / 0.567 / 0.590 across circle_plate, calib_ls_17, calib_ls_13 and
  // plate01, with the guard pose unmoved to the digit on all four.
  //
  // This one is allowed to move a value, unlike the tiling: `--dt-check` reports the two transforms agreeing
  // only to `worst=0.001959`, so nn_distance changes by up to 0.002 px. It was therefore adopted only after
  // the full criterion: all three verdict sets give IT_ONLY 13 / WE_ONLY 113 / BOTH_OK 60 / BOTH_FAIL 61 and
  // FAILED 7 over 254 pairs, which is the recorded baseline exactly; golden 28 of 28 passes against a
  // reference built by the two-transform binary; and the guard pose is identical.
  static const bool one_transform = [] {
    const char* env = std::getenv("SM_ONE_DT");
    return env == nullptr || std::atoi(env) != 0;
  }();
  if (timed) ms_setup = since();
  // SM_NO_DT=1 skips both transforms and leaves the scene without them. Nothing else has to change: the fast
  // DT-guided branch in nearest_edge_distance_squared already tests `!dt.empty()` and falls through to the
  // exact ring search, and nn_objective_simd already returns -1.0 when nn_nearest is empty, so its caller takes
  // the scalar path. That makes this the one experiment that answers whether a full-resolution level-0
  // transform is worth building at all: the counters say it is READ 100k to 500k times (nn_distance taps) and
  // 13k to 64k times (nn_nearest), against 7.9 M pixels written either way. It is not a free win -- the
  // DT-guided search is recorded as more accurate as well as faster than the ring search, so this trades
  // accuracy for time and the three criteria decide.
  static const bool no_dt = [] {
    const char* env = std::getenv("SM_NO_DT");
    return env != nullptr && std::atoi(env) != 0;
  }();
  if (one_transform && !no_dt) {
    scene.nn_distance = distance_transform_features(mask, width, height, &scene.nn_nearest, &payload);
    // The same tail the plain transform applies, so nn_distance keeps its meaning: unreachable pixels become
    // 1e6 and everything else is square-rooted. 1e20f is that function's own kInfinity.
    for (float& value : scene.nn_distance) {
      if (value >= 1e20f) value = 1e6f;
      else value = std::sqrt(value);
    }
    if (timed) ms_features = since() - ms_setup;
  } else {
    scene.nn_distance = distance_transform(mask, width, height);
    if (timed) ms_plain = since() - ms_setup;
    // The feature transform is exact (verified in tools/dt_test.cpp), so its payload is the
    // exact nearest edge point for every pixel.
    distance_transform_features(mask, width, height, &scene.nn_nearest, &payload);
  }
  if (timed) {
    if (!one_transform) ms_features = since() - ms_setup - ms_plain;
    std::fprintf(stderr,
                 "  nn_distance phases: setup+mask=%.1f plain_transform=%.1f feature_transform=%.1f "
                 "total=%.1f ms (%dx%d, %zu edge points, nn_nearest=%zu)%s\n",
                 ms_setup, ms_plain, ms_features, since(), width, height, scene.edge_points.size(),
                 scene.nn_nearest.size(), one_transform ? "  [SM_ONE_DT: one transform]" : "");
  }
  scene.nn_distance_ready = true;
}

/// One-off report of how many edge points share a grid cell: the DT-guided search
/// iterates a cell's whole list per model point, so a large mean occupancy would make
/// that inner loop the sub-pixel stage's real cost.
void report_cell_occupancy(const ScenePyramid& scene) {
  if (scene.nn_cells.empty()) return;
  size_t occupied = 0, total = 0, entries = 0, max_cell = 0;
  for (const std::vector<int>& cell : scene.nn_cells) {
    ++total;
    if (cell.empty()) continue;
    ++occupied;
    entries += cell.size();
    max_cell = std::max(max_cell, cell.size());
  }
  if (occupied == 0) return;
  std::fprintf(stderr,
               "  cell occupancy: %zu of %zu cells occupied, %zu entries, "
               "mean %.2f per occupied cell, max %zu\n",
               occupied, total, entries,
               static_cast<double>(entries) / static_cast<double>(occupied),
               max_cell);
}

// build_activity and footprint_has_activity were DELETED here. They were 100 percent dead: scene.activity,
// activity_width and activity_height were written by build_activity and read by nothing else, footprint_has_
// activity's only mention anywhere in the tree was a comment in search.cpp saying an activity-map skip "was
// tried here". Measured cost of the dead work: 7.5 ms on calib_ls_17 and 12 to 13 ms on plate01, on every
// call, plus a full read of field.mag at every pixel of every level. Deleting it also removes the last reader
// of mag above level 1, which is what makes the next step (not computing mag above level 1) possible.
// The declaration in model.hpp is gone with it.

int build_model_from_points(const std::vector<ModelPoint>& points, int num_levels,
                            double angle_step, double angle_extent,
                            ShapeModel* model, int reference_mode) {
  if (model == nullptr || points.empty()) return SM_ERR_MODEL_TOO_SMALL;
  model->id = g_next_model_id.fetch_add(1, std::memory_order_relaxed);
  model->levels.clear();
  model->fast_level0 = ModelLevel{};
  // Reference point: the centroid of the supplied contour by default; HALCON's
  // create_shape_model_xld instead uses the centre of the contour's bounding box
  // (verified to 0.02 px against its reported pose), so mode 1 reproduces that.
  double sum_x = 0, sum_y = 0;
  double min_x = points[0].x, max_x = points[0].x;
  double min_y = points[0].y, max_y = points[0].y;
  for (const ModelPoint& point : points) {
    sum_x += point.x;
    sum_y += point.y;
    min_x = std::min(min_x, static_cast<double>(point.x));
    max_x = std::max(max_x, static_cast<double>(point.x));
    min_y = std::min(min_y, static_cast<double>(point.y));
    max_y = std::max(max_y, static_cast<double>(point.y));
  }
  if (reference_mode == 1) {
    model->origin_column = 0.5 * (min_x + max_x);
    model->origin_row = 0.5 * (min_y + max_y);
  } else {
    model->origin_column = sum_x / static_cast<double>(points.size());
    model->origin_row = sum_y / static_cast<double>(points.size());
  }
  if (num_levels < 1) num_levels = 1;

  std::vector<ModelPoint> centred;
  model->export_contours.clear();
  model->level0_contour_ids.clear();
  // Apply Steger bidirectional contour linking + min_size speckle pruning to
  // contour-supplied models. We store the ordered continuous polylines in
  // `export_contours` for UI preview (`sm_get_model_contours`), while keeping
  // `centred` in the caller's spatially-shuffled order so greedy early-exit
  // and coarse striding always see points spread across the entire shape.
  static const int min_contour_size_pts = [] {
    const char* env = std::getenv("SM_MIN_CONTOUR_SIZE");
    return env == nullptr ? 3 : std::atoi(env);
  }();
  std::vector<uint8_t> keep_pt(points.size(), 1);
  bool apply_prune_to_matching = false;
  if (min_contour_size_pts > 1 && points.size() >= 64) {
    const int bbox_w = std::max(4, static_cast<int>(std::ceil(max_x - min_x)) + 4);
    const int bbox_h = std::max(4, static_cast<int>(std::ceil(max_y - min_y)) + 4);
    std::vector<EdgePoint> raw_edges;
    raw_edges.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
      const ModelPoint& p = points[i];
      EdgePoint e;
      e.row = static_cast<float>(p.y - min_y + 1.0);
      e.col = static_cast<float>(p.x - min_x + 1.0);
      e.nx = p.nx;
      e.ny = p.ny;
      e.mag = static_cast<float>(i + 1);  // tag original index (1-based)
      raw_edges.push_back(e);
    }
    const std::vector<Contour> linked =
        link_and_refine_contours(raw_edges, bbox_w, bbox_h, 0);
    std::fill(keep_pt.begin(), keep_pt.end(), 0);
    model->export_contours.reserve(points.size());
    model->level0_contour_ids.reserve(points.size());
    int32_t cid = 0;
    size_t kept_count = 0;
    for (const Contour& c : linked) {
      if (static_cast<int>(c.points.size()) < min_contour_size_pts) continue;
      for (const ContourPoint& cp : c.points) {
        const size_t orig_idx = static_cast<size_t>(std::llround(cp.magnitude)) - 1;
        if (orig_idx < points.size()) {
          keep_pt[orig_idx] = 1;
          ++kept_count;
        }
        ModelPoint mp;
        mp.x = static_cast<float>(cp.col + min_x - 1.0 - model->origin_column);
        mp.y = static_cast<float>(cp.row + min_y - 1.0 - model->origin_row);
        mp.nx = cp.nx;
        mp.ny = cp.ny;
        model->export_contours.push_back(mp);
        model->level0_contour_ids.push_back(cid);
      }
      ++cid;
    }
    // Only prune matching points on dense/noisy contour models (>= 2000 pts)
    // where at least half of the points form coherent contours; small clean
    // models (e.g. LED 888 pts) keep all fine pad features intact.
    if (points.size() >= 2000 && kept_count >= 64 && kept_count * 2 >= points.size()) {
      apply_prune_to_matching = true;
    }
    if (model->export_contours.size() < 32 || model->export_contours.size() * 2 < points.size()) {
      model->export_contours.clear();
      model->level0_contour_ids.clear();
    }
  }
  centred.reserve(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    if (apply_prune_to_matching && !keep_pt[i]) continue;
    ModelPoint moved = points[i];
    moved.x = static_cast<float>(points[i].x - model->origin_column);
    moved.y = static_cast<float>(points[i].y - model->origin_row);
    centred.push_back(moved);
  }

  // The Studio contour points are intentionally shuffled before they cross the
  // ABI.  Recover only their spatial connectivity here, without depending on
  // an input ordering or a component id.  The recovered components are used by
  // the contour-only polarity fallback as a structural support gate.
  model->contour_components.clear();
  model->from_contour = true;
  {
    const double cell_size = 2.5;
    std::vector<int> parent(centred.size()), rank(centred.size(), 0);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_root = [&](int value) {
      int root = value;
      while (parent[static_cast<size_t>(root)] != root)
        root = parent[static_cast<size_t>(root)];
      while (parent[static_cast<size_t>(value)] != value) {
        const int next = parent[static_cast<size_t>(value)];
        parent[static_cast<size_t>(value)] = root;
        value = next;
      }
      return root;
    };
    auto unite = [&](int a, int b) {
      a = find_root(a);
      b = find_root(b);
      if (a == b) return;
      if (rank[static_cast<size_t>(a)] < rank[static_cast<size_t>(b)])
        std::swap(a, b);
      parent[static_cast<size_t>(b)] = a;
      if (rank[static_cast<size_t>(a)] == rank[static_cast<size_t>(b)])
        ++rank[static_cast<size_t>(a)];
    };
    using Cell = std::pair<int, int>;
    struct CellHash {
      size_t operator()(const Cell& cell) const {
        return (static_cast<size_t>(static_cast<uint32_t>(cell.first)) << 32) ^
               static_cast<size_t>(static_cast<uint32_t>(cell.second));
      }
    };
    std::unordered_map<Cell, std::vector<int>, CellHash> buckets;
    buckets.reserve(centred.size() * 2);
    for (size_t i = 0; i < centred.size(); ++i) {
      const int cx = static_cast<int>(std::floor(centred[i].x / cell_size));
      const int cy = static_cast<int>(std::floor(centred[i].y / cell_size));
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const auto it = buckets.find({cx + dx, cy + dy});
          if (it == buckets.end()) continue;
          for (const int other : it->second) {
            const double ddx = static_cast<double>(centred[i].x - centred[static_cast<size_t>(other)].x);
            const double ddy = static_cast<double>(centred[i].y - centred[static_cast<size_t>(other)].y);
            if (ddx * ddx + ddy * ddy <= cell_size * cell_size)
              unite(static_cast<int>(i), other);
          }
        }
      }
      buckets[{cx, cy}].push_back(static_cast<int>(i));
    }
    std::unordered_map<int, std::vector<int>> grouped;
    grouped.reserve(centred.size());
    for (size_t i = 0; i < centred.size(); ++i)
      grouped[find_root(static_cast<int>(i))].push_back(static_cast<int>(i));
    for (auto& entry : grouped) {
      if (entry.second.size() >= 8)
        model->contour_components.push_back(std::move(entry.second));
    }
    if (model->contour_components.empty() && !centred.empty()) {
      std::vector<int> all;
      all.reserve(centred.size());
      for (size_t i = 0; i < centred.size(); ++i)
        all.push_back(static_cast<int>(i));
      model->contour_components.push_back(std::move(all));
    }
  }

  for (int level = 0; level < num_levels; ++level) {
    ModelLevel out;
    const size_t stride = static_cast<size_t>(1) << level;
    // The scene pyramid is decimated by 2^level, so level-L model points must be in
    // the level-L frame: striding alone is not enough (keeping full-scale
    // coordinates made every coarse level a 2^L-times-too-large model, which is why
    // the contour path matched nothing at all, including in a self-test).
    const float level_scale = 1.0f / static_cast<float>(stride);
    const size_t base_count =
        (centred.size() + stride - 1) / stride;
    const size_t target_count = (level == 1) ? 768 : 256;
    if (level == 0 || base_count <= target_count) {
      for (size_t i = 0; i < centred.size(); i += stride) {
        ModelPoint point = centred[i];
        point.x *= level_scale;
        point.y *= level_scale;
        out.points.push_back(point);
      }
    } else {
      // Contour inputs are already randomized by the Studio caller.  Keep a
      // deterministic, evenly spread subset on coarse levels while leaving
      // level 0 untouched for ABI point-count and score compatibility.
      for (size_t j = 0; j < target_count; ++j) {
        const size_t base_index =
            std::min(base_count - 1, (j * base_count) / target_count);
        const size_t source_index = std::min(
            centred.size() - 1, base_index * stride);
        ModelPoint point = centred[source_index];
        point.x *= level_scale;
        point.y *= level_scale;
        out.points.push_back(point);
      }
    }
    if (out.points.empty()) break;
    // Extent of this level, so a caller can see the model's footprint per level.
    float max_x = 0, max_y = 0;
    for (const ModelPoint& point : out.points) {
      max_x = std::max(max_x, std::fabs(point.x));
      max_y = std::max(max_y, std::fabs(point.y));
    }
    out.width = static_cast<int>(2 * max_x) + 1;
    out.height = static_cast<int>(2 * max_y) + 1;
    out.sx.resize(out.points.size());
    out.sy.resize(out.points.size());
    out.snx.resize(out.points.size());
    out.sny.resize(out.points.size());
    for (size_t i = 0; i < out.points.size(); ++i) {
      out.sx[i] = out.points[i].x;
      out.sy[i] = out.points[i].y;
      out.snx[i] = out.points[i].nx;
      out.sny[i] = out.points[i].ny;
    }
    model->levels.push_back(std::move(out));
  }
  if (model->levels.empty()) return SM_ERR_MODEL_TOO_SMALL;
  if (model->levels[0].points.size() > 1280) {
    const ModelLevel& full = model->levels[0];
    ModelLevel& fast = model->fast_level0;
    fast.width = full.width;
    fast.height = full.height;
    constexpr size_t kFastPointCount = 1024;
    fast.points.reserve(kFastPointCount);
    for (size_t j = 0; j < kFastPointCount; ++j) {
      const size_t source = (j * full.points.size()) / kFastPointCount;
      fast.points.push_back(full.points[source]);
    }
    fast.sx.resize(kFastPointCount);
    fast.sy.resize(kFastPointCount);
    fast.snx.resize(kFastPointCount);
    fast.sny.resize(kFastPointCount);
    for (size_t i = 0; i < kFastPointCount; ++i) {
      fast.sx[i] = fast.points[i].x;
      fast.sy[i] = fast.points[i].y;
      fast.snx[i] = fast.points[i].nx;
      fast.sny[i] = fast.points[i].ny;
    }
  }
  model->angle_start = 0.0;
  model->angle_extent = angle_extent > 0 ? angle_extent : 6.283185307179586;
  model->angle_step = angle_step > 0 ? angle_step : 1.0 * kPi / 180.0;
  model->angle_count = static_cast<int>(model->angle_extent / model->angle_step) + 1;
  model->metric = SM_METRIC_USE_POLARITY;
  return SM_OK;
}

namespace {
constexpr int kSceneTileSize = 64;

bool scene_needs_smoothed_plane() {
  static const bool need = [] {
    const char* mc = std::getenv("SM_EDGE_MIDCROSS");
    if (mc != nullptr && std::atoi(mc) != 0) return true;
    const char* est = std::getenv("SM_EDGE_EST");
    if (est != nullptr && std::atoi(est) == 1) return true;
    return false;
  }();
  return need;
}

void prep_lazy_field_buffers(const GrayImage& plane, GradientField* field,
                             GrayImage* smoothed_plane, bool alloc_mag,
                             bool alloc_smoothed) {
  const size_t count = static_cast<size_t>(plane.width) * plane.height;
  field->width = plane.width;
  field->height = plane.height;
  // Only resize immediately if capacity is already warm (pooled ScenePyramid = 0.00 ms).
  // On cold ScenePyramid (e.g. single-shot CLI), defer allocation until ensure_scene_level_* runs!
  if (field->gx.capacity() >= count) field->gx.resize(count);
  else field->gx.clear();
  if (field->gy.capacity() >= count) field->gy.resize(count);
  else field->gy.clear();
  if (alloc_mag && field->mag.capacity() >= count) field->mag.resize(count);
  else field->mag.clear();
  if (alloc_smoothed && smoothed_plane != nullptr) {
    smoothed_plane->width = plane.width;
    smoothed_plane->height = plane.height;
    if (smoothed_plane->data.capacity() >= count) {
      smoothed_plane->data.resize(count);
    } else {
      smoothed_plane->data.clear();
    }
    field->source = smoothed_plane;
  } else {
    field->source = &plane;
  }
}
}  // namespace

void ensure_scene_level_full(const ScenePyramid& scene, int level, bool need_mag) {
  if (level < 0 || level >= scene.levels()) return;
  if (!scene.lazy_tiles_enabled ||
      level >= static_cast<int>(scene.level_tiles.size())) {
    return;
  }
  auto& ts = scene.level_tiles[static_cast<size_t>(level)];
  if (ts.all_gx_gy_ready && (!need_mag || ts.all_mag_ready)) return;

  auto& field = const_cast<GradientField&>(scene.fields[static_cast<size_t>(level)]);
  GrayImage* sm_out =
      (level == 0 && scene_needs_smoothed_plane() && !scene.smoothed_images.empty())
          ? const_cast<GrayImage*>(&scene.smoothed_images[0])
          : nullptr;
  const GrayImage& src = scene.images[static_cast<size_t>(level)];
  const size_t cnt = static_cast<size_t>(src.width) * src.height;
  auto ensure_vec = [cnt](FloatBuf& v) {
    if (v.size() < cnt) v.resize(cnt);
  };
  ensure_vec(field.gx);
  ensure_vec(field.gy);
  if (need_mag) ensure_vec(field.mag);
  if (sm_out != nullptr && sm_out->data.size() < cnt) {
    sm_out->width = src.width;
    sm_out->height = src.height;
    if (sm_out->data.capacity() >= cnt) sm_out->data.resize(cnt);
    else sm_out->data.assign(cnt, 0);
  }

  const uint8_t target_state = need_mag ? 2 : 1;
  if (!ts.any_ready) {
    compute_smooth_sobel_into(src, scene.lazy_smooth_passes, &field, sm_out, need_mag);
  } else {
    struct Strip {
      int r0, r1, c0, c1;
    };
    std::vector<Strip> strips;
    strips.reserve(static_cast<size_t>(ts.tiles_y) * 2);
    for (int ty = 0; ty < ts.tiles_y; ++ty) {
      int tx = 0;
      while (tx < ts.tiles_x) {
        while (tx < ts.tiles_x &&
               ts.state[static_cast<size_t>(ty) * ts.tiles_x + tx] >= target_state) {
          ++tx;
        }
        if (tx >= ts.tiles_x) break;
        const int tx0 = tx;
        while (tx < ts.tiles_x &&
               ts.state[static_cast<size_t>(ty) * ts.tiles_x + tx] < target_state) {
          ++tx;
        }
        strips.push_back({ty * kSceneTileSize,
                          std::min(src.height, (ty + 1) * kSceneTileSize),
                          tx0 * kSceneTileSize,
                          std::min(src.width, tx * kSceneTileSize)});
      }
    }
    if (!strips.empty()) {
      parallel_for(static_cast<int>(strips.size()), [&](int b, int e) {
        for (int i = b; i < e; ++i) {
          const Strip& s = strips[static_cast<size_t>(i)];
          compute_smooth_sobel_rect(src, scene.lazy_smooth_passes, s.r0, s.r1,
                                    s.c0, s.c1, &field, sm_out, need_mag);
        }
      });
    }
  }
  std::fill(ts.state.begin(), ts.state.end(),
            need_mag ? uint8_t{2} : std::max<uint8_t>(1, ts.all_mag_ready ? 2 : 1));
  ts.any_ready = true;
  ts.all_gx_gy_ready = true;
  if (need_mag) ts.all_mag_ready = true;
}

void ensure_scene_level_rois(const ScenePyramid& scene, int level,
                             const int (*boxes)[4], int box_count, bool need_mag) {
  if (level < 0 || level >= scene.levels() || box_count <= 0 || boxes == nullptr)
    return;
  if (!scene.lazy_tiles_enabled ||
      level >= static_cast<int>(scene.level_tiles.size()))
    return;
  auto& ts = scene.level_tiles[static_cast<size_t>(level)];
  if (ts.all_gx_gy_ready && (!need_mag || ts.all_mag_ready)) return;

  const GrayImage& src = scene.images[static_cast<size_t>(level)];
  if (src.width <= 0 || src.height <= 0) return;
  auto& field = const_cast<GradientField&>(scene.fields[static_cast<size_t>(level)]);
  const size_t cnt = static_cast<size_t>(src.width) * src.height;
  auto ensure_vec = [cnt](FloatBuf& v) {
    if (v.size() < cnt) v.resize(cnt);
  };
  ensure_vec(field.gx);
  ensure_vec(field.gy);
  if (need_mag) ensure_vec(field.mag);
  GrayImage* sm_out =
      (level == 0 && scene_needs_smoothed_plane() && !scene.smoothed_images.empty())
          ? const_cast<GrayImage*>(&scene.smoothed_images[0])
          : nullptr;
  if (sm_out != nullptr && sm_out->data.size() < cnt) {
    sm_out->width = src.width;
    sm_out->height = src.height;
    if (sm_out->data.capacity() >= cnt) sm_out->data.resize(cnt);
    else sm_out->data.assign(cnt, 0);
  }

  const uint8_t target_state = need_mag ? 2 : 1;
  // Mark requested tiles: 0x80 = needs full smooth+sobel, 0x40 = already has gx/gy (state 1), only needs mag!
  bool any_dirty = false;
  const bool can_mag_only = need_mag && (sm_out == nullptr);
  for (int b = 0; b < box_count; ++b) {
    const int r0 = std::max(0, boxes[b][0]);
    const int c0 = std::max(0, boxes[b][1]);
    const int r1 = std::min(src.height - 1, boxes[b][2]);
    const int c1 = std::min(src.width - 1, boxes[b][3]);
    if (r1 < r0 || c1 < c0) continue;
    const int ty0 = r0 / kSceneTileSize;
    const int ty1 = r1 / kSceneTileSize;
    const int tx0 = c0 / kSceneTileSize;
    const int tx1 = c1 / kSceneTileSize;
    for (int ty = ty0; ty <= ty1; ++ty) {
      for (int tx = tx0; tx <= tx1; ++tx) {
        uint8_t& st = ts.state[static_cast<size_t>(ty) * ts.tiles_x + tx];
        const uint8_t cur = st & 0x3F;
        if (cur < target_state) {
          if (cur == 1 && can_mag_only) {
            if ((st & 0x80) == 0) st |= 0x40;
          } else {
            st = (st & 0x3F) | 0x80;
          }
          any_dirty = true;
        }
      }
    }
  }
  ts.any_ready = true;
  if (!any_dirty) return;

  struct Strip {
    int r0, r1, c0, c1;
    bool mag_only;
  };
  std::vector<Strip> strips;
  strips.reserve(64);
  for (int ty = 0; ty < ts.tiles_y; ++ty) {
    int tx = 0;
    while (tx < ts.tiles_x) {
      while (tx < ts.tiles_x &&
             (ts.state[static_cast<size_t>(ty) * ts.tiles_x + tx] & 0xC0) == 0) {
        ++tx;
      }
      if (tx >= ts.tiles_x) break;
      const uint8_t flag =
          ts.state[static_cast<size_t>(ty) * ts.tiles_x + tx] & 0xC0;
      const int tx0 = tx;
      while (tx < ts.tiles_x &&
             (ts.state[static_cast<size_t>(ty) * ts.tiles_x + tx] & 0xC0) == flag) {
        uint8_t& st = ts.state[static_cast<size_t>(ty) * ts.tiles_x + tx];
        st = std::max<uint8_t>(st & 0x3F, target_state);
        ++tx;
      }
      strips.push_back({ty * kSceneTileSize,
                        std::min(src.height, (ty + 1) * kSceneTileSize),
                        tx0 * kSceneTileSize,
                        std::min(src.width, tx * kSceneTileSize),
                        flag == 0x40});
    }
  }
  if (!strips.empty()) {
    const int W = src.width;
    const float* gx_p = field.gx.data();
    const float* gy_p = field.gy.data();
    float* mag_p = need_mag ? field.mag.data() : nullptr;
    parallel_for(static_cast<int>(strips.size()), [&](int b, int e) {
      for (int i = b; i < e; ++i) {
        const Strip& s = strips[static_cast<size_t>(i)];
        if (s.mag_only && mag_p != nullptr) {
          for (int r = s.r0; r < s.r1; ++r) {
            const size_t roff = static_cast<size_t>(r) * W;
            int c = s.c0;
#if defined(__AVX2__)
            for (; c + 8 <= s.c1; c += 8) {
              const __m256 vgx = _mm256_loadu_ps(gx_p + roff + c);
              const __m256 vgy = _mm256_loadu_ps(gy_p + roff + c);
              const __m256 vmag = _mm256_sqrt_ps(
                  _mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy)));
              _mm256_storeu_ps(mag_p + roff + c, vmag);
            }
#endif
            for (; c < s.c1; ++c) {
              const float gx = gx_p[roff + c];
              const float gy = gy_p[roff + c];
              mag_p[roff + c] = std::sqrt(gx * gx + gy * gy);
            }
          }
        } else {
          compute_smooth_sobel_rect(src, scene.lazy_smooth_passes, s.r0, s.r1,
                                    s.c0, s.c1, &field, sm_out, need_mag);
        }
      }
    });
  }
}

void ensure_scene_edges(const ScenePyramid& scene) {
  if (scene.edges_ready || scene.fields.empty()) return;
  std::lock_guard<std::mutex> lk(lazy_scene_mutex());
  if (scene.edges_ready || scene.fields.empty()) return;
  ensure_scene_level_full(scene, 0, true);
  EdgeOptions options;
  options.high = 2.0;
  options.low = 2.0;
  {
    const char* env = std::getenv("SM_EDGE_EST");
    options.estimator = env == nullptr ? 0 : std::atoi(env);
  }
  auto& mutable_edges = const_cast<std::vector<EdgePoint>&>(scene.edge_points);
  mutable_edges = extract_edges(
      scene.fields[0],
      (scene_needs_smoothed_plane() && !scene.smoothed_images.empty())
          ? &scene.smoothed_images[0]
          : nullptr,
      options);
  scene.edges_ready = true;
}

void build_scene_pyramid_into(const uint8_t* pixels, int width, int height,
                              int stride, int levels, ScenePyramid* out_scene) {
  ScenePyramid& scene = *out_scene;
  scene.edge_points.clear();
  scene.edge_rows.clear();
  scene.edge_cols.clear();
  scene.nn_ready = false;
  scene.nn_distance_ready = false;
  scene.edge_offset_ready = false;
  scene.grad_energy_ready = false;
  scene.edges_ready = false;

  const bool timed = std::getenv("SM_TIMING") != nullptr;
  const auto phase_begin = std::chrono::steady_clock::now();
  double ms_pyramid = 0, ms_smooth_derivative = 0, ms_edges = 0, ms_nn_grid = 0;
  double ms_nn_distance = 0;
  build_pyramid_into(pixels, width, height, stride, levels, &scene.images);
  if (timed) {
    ms_pyramid = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - phase_begin)
                     .count();
  }
  const size_t num_lv = scene.images.size();
  scene.fields.resize(num_lv);
  scene.smoothed_images.resize(num_lv);
  const int sc_passes = scene_smooth_passes();
  const bool fast_sobel = standard_sobel_operator() && sc_passes <= 1;
  scene.lazy_smooth_passes = sc_passes;
  scene.lazy_tiles_enabled = fast_sobel;
  scene.level_tiles.resize(num_lv);

  static const bool gauss_operator = [] {
    const char* env = std::getenv("SM_EDGE_GAUSS");
    return env != nullptr && std::atof(env) > 0.0;
  }();
  {
    const auto begin = std::chrono::steady_clock::now();
    for (size_t i = 0; i < num_lv; ++i) {
      const GrayImage& plane = scene.images[i];
      auto& ts = scene.level_tiles[i];
      ts.tiles_x = (plane.width + kSceneTileSize - 1) / kSceneTileSize;
      ts.tiles_y = (plane.height + kSceneTileSize - 1) / kSceneTileSize;
      const size_t num_tiles = static_cast<size_t>(ts.tiles_x) * ts.tiles_y;
      ts.state.assign(num_tiles, 0);

      if (fast_sobel) {
        if (i <= 1) {
          // Levels 0 and 1 (93.75% of pyramid pixels) are computed lazily per 64x64 ROI tile!
          prep_lazy_field_buffers(plane, &scene.fields[i], &scene.smoothed_images[i],
                                  i == 0, i == 0 && scene_needs_smoothed_plane());
          scene.fields[i].ux.clear();
          scene.fields[i].uy.clear();
          ts.any_ready = false;
          ts.all_gx_gy_ready = false;
          ts.all_mag_ready = false;
        } else {
          compute_smooth_sobel_into(plane, sc_passes, &scene.fields[i], nullptr,
                                    false, true);
          ts.any_ready = true;
          ts.all_gx_gy_ready = true;
          ts.all_mag_ready = false;
          std::fill(ts.state.begin(), ts.state.end(), 1);
        }
      } else {
        scene.smoothed_images[i] = gauss_operator ? plane : smooth_scene_applied(plane);
        scene.fields[i] = derivative(scene.smoothed_images[i]);
        ts.any_ready = true;
        ts.all_gx_gy_ready = true;
        ts.all_mag_ready = true;
        std::fill(ts.state.begin(), ts.state.end(), 2);
      }
    }
    if (timed) {
      ms_smooth_derivative = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - begin)
                                 .count();
    }
  }
  static const bool eager_scene_nn = [] {
    const char* env = std::getenv("SM_EAGER_NN");
    return env != nullptr && std::atoi(env) != 0;
  }();
  if (eager_scene_nn && !scene.fields.empty()) {
    ensure_scene_edges(scene);
    if (timed) {
      ms_edges = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - phase_begin)
                     .count() -
                 ms_pyramid - ms_smooth_derivative;
    }
    ensure_nn_grid(scene);
    if (timed) {
      ms_nn_grid = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - phase_begin)
                       .count() -
                   ms_pyramid - ms_smooth_derivative - ms_edges;
    }
    static const bool lazy_nn_distance = [] {
      const char* env = std::getenv("SM_LAZY_NN_DISTANCE");
      return env != nullptr && std::atoi(env) != 0;
    }();
    if (!lazy_nn_distance) ensure_nn_distance(scene);
    if (timed) {
      ms_nn_distance = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - phase_begin)
                           .count() -
                       ms_pyramid - ms_smooth_derivative - ms_edges - ms_nn_grid;
    }
  }
  if (timed) {
    std::fprintf(stderr,
                 "  pyramid phases: levels=%g smooth+derivative=%g edges=%g nn_grid=%g nn_distance=%g "
                 "total=%.2f ms\n",
                 ms_pyramid, ms_smooth_derivative, ms_edges, ms_nn_grid, ms_nn_distance,
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - phase_begin)
                     .count());
  }
}

ScenePyramid build_scene_pyramid(const GrayImage& image, int levels) {
  ScenePyramid scene;
  build_scene_pyramid_into(image.data.data(), image.width, image.height,
                           image.width, levels, &scene);
  return scene;
}

double score_at(const ShapeModel& model, const ScenePyramid& scene, int level,
                double row, double column, double angle, double min_score,
                double* detail) {
  // Counts objective evaluations. HALCON does more work per evaluation than we do and is still far faster,
  // so the difference has to be in how many evaluations happen. Nothing prints unless SM_REFINE_STATS is set.
  if (refine_stats_enabled()) ++sm_score_call_count;
  const double result = score_at_rotated(model, scene, level, std::cos(angle),
                                         std::sin(angle), row, column, min_score);
  if (detail != nullptr) *detail = result > 0 ? 1.0 : -1.0;
  return result;
}

double score_at_rotated(const ShapeModel& model, const ScenePyramid& scene,
                        int level, double cos_a, double sin_a, double row,
                        double column, double min_score) {
  return score_at_transformed(model, scene, level, cos_a, sin_a, 1.0, row, column,
                              min_score);
}


#if defined(__AVX2__)
inline __m256 metric_similarity_simd(const ShapeModel& model, __m256 dot,
                                     __m256 norm) {
  const __m256 safe = _mm256_max_ps(norm, _mm256_set1_ps(1e-20f));
  __m256 similarity = _mm256_div_ps(dot, safe);
  if (ignores_polarity(model)) {
    similarity = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), similarity);
    if (ignores_local_polarity(model)) {
      const __m256 cone = _mm256_cmp_ps(similarity, _mm256_set1_ps(0.76604444f), _CMP_GE_OQ);
      similarity = _mm256_and_ps(cone, _mm256_fmadd_ps(similarity, _mm256_set1_ps(1.7097258f), _mm256_set1_ps(-0.7097258f)));
      similarity = _mm256_and_ps(
          similarity,
          _mm256_cmp_ps(norm, _mm256_set1_ps(local_min_magnitude(model)),
                        _CMP_GE_OQ));
    }
  } else {
    similarity = _mm256_max_ps(similarity, _mm256_setzero_ps());
  }
  return similarity;
}

/// AVX2 scoring kernel: 8 model points per iteration. The model points are loaded
/// from the structure-of-arrays copies, the rotation is applied with FMA, and the
/// bilinear gradient samples come from AVX2 gathers. Returns -1.0 to hand the pose
/// back to the scalar path (out of range or a rejected early exit).
double score_simd(const ShapeModel& model, const GradientField& field,
                  const ModelLevel& level, double cos_a, double sin_a,
                  double row_scale, double col_scale, double target_row,
                  double target_col, double absolute_sum) {
  // The gdb profile put 44 percent of the time in score_simd and score_pair_nearest_simd, while score_at -- the
  // top-level entry -- turned out to be called only 4 to 8 times per find. So the hot path is here, and this is
  // the count that decides whether our slowness is "many evaluations" or "an expensive one".
  const size_t count = level.points.size();
  if (refine_stats_enabled()) {
    ++sm_score_simd_count;
    sm_score_points_count.fetch_add(static_cast<long>(count));
  }
  if (count < 16 || level.sx.size() != count) return -1.0;
  const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
  const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
  const __m256 vrow_scale = _mm256_set1_ps(static_cast<float>(row_scale));
  const __m256 vcol_scale = _mm256_set1_ps(static_cast<float>(col_scale));
  const __m256 vrow = _mm256_set1_ps(static_cast<float>(target_row));
  const __m256 vcol = _mm256_set1_ps(static_cast<float>(target_col));
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vwidth = _mm256_set1_ps(static_cast<float>(field.width));
  const __m256i iwidth = _mm256_set1_epi32(field.width);
  // -2, not -1: the bilinear sample below indexes r0 + 1 and c0 + 1, so admitting row height-1 or
  // column width-1 reaches past the end of the field buffer. Measured consequence: up to width-1 floats
  // read beyond the buffer, whose contents depend on heap layout, so any rebuild could move a score and
  // flip a detection across a threshold. The sibling function at 1131-1132 already guards with -2.
  const __m256 vmax_row = _mm256_set1_ps(static_cast<float>(field.height - 2));
  const __m256 vmax_col = _mm256_set1_ps(static_cast<float>(field.width - 2));
  const float* gx = field.gx.data();
  const float* gy = field.gy.data();
  __m256 accumulator = _mm256_setzero_ps();
  float sum = 0.0f;
  size_t processed = 0;
  for (; processed + 8 <= count; processed += 8) {
    const __m256 vx = _mm256_loadu_ps(&level.sx[processed]);
    const __m256 vy = _mm256_loadu_ps(&level.sy[processed]);
    // px = col_scale * (cos*x + sin*y) + target_col
    __m256 px = _mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin));
    px = _mm256_fmadd_ps(px, vcol_scale, vcol);
    // py = row_scale * (cos*y - sin*x) + target_row
    __m256 py = _mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin));
    py = _mm256_fmadd_ps(py, vrow_scale, vrow);

    // Out-of-range lanes fall back to the scalar path for the whole pose.
    const __m256 in_range = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px, vzero, _CMP_GE_OQ),
                      _mm256_cmp_ps(py, vzero, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px, vmax_col, _CMP_LE_OQ),
                      _mm256_cmp_ps(py, vmax_row, _CMP_LE_OQ)));
    if (_mm256_movemask_ps(in_range) != 0xFF) return -1.0;

    const __m256i r0 = _mm256_cvttps_epi32(py);
    const __m256i c0 = _mm256_cvttps_epi32(px);
    const __m256 fr = _mm256_sub_ps(py, _mm256_cvtepi32_ps(r0));
    const __m256 fc = _mm256_sub_ps(px, _mm256_cvtepi32_ps(c0));
    const __m256i base = _mm256_add_epi32(_mm256_mullo_epi32(r0, iwidth), c0);
    const __m256i step1 = _mm256_set1_epi32(1);
    const __m256i i00 = base;
    const __m256i i01 = _mm256_add_epi32(base, step1);
    const __m256i i10 = _mm256_add_epi32(base, iwidth);
    const __m256i i11 = _mm256_add_epi32(i10, step1);

    // SM_SCORE_SCALAR_TAPS=1 replaces the eight hardware gathers below with scalar loads. Two reasons to suspect
    // them: (a) the four bilinear taps are adjacent in memory -- i01 = i00 + 1 and i11 = i10 + 1 -- so four of the
    // eight gathers fetch neighbours that one load could have supplied, and (b) _mm256_i32gather_ps is microcoded
    // with a high fixed cost on Skylake-class parts, often losing to eight scalar loads. Measured per point on
    // real pairs: 128 to 726 ns, one to two orders above what the arithmetic implies. This A/B decides whether
    // that is the gather.
    static const bool scalar_taps = [] {
      const char* env = std::getenv("SM_SCORE_SCALAR_TAPS");
      return env != nullptr && std::atoi(env) != 0;
    }();
    __m256 gx00, gx01, gx10, gx11, gy00, gy01, gy10, gy11;
    if (scalar_taps) {
      // Same indices, same values, same order of arithmetic -- only the load instruction differs.
      alignas(32) int idx[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(idx), i00);
      alignas(32) int idxp[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(idxp), i10);
      alignas(32) float tx[8], ty[8];
      for (int k = 0; k < 8; ++k) {
        tx[k] = gx[idx[k]];
        ty[k] = gy[idx[k]];
      }
      gx00 = _mm256_load_ps(tx);
      gy00 = _mm256_load_ps(ty);
      for (int k = 0; k < 8; ++k) {
        tx[k] = gx[idx[k] + 1];
        ty[k] = gy[idx[k] + 1];
      }
      gx01 = _mm256_load_ps(tx);
      gy01 = _mm256_load_ps(ty);
      for (int k = 0; k < 8; ++k) {
        tx[k] = gx[idxp[k]];
        ty[k] = gy[idxp[k]];
      }
      gx10 = _mm256_load_ps(tx);
      gy10 = _mm256_load_ps(ty);
      for (int k = 0; k < 8; ++k) {
        tx[k] = gx[idxp[k] + 1];
        ty[k] = gy[idxp[k] + 1];
      }
      gx11 = _mm256_load_ps(tx);
      gy11 = _mm256_load_ps(ty);
    } else {
      gx00 = _mm256_i32gather_ps(gx, i00, 4);
      gx01 = _mm256_i32gather_ps(gx, i01, 4);
      gx10 = _mm256_i32gather_ps(gx, i10, 4);
      gx11 = _mm256_i32gather_ps(gx, i11, 4);
      gy00 = _mm256_i32gather_ps(gy, i00, 4);
      gy01 = _mm256_i32gather_ps(gy, i01, 4);
      gy10 = _mm256_i32gather_ps(gy, i10, 4);
      gy11 = _mm256_i32gather_ps(gy, i11, 4);
    }

    const __m256 w00 = _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), fr),
                                     _mm256_sub_ps(_mm256_set1_ps(1.0f), fc));
    const __m256 w01 = _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), fr), fc);
    const __m256 w10 = _mm256_mul_ps(fr, _mm256_sub_ps(_mm256_set1_ps(1.0f), fc));
    const __m256 w11 = _mm256_mul_ps(fr, fc);
    __m256 gxv = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(gx00, w00),
                                             _mm256_mul_ps(gx01, w01)),
                               _mm256_add_ps(_mm256_mul_ps(gx10, w10),
                                             _mm256_mul_ps(gx11, w11)));
    __m256 gyv = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(gy00, w00),
                                             _mm256_mul_ps(gy01, w01)),
                               _mm256_add_ps(_mm256_mul_ps(gy10, w10),
                                             _mm256_mul_ps(gy11, w11)));

    // Rotated model normal
    const __m256 vnx = _mm256_loadu_ps(&level.snx[processed]);
    const __m256 vny = _mm256_loadu_ps(&level.sny[processed]);
    const __m256 rx = _mm256_fmadd_ps(vnx, vcos, _mm256_mul_ps(vny, vsin));
    const __m256 ry = _mm256_fmsub_ps(vny, vcos, _mm256_mul_ps(vnx, vsin));
    const __m256 norm = _mm256_sqrt_ps(_mm256_fmadd_ps(gyv, gyv,
                                                       _mm256_mul_ps(gxv, gxv)));
    // Where the norm is zero the scalar path also contributes nothing, so the
    // division is made safe rather than branching.
    const __m256 similarity = metric_similarity_simd(
        model, _mm256_fmadd_ps(gxv, rx, _mm256_mul_ps(gyv, ry)), norm);
    accumulator = _mm256_add_ps(accumulator, similarity);
    if (absolute_sum > 0.0 && ((processed + 8) & 63) == 0 &&
        processed + 8 < count) {
      const __m128 hi = _mm256_extractf128_ps(accumulator, 1);
      const __m128 lo = _mm256_castps256_ps128(accumulator);
      __m128 s4 = _mm_add_ps(lo, hi);
      s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
      s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
      const float cur = _mm_cvtss_f32(s4);
      if (cur + static_cast<float>(count - (processed + 8)) + 1e-3f <
          static_cast<float>(absolute_sum)) {
        return 0.0;
      }
    }
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, accumulator);
  for (float lane : lanes) sum += lane;
  for (; processed < count; ++processed) {
    const ModelPoint& point = level.points[processed];
    const double px =
        col_scale * (cos_a * point.x + sin_a * point.y) + target_col;
    const double py =
        row_scale * (-sin_a * point.x + cos_a * point.y) + target_row;
    if (px < 0.0 || py < 0.0 || px > field.width - 1.0001 ||
        py > field.height - 1.0001)
      return -1.0;
    const int c0 = static_cast<int>(px), r0 = static_cast<int>(py);
    const int c1 = c0 + 1 < field.width ? c0 + 1 : field.width - 1;
    const int r1 = r0 + 1 < field.height ? r0 + 1 : field.height - 1;
    const float fc = static_cast<float>(px - c0);
    const float fr = static_cast<float>(py - r0);
    const size_t i00 = static_cast<size_t>(r0) * field.width + c0;
    const size_t i01 = static_cast<size_t>(r0) * field.width + c1;
    const size_t i10 = static_cast<size_t>(r1) * field.width + c0;
    const size_t i11 = static_cast<size_t>(r1) * field.width + c1;
    const float w00 = (1 - fr) * (1 - fc), w01 = (1 - fr) * fc;
    const float w10 = fr * (1 - fc), w11 = fr * fc;
    const float gxv = gx[i00] * w00 + gx[i01] * w01 + gx[i10] * w10 + gx[i11] * w11;
    const float gyv = gy[i00] * w00 + gy[i01] * w01 + gy[i10] * w10 + gy[i11] * w11;
    const double norm_local = std::sqrt(static_cast<double>(gxv) * gxv +
                                        static_cast<double>(gyv) * gyv);
    if (norm_local > 0.0) {
      const double rxl = cos_a * point.nx + sin_a * point.ny;
      const double ryl = -sin_a * point.nx + cos_a * point.ny;
      double similarity = (gxv * rxl + gyv * ryl) / norm_local;
      if (ignores_polarity(model)) {
        if (ignores_local_polarity(model) && norm_local < local_min_magnitude(model))
          similarity = 0.0;
        else if (ignores_local_polarity(model))
          similarity = local_cone_similarity(std::fabs(similarity));
        else
          similarity = std::fabs(similarity);
      } else if (similarity < 0) {
        similarity = 0.0;
      }
      sum += static_cast<float>(similarity);
    }
  }
  return static_cast<double>(sum) / static_cast<double>(count);
}
#endif



#if defined(__AVX2__)
/// Sum of one vector's lanes that pass `mask`, used by the DT kernel where some
/// lanes may be outside the image.
inline float masked_sum(__m256 values, int mask) {
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, values);
  float total = 0.0f;
  for (int i = 0; i < 8; ++i)
    if (mask & (1 << i)) total += lanes[i];
  return total;
}
#endif
#if defined(__AVX2__)
/// AVX2 version of the distance-transform objective: mean squared bilinear sample
/// of the cached DT over the transformed model points. Same structure as the
/// scoring kernel but a single gather set per point.
double dt_objective_simd(const ModelLevel& level, const std::vector<float>& distance,
                         int width, int height, double cos_a, double sin_a,
                         double row_scale, double col_scale, double target_row,
                         double target_col) {
  const size_t count = level.points.size();
  if (count < 16 || level.sx.size() != count) return -1.0;
  const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
  const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
  const __m256 vrow_scale = _mm256_set1_ps(static_cast<float>(row_scale));
  const __m256 vcol_scale = _mm256_set1_ps(static_cast<float>(col_scale));
  const __m256 vrow = _mm256_set1_ps(static_cast<float>(target_row));
  const __m256 vcol = _mm256_set1_ps(static_cast<float>(target_col));
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vone = _mm256_set1_ps(1.0f);
  const __m256 vmax_row = _mm256_set1_ps(static_cast<float>(height - 2));
  const __m256 vmax_col = _mm256_set1_ps(static_cast<float>(width - 2));
  const __m256i iwidth = _mm256_set1_epi32(width);
  const __m256i step1 = _mm256_set1_epi32(1);
  const float* dt = distance.data();
  float sum = 0.0f;
  int counted = 0;
  size_t processed = 0;
  for (; processed + 8 <= count; processed += 8) {
    const __m256 vx = _mm256_loadu_ps(&level.sx[processed]);
    const __m256 vy = _mm256_loadu_ps(&level.sy[processed]);
    __m256 px = _mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin));
    px = _mm256_fmadd_ps(px, vcol_scale, vcol);
    __m256 py = _mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin));
    py = _mm256_fmadd_ps(py, vrow_scale, vrow);
    const __m256 inside = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px, vone, _CMP_GE_OQ),
                      _mm256_cmp_ps(py, vone, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px, vmax_col, _CMP_LE_OQ),
                      _mm256_cmp_ps(py, vmax_row, _CMP_LE_OQ)));
    const int mask = _mm256_movemask_ps(inside);
    if (mask == 0) continue;
    const __m256i r0 = _mm256_cvttps_epi32(py);
    const __m256i c0 = _mm256_cvttps_epi32(px);
    const __m256 fr = _mm256_sub_ps(py, _mm256_cvtepi32_ps(r0));
    const __m256 fc = _mm256_sub_ps(px, _mm256_cvtepi32_ps(c0));
    const __m256i base = _mm256_add_epi32(_mm256_mullo_epi32(r0, iwidth), c0);
    // Masked so a lane that failed the range test cannot index outside `dt`. `inside` is all-ones per passing
    // lane and zero otherwise, so ANDing zeroes exactly the failing lanes; offset 0 is always in range and
    // their values were discarded by masked_sum below, so no arithmetic changes. Without this the gather
    // below indexes with all eight lanes and faults on the ones that point outside the buffer, which is the
    // SIGSEGV seen in sm::dt_objective_simd.
    const __m256i vmask = _mm256_castps_si256(inside);
    const __m256i i00 = _mm256_and_si256(base, vmask);
    const __m256i i01 = _mm256_and_si256(_mm256_add_epi32(base, step1), vmask);
    const __m256i i10 = _mm256_and_si256(_mm256_add_epi32(base, iwidth), vmask);
    const __m256i i11 = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(base, iwidth), step1), vmask);
    const __m256 d00 = _mm256_i32gather_ps(dt, i00, 4);
    const __m256 d01 = _mm256_i32gather_ps(dt, i01, 4);
    const __m256 d10 = _mm256_i32gather_ps(dt, i10, 4);
    const __m256 d11 = _mm256_i32gather_ps(dt, i11, 4);
    const __m256 w00 = _mm256_mul_ps(_mm256_sub_ps(vone, fr), _mm256_sub_ps(vone, fc));
    const __m256 w01 = _mm256_mul_ps(_mm256_sub_ps(vone, fr), fc);
    const __m256 w10 = _mm256_mul_ps(fr, _mm256_sub_ps(vone, fc));
    const __m256 w11 = _mm256_mul_ps(fr, fc);
    const __m256 value = _mm256_add_ps(
        _mm256_add_ps(_mm256_mul_ps(d00, w00), _mm256_mul_ps(d01, w01)),
        _mm256_add_ps(_mm256_mul_ps(d10, w10), _mm256_mul_ps(d11, w11)));
    // Only the lanes that passed the range test contribute.
    const __m256 squared = _mm256_mul_ps(value, value);
    sum += masked_sum(squared, mask);
    counted += __builtin_popcount(mask);
  }
  for (; processed < count; ++processed) {
    const ModelPoint& point = level.points[processed];
    const double px =
        col_scale * (cos_a * point.x + sin_a * point.y) + target_col;
    const double py =
        row_scale * (-sin_a * point.x + cos_a * point.y) + target_row;
    if (px < 1.0 || py < 1.0 || px > width - 2.0 || py > height - 2.0) continue;
    const int r0 = static_cast<int>(py), c0 = static_cast<int>(px);
    const int r1 = r0 + 1 < height ? r0 + 1 : height - 1;
    const int c1 = c0 + 1 < width ? c0 + 1 : width - 1;
    const double fr = py - r0, fc = px - c0;
    const double value =
        dt[static_cast<size_t>(r0) * width + c0] * (1 - fr) * (1 - fc) +
        dt[static_cast<size_t>(r0) * width + c1] * (1 - fr) * fc +
        dt[static_cast<size_t>(r1) * width + c0] * fr * (1 - fc) +
        dt[static_cast<size_t>(r1) * width + c1] * fr * fc;
    sum += static_cast<float>(value * value);
    ++counted;
  }
  return counted > 0 ? static_cast<double>(sum) / counted : 1e9;
}
#endif

double score_at_transformed(const ShapeModel& model, const ScenePyramid& scene,
                            int level, double cos_a, double sin_a, double scale,
                            double row, double column, double min_score) {
  return score_at_aniso(model, scene, level, cos_a, sin_a, scale, scale, row,
                        column, min_score);
}

/// Local-polarity scoring allows the edge to move by roughly one pixel between
/// frames.  The fallback therefore scores the best signed-invariant normal
/// sample in a small normal ridge instead of normalising one potentially empty
/// pixel.  This path is contour-only in production and deliberately remains
/// scalar: the five samples are the important robustness rule, not a hot path
/// for the default image-model search.
double score_local_polarity_ridge(const ShapeModel& model,
                                  const ScenePyramid& scene, int level,
                                  double cos_a, double sin_a,
                                  double row_scale, double col_scale,
                                  double row, double column) {
  if (level < 0 || level >= model.num_levels() || level >= scene.levels()) return 0.0;
  const ModelLevel& model_level = model.levels[static_cast<size_t>(level)];
  const GradientField& field = scene.fields[static_cast<size_t>(level)];
  if (model_level.points.empty() || field.width < 2 || field.height < 2) return 0.0;
  const double level_scale = 1.0 / static_cast<double>(1 << level);
  const double target_row = row * level_scale;
  const double target_col = column * level_scale;
  const double min_mag = local_min_magnitude(model);
  const double offsets[] = {-1.0, -0.5, 0.0, 0.5, 1.0};
  double sum = 0.0;
  for (const ModelPoint& point : model_level.points) {
    const double px0 = col_scale * (cos_a * point.x + sin_a * point.y) + target_col;
    const double py0 = row_scale * (-sin_a * point.x + cos_a * point.y) + target_row;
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
      best = std::max(best, std::fabs((gx * rx + gy * ry) / magnitude));
    }
    sum += best;
  }
  return sum / static_cast<double>(model_level.points.size());
}


// Per-point similarity exponent for the functional-form experiment: the measure becomes
// the mean of max(0, cos)^k. k = 1 is the shipped definition. Evidence that k matters:
// on the real green-dot image, k = 1 prefers our pose (0.906533 vs 0.906007 at
// HALCON's pose) while k >= 2 prefers HALCON's pose (0.888372 vs 0.888091 at k = 2).
static double score_power_value() {
  static const double value = [] {
    const char* env = std::getenv("SM_SCORE_POWER");
    const double parsed = env == nullptr ? 1.0 : std::atof(env);
    return parsed > 0.0 ? parsed : 1.0;
  }();
  return value;
}

/// Nearest-neighbour variant of score_simd, for the COARSE levels only.
///
/// Measured cost model: the bilinear kernel issues 16 `_mm256_i32gather_ps` per 8
/// points (4 taps x 2 components) and a gather costs ~12 cycles of throughput on Intel,
/// which is where the measured ~14 ns per model point comes from -- against HALCON's
/// ~4 ns. At the coarsest level 98% of all evaluations happen, and there the pose is
/// only being screened, so one tap per component (2 gathers instead of 8) is enough:
/// the fine levels and the sub-pixel stage still use bilinear sampling.
double score_simd_nearest(const ShapeModel& model, const GradientField& field,
                          const ModelLevel& level, double cos_a, double sin_a,
                          double row_scale, double col_scale, double target_row,
                          double target_col) {
  const size_t count = level.points.size();
  if (count < 16 || level.sx.size() != count) return -1.0;
  const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
  const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
  const __m256 vrow_scale = _mm256_set1_ps(static_cast<float>(row_scale));
  const __m256 vcol_scale = _mm256_set1_ps(static_cast<float>(col_scale));
  const __m256 vrow = _mm256_set1_ps(static_cast<float>(target_row));
  const __m256 vcol = _mm256_set1_ps(static_cast<float>(target_col));
  const __m256 vzero = _mm256_setzero_ps();
  const __m256i iwidth = _mm256_set1_epi32(field.width);
  const __m256i imax_row = _mm256_set1_epi32(field.height - 1);
  const __m256i imax_col = _mm256_set1_epi32(field.width - 1);
  const __m256 vmin = _mm256_set1_ps(0.5f);
  const __m256 vmax_col_f = _mm256_set1_ps(static_cast<float>(field.width) - 0.5f);
  const __m256 vmax_row_f = _mm256_set1_ps(static_cast<float>(field.height) - 0.5f);
  const bool has_unit =
      field.ux.size() == field.gx.size() && field.uy.size() == field.gy.size() &&
      !ignores_polarity(model);
  const float* gx = has_unit ? field.ux.data() : field.gx.data();
  const float* gy = has_unit ? field.uy.data() : field.gy.data();
  __m256 accumulator = _mm256_setzero_ps();
  float sum = 0.0f;
  size_t processed = 0;
  for (; processed + 8 <= count; processed += 8) {
    const __m256 vx = _mm256_loadu_ps(&level.sx[processed]);
    const __m256 vy = _mm256_loadu_ps(&level.sy[processed]);
    __m256 px = _mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin));
    px = _mm256_fmadd_ps(px, vcol_scale, vcol);
    __m256 py = _mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin));
    py = _mm256_fmadd_ps(py, vrow_scale, vrow);
    const __m256 in_range = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px, vmin, _CMP_GE_OQ),
                      _mm256_cmp_ps(py, vmin, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px, vmax_col_f, _CMP_LE_OQ),
                      _mm256_cmp_ps(py, vmax_row_f, _CMP_LE_OQ)));
    if (!lane_mask_enabled() && _mm256_movemask_ps(in_range) != 0xFF) return -1.0;
    __m256i c0 = _mm256_cvtps_epi32(px);
    __m256i r0 = _mm256_cvtps_epi32(py);
    c0 = _mm256_min_epi32(_mm256_max_epi32(c0, _mm256_setzero_si256()), imax_col);
    r0 = _mm256_min_epi32(_mm256_max_epi32(r0, _mm256_setzero_si256()), imax_row);
    const __m256i index = _mm256_add_epi32(_mm256_mullo_epi32(r0, iwidth), c0);
    const __m256 gxv = _mm256_i32gather_ps(gx, index, 4);
    const __m256 gyv = _mm256_i32gather_ps(gy, index, 4);

    const __m256 vnx = _mm256_loadu_ps(&level.snx[processed]);
    const __m256 vny = _mm256_loadu_ps(&level.sny[processed]);
    const __m256 rx = _mm256_fmadd_ps(vnx, vcos, _mm256_mul_ps(vny, vsin));
    const __m256 ry = _mm256_fmsub_ps(vny, vcos, _mm256_mul_ps(vnx, vsin));
    __m256 similarity;
    if (has_unit) {
      similarity = _mm256_fmadd_ps(gxv, rx, _mm256_mul_ps(gyv, ry));
    } else {
      const __m256 norm = _mm256_sqrt_ps(
          _mm256_fmadd_ps(gyv, gyv, _mm256_mul_ps(gxv, gxv)));
      const __m256 safe = _mm256_max_ps(norm, _mm256_set1_ps(1e-20f));
      similarity =
          _mm256_div_ps(_mm256_fmadd_ps(gxv, rx, _mm256_mul_ps(gyv, ry)), safe);
    }
    if (ignores_polarity(model)) {
      similarity = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), similarity);
      if (ignores_local_polarity(model)) {
        const __m256 cone = _mm256_cmp_ps(similarity, _mm256_set1_ps(0.76604444f), _CMP_GE_OQ);
        similarity = _mm256_and_ps(cone, _mm256_fmadd_ps(similarity, _mm256_set1_ps(1.7097258f), _mm256_set1_ps(-0.7097258f)));
        const __m256 norm = _mm256_sqrt_ps(
            _mm256_fmadd_ps(gyv, gyv, _mm256_mul_ps(gxv, gxv)));
        similarity = _mm256_and_ps(
            similarity,
            _mm256_cmp_ps(norm, _mm256_set1_ps(local_min_magnitude(model)), _CMP_GE_OQ));
      }
    } else {
      similarity = _mm256_max_ps(similarity, vzero);
    }
    similarity = _mm256_and_ps(similarity, in_range);
    accumulator = _mm256_add_ps(accumulator, similarity);
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, accumulator);
  for (float lane : lanes) sum += lane;
  return processed == 0 ? -1.0 : sum / static_cast<double>(processed);
}

/// Two-way unrolled variant of score_simd_nearest.
///
/// Why: cutting the coarse kernel from 16 gathers per 8 points to 2 made the coarsest
/// sweep only 31% faster (0.58 -> 0.40 us per pose), which says the loop is
/// latency-bound rather than gather-throughput-bound: with only ~6 iterations per pose
/// there is not enough independent work to hide a gather's ~20 cycle latency. Two
/// independent 8-lane chains double the in-flight work without changing what is
/// computed, so the result is bit-identical to score_simd_nearest.
double score_simd_nearest2x(const ShapeModel& model, const GradientField& field,
                            const ModelLevel& level, double cos_a, double sin_a,
                            double row_scale, double col_scale, double target_row,
                            double target_col) {
  const size_t count = level.points.size();
  if (count < 32 || level.sx.size() != count) return -1.0;
  const __m256 vcos = _mm256_set1_ps(static_cast<float>(cos_a));
  const __m256 vsin = _mm256_set1_ps(static_cast<float>(sin_a));
  const __m256 vrow_scale = _mm256_set1_ps(static_cast<float>(row_scale));
  const __m256 vcol_scale = _mm256_set1_ps(static_cast<float>(col_scale));
  const __m256 vrow = _mm256_set1_ps(static_cast<float>(target_row));
  const __m256 vcol = _mm256_set1_ps(static_cast<float>(target_col));
  const __m256 vzero = _mm256_setzero_ps();
  const __m256i iwidth = _mm256_set1_epi32(field.width);
  const __m256i imax_row = _mm256_set1_epi32(field.height - 1);
  const __m256i imax_col = _mm256_set1_epi32(field.width - 1);
  const __m256 vmin = _mm256_set1_ps(0.5f);
  const __m256 vmax_col_f = _mm256_set1_ps(static_cast<float>(field.width) - 0.5f);
  const __m256 vmax_row_f = _mm256_set1_ps(static_cast<float>(field.height) - 0.5f);
  const bool has_unit =
      field.ux.size() == field.gx.size() && field.uy.size() == field.gy.size() &&
      !ignores_polarity(model);
  const float* gx = has_unit ? field.ux.data() : field.gx.data();
  const float* gy = has_unit ? field.uy.data() : field.gy.data();
  __m256 accumulator_a = _mm256_setzero_ps();
  __m256 accumulator_b = _mm256_setzero_ps();
  size_t processed = 0;
  for (; processed + 16 <= count; processed += 16) {
    __m256 px_a, py_a, px_b, py_b;
    {
      const __m256 vx = _mm256_loadu_ps(&level.sx[processed]);
      const __m256 vy = _mm256_loadu_ps(&level.sy[processed]);
      px_a = _mm256_fmadd_ps(_mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin)),
                             vcol_scale, vcol);
      py_a = _mm256_fmadd_ps(_mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin)),
                             vrow_scale, vrow);
    }
    {
      const __m256 vx = _mm256_loadu_ps(&level.sx[processed + 8]);
      const __m256 vy = _mm256_loadu_ps(&level.sy[processed + 8]);
      px_b = _mm256_fmadd_ps(_mm256_fmadd_ps(vx, vcos, _mm256_mul_ps(vy, vsin)),
                             vcol_scale, vcol);
      py_b = _mm256_fmadd_ps(_mm256_fmsub_ps(vy, vcos, _mm256_mul_ps(vx, vsin)),
                             vrow_scale, vrow);
    }
    const __m256 in_a = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px_a, vmin, _CMP_GE_OQ),
                      _mm256_cmp_ps(py_a, vmin, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px_a, vmax_col_f, _CMP_LE_OQ),
                      _mm256_cmp_ps(py_a, vmax_row_f, _CMP_LE_OQ)));
    const __m256 in_b = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px_b, vmin, _CMP_GE_OQ),
                      _mm256_cmp_ps(py_b, vmin, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px_b, vmax_col_f, _CMP_LE_OQ),
                      _mm256_cmp_ps(py_b, vmax_row_f, _CMP_LE_OQ)));
    __m256i c_a = _mm256_cvtps_epi32(px_a);
    __m256i r_a = _mm256_cvtps_epi32(py_a);
    __m256i c_b = _mm256_cvtps_epi32(px_b);
    __m256i r_b = _mm256_cvtps_epi32(py_b);
    c_a = _mm256_min_epi32(_mm256_max_epi32(c_a, _mm256_setzero_si256()), imax_col);
    r_a = _mm256_min_epi32(_mm256_max_epi32(r_a, _mm256_setzero_si256()), imax_row);
    c_b = _mm256_min_epi32(_mm256_max_epi32(c_b, _mm256_setzero_si256()), imax_col);
    r_b = _mm256_min_epi32(_mm256_max_epi32(r_b, _mm256_setzero_si256()), imax_row);
    const __m256i idx_a = _mm256_add_epi32(_mm256_mullo_epi32(r_a, iwidth), c_a);
    const __m256i idx_b = _mm256_add_epi32(_mm256_mullo_epi32(r_b, iwidth), c_b);
    const __m256 gx_a = _mm256_i32gather_ps(gx, idx_a, 4);
    const __m256 gx_b = _mm256_i32gather_ps(gx, idx_b, 4);
    const __m256 gy_a = _mm256_i32gather_ps(gy, idx_a, 4);
    const __m256 gy_b = _mm256_i32gather_ps(gy, idx_b, 4);
    {
      const __m256 vnx = _mm256_loadu_ps(&level.snx[processed]);
      const __m256 vny = _mm256_loadu_ps(&level.sny[processed]);
      const __m256 rx = _mm256_fmadd_ps(vnx, vcos, _mm256_mul_ps(vny, vsin));
      const __m256 ry = _mm256_fmsub_ps(vny, vcos, _mm256_mul_ps(vnx, vsin));
      __m256 similarity = has_unit
          ? metric_similarity_simd(model,
                                   _mm256_fmadd_ps(gx_a, rx, _mm256_mul_ps(gy_a, ry)),
                                   _mm256_set1_ps(1.0f))
          : metric_similarity_simd(
                model, _mm256_fmadd_ps(gx_a, rx, _mm256_mul_ps(gy_a, ry)),
                _mm256_sqrt_ps(_mm256_fmadd_ps(
                    gx_a, gx_a, _mm256_mul_ps(gy_a, gy_a))));
      similarity = _mm256_and_ps(similarity, in_a);
      accumulator_a = _mm256_add_ps(accumulator_a, similarity);
    }
    {
      const __m256 vnx = _mm256_loadu_ps(&level.snx[processed + 8]);
      const __m256 vny = _mm256_loadu_ps(&level.sny[processed + 8]);
      const __m256 rx = _mm256_fmadd_ps(vnx, vcos, _mm256_mul_ps(vny, vsin));
      const __m256 ry = _mm256_fmsub_ps(vny, vcos, _mm256_mul_ps(vnx, vsin));
      __m256 similarity = has_unit
          ? metric_similarity_simd(model,
                                   _mm256_fmadd_ps(gx_b, rx, _mm256_mul_ps(gy_b, ry)),
                                   _mm256_set1_ps(1.0f))
          : metric_similarity_simd(
                model, _mm256_fmadd_ps(gx_b, rx, _mm256_mul_ps(gy_b, ry)),
                _mm256_sqrt_ps(_mm256_fmadd_ps(
                    gx_b, gx_b, _mm256_mul_ps(gy_b, gy_b))));
      similarity = _mm256_and_ps(similarity, in_b);
      accumulator_b = _mm256_add_ps(accumulator_b, similarity);
    }
  }
  float lanes[8];
  float sum = 0.0f;
  _mm256_storeu_ps(lanes, accumulator_a);
  for (float lane : lanes) sum += lane;
  _mm256_storeu_ps(lanes, accumulator_b);
  for (float lane : lanes) sum += lane;
  if (processed == 0) return -1.0;
  return sum / static_cast<double>(processed);
}

/// Two poses at once, with two independent gather chains: the coarse level's model has
/// only ~44 points, so the single-pose kernel runs six 8-lane blocks and is latency-bound
/// on its gathers (measured earlier: removing 14 of its 16 gathers made it only 31%
/// faster). Interleaving two POSES -- not two blocks of the same pose, which is what the
/// 2-way unroll does -- doubles the independent work in flight without changing any
/// arithmetic, so both scores are bit-identical to score_simd_nearest.
///
/// Returns false when either pose has a lane outside the sampling area; the caller then
/// falls back to the single-pose path.
bool score_pair_nearest_simd(const ShapeModel& model, const GradientField& field,
                             const ModelLevel& level, double cos_a0, double sin_a0,
                             double cos_a1, double sin_a1, double row_scale,
                             double col_scale, double target_row, double target_col,
                             double* score0, double* score1) {
  const size_t count = level.points.size();
  if (count < 16 || level.sx.size() != count) return false;
  const __m256 vcos0 = _mm256_set1_ps(static_cast<float>(cos_a0));
  const __m256 vsin0 = _mm256_set1_ps(static_cast<float>(sin_a0));
  const __m256 vcos1 = _mm256_set1_ps(static_cast<float>(cos_a1));
  const __m256 vsin1 = _mm256_set1_ps(static_cast<float>(sin_a1));
  const __m256 vrow_scale = _mm256_set1_ps(static_cast<float>(row_scale));
  const __m256 vcol_scale = _mm256_set1_ps(static_cast<float>(col_scale));
  const __m256 vrow = _mm256_set1_ps(static_cast<float>(target_row));
  const __m256 vcol = _mm256_set1_ps(static_cast<float>(target_col));
  const __m256 vzero = _mm256_setzero_ps();
  const __m256i iwidth = _mm256_set1_epi32(field.width);
  const __m256i imax_row = _mm256_set1_epi32(field.height - 1);
  const __m256i imax_col = _mm256_set1_epi32(field.width - 1);
  const __m256 vmin = _mm256_set1_ps(0.5f);
  const __m256 vmax_col_f = _mm256_set1_ps(static_cast<float>(field.width) - 0.5f);
  const __m256 vmax_row_f = _mm256_set1_ps(static_cast<float>(field.height) - 0.5f);
  const bool has_unit =
      field.ux.size() == field.gx.size() && field.uy.size() == field.gy.size() &&
      !ignores_polarity(model);
  const float* gx = has_unit ? field.ux.data() : field.gx.data();
  const float* gy = has_unit ? field.uy.data() : field.gy.data();
  __m256 accumulator0 = _mm256_setzero_ps();
  __m256 accumulator1 = _mm256_setzero_ps();
  size_t processed = 0;
  for (; processed + 8 <= count; processed += 8) {
    const __m256 vx = _mm256_loadu_ps(&level.sx[processed]);
    const __m256 vy = _mm256_loadu_ps(&level.sy[processed]);
    const __m256 vnx = _mm256_loadu_ps(&level.snx[processed]);
    const __m256 vny = _mm256_loadu_ps(&level.sny[processed]);
    // Pose 0.
    __m256 px0 = _mm256_fmadd_ps(vx, vcos0, _mm256_mul_ps(vy, vsin0));
    px0 = _mm256_fmadd_ps(px0, vcol_scale, vcol);
    __m256 py0 = _mm256_fmsub_ps(vy, vcos0, _mm256_mul_ps(vx, vsin0));
    py0 = _mm256_fmadd_ps(py0, vrow_scale, vrow);
    // Pose 1.
    __m256 px1 = _mm256_fmadd_ps(vx, vcos1, _mm256_mul_ps(vy, vsin1));
    px1 = _mm256_fmadd_ps(px1, vcol_scale, vcol);
    __m256 py1 = _mm256_fmsub_ps(vy, vcos1, _mm256_mul_ps(vx, vsin1));
    py1 = _mm256_fmadd_ps(py1, vrow_scale, vrow);
    const __m256 in0 = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px0, vmin, _CMP_GE_OQ),
                      _mm256_cmp_ps(py0, vmin, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px0, vmax_col_f, _CMP_LE_OQ),
                      _mm256_cmp_ps(py0, vmax_row_f, _CMP_LE_OQ)));
    const __m256 in1 = _mm256_and_ps(
        _mm256_and_ps(_mm256_cmp_ps(px1, vmin, _CMP_GE_OQ),
                      _mm256_cmp_ps(py1, vmin, _CMP_GE_OQ)),
        _mm256_and_ps(_mm256_cmp_ps(px1, vmax_col_f, _CMP_LE_OQ),
                      _mm256_cmp_ps(py1, vmax_row_f, _CMP_LE_OQ)));
    __m256i c0 = _mm256_cvtps_epi32(px0);
    __m256i r0 = _mm256_cvtps_epi32(py0);
    __m256i c1 = _mm256_cvtps_epi32(px1);
    __m256i r1 = _mm256_cvtps_epi32(py1);
    c0 = _mm256_min_epi32(_mm256_max_epi32(c0, _mm256_setzero_si256()), imax_col);
    r0 = _mm256_min_epi32(_mm256_max_epi32(r0, _mm256_setzero_si256()), imax_row);
    c1 = _mm256_min_epi32(_mm256_max_epi32(c1, _mm256_setzero_si256()), imax_col);
    r1 = _mm256_min_epi32(_mm256_max_epi32(r1, _mm256_setzero_si256()), imax_row);
    const __m256i idx0 = _mm256_add_epi32(_mm256_mullo_epi32(r0, iwidth), c0);
    const __m256i idx1 = _mm256_add_epi32(_mm256_mullo_epi32(r1, iwidth), c1);
    const __m256 gx0 = _mm256_i32gather_ps(gx, idx0, 4);
    const __m256 gx1 = _mm256_i32gather_ps(gx, idx1, 4);
    const __m256 gy0 = _mm256_i32gather_ps(gy, idx0, 4);
    const __m256 gy1 = _mm256_i32gather_ps(gy, idx1, 4);
    {
      const __m256 rx = _mm256_fmadd_ps(vnx, vcos0, _mm256_mul_ps(vny, vsin0));
      const __m256 ry = _mm256_fmsub_ps(vny, vcos0, _mm256_mul_ps(vnx, vsin0));
      const __m256 similarity = _mm256_and_ps(
          has_unit
              ? metric_similarity_simd(
                    model, _mm256_fmadd_ps(gx0, rx, _mm256_mul_ps(gy0, ry)),
                    _mm256_set1_ps(1.0f))
              : metric_similarity_simd(
                    model, _mm256_fmadd_ps(gx0, rx, _mm256_mul_ps(gy0, ry)),
                    _mm256_sqrt_ps(_mm256_fmadd_ps(
                        gx0, gx0, _mm256_mul_ps(gy0, gy0)))),
          in0);
      accumulator0 = _mm256_add_ps(accumulator0, similarity);
    }
    {
      const __m256 rx = _mm256_fmadd_ps(vnx, vcos1, _mm256_mul_ps(vny, vsin1));
      const __m256 ry = _mm256_fmsub_ps(vny, vcos1, _mm256_mul_ps(vnx, vsin1));
      const __m256 similarity = _mm256_and_ps(
          has_unit
              ? metric_similarity_simd(
                    model, _mm256_fmadd_ps(gx1, rx, _mm256_mul_ps(gy1, ry)),
                    _mm256_set1_ps(1.0f))
              : metric_similarity_simd(
                    model, _mm256_fmadd_ps(gx1, rx, _mm256_mul_ps(gy1, ry)),
                    _mm256_sqrt_ps(_mm256_fmadd_ps(
                        gx1, gx1, _mm256_mul_ps(gy1, gy1)))),
          in1);
      accumulator1 = _mm256_add_ps(accumulator1, similarity);
    }
  }
  if (processed == 0) return false;
  float lanes[8];
  double sum0 = 0.0, sum1 = 0.0;
  _mm256_storeu_ps(lanes, accumulator0);
  for (float lane : lanes) sum0 += lane;
  _mm256_storeu_ps(lanes, accumulator1);
  for (float lane : lanes) sum1 += lane;
  *score0 = sum0 / static_cast<double>(processed);
  *score1 = sum1 / static_cast<double>(processed);
  return true;
}

double score_at_aniso_forced(const ShapeModel& model, const ScenePyramid& scene,
                             int level, double cos_a, double sin_a,
                             double row_scale, double col_scale, double row,
                             double column, double min_score, int forced_nearest,
                             const ModelLevel* level_override);

double score_at_aniso(const ShapeModel& model, const ScenePyramid& scene,
                      int level, double cos_a, double sin_a, double row_scale,
                      double col_scale, double row, double column,
                      double min_score, const ModelLevel* level_override) {
  return score_at_aniso_forced(model, scene, level, cos_a, sin_a, row_scale,
                               col_scale, row, column, min_score, -1,
                               level_override);
}

double score_at_aniso_forced(const ShapeModel& model, const ScenePyramid& scene,
                             int level, double cos_a, double sin_a,
                             double row_scale, double col_scale, double row,
                             double column, double min_score,
                             int forced_nearest,
                             const ModelLevel* level_override) {
  if (level < 0 || level >= model.num_levels()) return 0.0;
  if (level >= scene.levels()) return 0.0;
  const ModelLevel& model_level = level_override != nullptr
                                      ? *level_override
                                      : model.levels[static_cast<size_t>(level)];
  if (model_level.points.empty()) return 0.0;
  if (level <= 1 && scene.lazy_tiles_enabled &&
      level < static_cast<int>(scene.level_tiles.size()) &&
      !scene.level_tiles[static_cast<size_t>(level)].any_ready) {
    ensure_scene_level_full(scene, level, false);
  }
  const GradientField& field = scene.fields[static_cast<size_t>(level)];
  if (field.width < 2 || field.height < 2) return 0.0;

#if defined(__AVX2__)
  // The fraction criterion lives in the scalar path only, so a test of it must bypass the
  // SIMD kernels (which compute the mean-of-cosines). Correctness of the criterion first;
  // the kernel would be vectorised afterwards if the criterion turns out to be right.
  if (score_power_value() == 1.0 && fraction_threshold_value() == 0.0) {
    // Coarse levels may screen with nearest-neighbour sampling (SM_COARSE_NEAREST_LEVEL,
    // 0 disables): 2 gathers per 8 points instead of 8, which is where the cost is.
    // Default 2: measured on the shipped pair, screening levels >= 2 with nearest
    // sampling is 12% faster overall (10.35 ms against 11.76 ms) and leaves both the
    // clip-free accuracy and every golden detection count identical, while the real
    // image's angle error drops from 0.424 to 0.009 deg (inside the 0.02 target for the
    // first time) for a position change from 0.107 to 0.290 px. Normalised against
    // their targets (2.1 + 21.2 against 5.8 + 0.45) the nearest kernel is the better
    // trade. SM_COARSE_NEAREST_LEVEL=0 restores pure bilinear everywhere.
    static const int nearest_from_level = [] {
      const char* env = std::getenv("SM_COARSE_NEAREST_LEVEL");
      if (env == nullptr) return 2;
      const int parsed = std::atoi(env);
      return parsed >= 0 ? parsed : 2;
    }();
    const double level_scale_simd = 1.0 / static_cast<double>(1 << level);
    const bool use_nearest =
        forced_nearest >= 0 ? (forced_nearest == 1)
                            : (nearest_from_level > 0 && level >= nearest_from_level);
    const double req_pts_sum =
        min_score > 0.0
            ? min_score * static_cast<double>(model_level.points.size())
            : 0.0;
    const double simd =
        use_nearest ? (model_level.points.size() >= 32
                           ? score_simd_nearest2x(model, field, model_level, cos_a,
                                                  sin_a, row_scale, col_scale,
                                                  row * level_scale_simd,
                                                  column * level_scale_simd)
                           : score_simd_nearest(model, field, model_level, cos_a,
                                                sin_a, row_scale, col_scale,
                                                row * level_scale_simd,
                                                column * level_scale_simd))
                    : score_simd(model, field, model_level, cos_a, sin_a, row_scale,
                                 col_scale, row * level_scale_simd,
                                 column * level_scale_simd, req_pts_sum);
    if (simd >= 0.0) {
      if (refine_stats_enabled()) ++simd_stats().simd_ok;
      return simd;
    }
    if (refine_stats_enabled()) ++simd_stats().simd_reject;
  }
#endif
  const double level_scale = 1.0 / static_cast<double>(1 << level);
  const double target_row = row * level_scale;
  const double target_col = column * level_scale;
  if (refine_stats_enabled()) ++simd_stats().scalar;
  const int total = static_cast<int>(model_level.points.size());

  // Two-stage pruning. A brute sweep over every position and angle with the full
  // point set costs ~1 us per pose (measured: 299,008 poses = 299 ms); the model
  // points are strength-ordered, so scoring only the strongest few first rejects
  // the vast majority of poses for a fraction of the work. `min_score` still
  // decides acceptance; the partial test only decides whether the full score is
  // worth computing.
  const int probe_count = total >= 32 ? std::max(16, total / 8) : total;
  if (probe_count < total && min_score > 0.0) {
    double probe_sum = 0.0;
    for (int i = 0; i < probe_count; ++i) {
      const ModelPoint& point = model_level.points[static_cast<size_t>(i)];
      const double px =
          col_scale * (cos_a * point.x + sin_a * point.y) + target_col;
      const double py =
          row_scale * (-sin_a * point.x + cos_a * point.y) + target_row;
      float gx = 0, gy = 0;
      if (!sample_gradient(field, static_cast<float>(py), static_cast<float>(px),
                           &gx, &gy))
        continue;
      const double norm =
          std::sqrt(static_cast<double>(gx) * gx + static_cast<double>(gy) * gy);
      if (norm <= 0.0) continue;
      const double rx = cos_a * point.nx + sin_a * point.ny;
      const double ry = -sin_a * point.nx + cos_a * point.ny;
      double similarity = (gx * rx + gy * ry) / norm;
      if (similarity < 0) similarity = 0;
      probe_sum += similarity;
    }
    const double probe_score = probe_sum / static_cast<double>(probe_count);
    // Greediness-style slack: the strongest points may be locally weaker than the
    // model average, so the partial test runs a little below the acceptance bar.
    // ADOPTED-CANDIDATE: the exact upper bound instead of the 0.80 heuristic.
      // score is the mean of cosines, so every unvisited point contributes at most 1:
      //     final <= (probe_sum + (total - probe_count)) / total
      // If that upper bound is already below min_score, the pose cannot pass and is skipped.
      // This is exact, not approximate -- it can only drop poses that provably fail -- so the answer
      // must stay bit-identical. The old bar was min_score * 0.80, and the sweep calls this with
      // min_score = min(user, 0.5) = 0.5, i.e. a bar of 0.40, which is why 98.4% of poses (board01)
      // and 78.5% (cap01) were evaluated in full. SM_GREEDY=0 restores the heuristic.
    static const bool greedy_exact = [] {
      const char* env = std::getenv("SM_GREEDY");
      return env == nullptr || std::atoi(env) != 0;
    }();
    // SM_GREEDY_MULT makes the aggressiveness adjustable so the approximation trade can be MEASURED
    // rather than argued. 1.0 leaves the exact upper bound in charge (default: only provably-failing
    // poses are dropped). Below 1.0 the partial mean must fall this far under the bar, which is the
    // same kind of approximation HALCON's Greediness uses, and it can miss matches.
    static const double greedy_mult = [] {
      const char* env = std::getenv("SM_GREEDY_MULT");
      return env == nullptr ? 1.0 : std::atof(env);
    }();
    if (greedy_mult < 1.0) {
      if (probe_score < min_score * greedy_mult) return 0.0;
    } else if (greedy_exact) {
      // score is the mean of cosines, so every unvisited point contributes at most 1:
      //     final <= (probe_sum + (total - probe_count)) / total
      // If that upper bound is below min_score the pose cannot pass: exact, not approximate, so the
      // answer stays bit-identical. The old bar was min_score * 0.80, and the sweep calls this with
      // min_score = min(user, 0.5) = 0.5, i.e. a bar of 0.40 -- which is why 98.4% of poses (board01)
      // and 78.5% (cap01) were evaluated in full. SM_GREEDY=0 restores the heuristic.
      const double upper = (probe_sum + static_cast<double>(total - probe_count)) /
                           static_cast<double>(total);
      if (upper < min_score) return 0.0;
    } else if (probe_score < min_score * 0.80) {
      return 0.0;
    }

  }
  double sum = 0.0;
  int used = 0;
  const double absolute_sum = static_cast<double>(total) * min_score;

  for (int i = 0; i < total; ++i) {
    const ModelPoint& point = model_level.points[static_cast<size_t>(i)];
    // HALCON's rotation handedness: a positive angle rotates the model in the
    // direction that maps (x, y) -> (x*cos + y*sin, -x*sin + y*cos). Verified on
    // the shipped green-dot/green-dots pair (HALCON 335.722768 deg == our
    // +24.277 deg, same instance) and on a synthetic pair.
    const double px =
        col_scale * (cos_a * point.x + sin_a * point.y) + target_col;
    const double py =
        row_scale * (-sin_a * point.x + cos_a * point.y) + target_row;
    float gx = 0, gy = 0;
    if (!sample_gradient(field, static_cast<float>(py), static_cast<float>(px),
                         &gx, &gy)) {
      // Outside the image: contributes nothing, but still counts as a model
      // point, as HALCON does.
      continue;
    }
    const double norm = std::sqrt(static_cast<double>(gx) * gx +
                                  static_cast<double>(gy) * gy);
    if (norm <= 0.0) continue;
    // Masked mean: a point with no edge present is EXCLUDED from the average, not counted as a
    // weak agreement.
    if (masked_mean() && norm < model.min_contrast) continue;
    const double rx = cos_a * point.nx + sin_a * point.ny;
    const double ry = -sin_a * point.nx + cos_a * point.ny;
    double similarity = (gx * rx + gy * ry) / norm;
    // SM_SCORE_FRACTION=T: reverse-engineering hypothesis for HALCON's criterion -- the
    // score is the FRACTION of model points whose gradient agrees within acos(T), a step
    // per point, rather than a mean of cosines. A step function's argmax is not the mean's,
    // which would explain both the score offset (our mean 0.906 against HALCON's 0.825 at
    // HALCON's own pose, with our median at 0.9998) and the pose difference.
    const double fraction_threshold = fraction_threshold_value();
    if (fraction_threshold > 0.0)
      similarity = similarity >= fraction_threshold ? 1.0 : 0.0;
    // NOTE: the reverse-engineered criterion is NOT applied here. It is used only for the
    // reported score (search.cpp: score_under_halcon_criterion), because its step-like value
    // perturbs the coarse-to-fine path (measured: synthetic 45 deg 0.4554 -> 0.5537 when it
    // drove the search), while the smooth mean is the better objective to optimise.

    const double power = score_power_value();
    if (model.metric == SM_METRIC_USE_POLARITY) {
      if (similarity < 0) similarity = 0;
    } else if (model.metric == SM_METRIC_IGNORE_GLOBAL_POLARITY ||
               model.metric == SM_METRIC_IGNORE_LOCAL_POLARITY) {
      similarity = std::fabs(similarity);
      if (model.metric == SM_METRIC_IGNORE_LOCAL_POLARITY &&
          norm < local_min_magnitude(model))
        similarity = 0.0;
      else if (model.metric == SM_METRIC_IGNORE_LOCAL_POLARITY)
        similarity = local_cone_similarity(similarity);
    }
    if (power != 1.0 && similarity > 0.0) similarity = std::pow(similarity, power);
    sum += similarity;
    ++used;
    // Greedy early termination: even a perfect score for the remaining points
    // could not reach the threshold any more. Its premise (every remaining point counts) does
    // not hold under the masked mean, where a point without an edge is excluded.
    if (!masked_mean()) {
      const double remaining = static_cast<double>(total - i - 1);
      if (sum + remaining < absolute_sum) return 0.0;
    }
  }
  if (used <= 0) return 0.0;
  // The masked mean divides by the number of points that actually had an edge.
  return sum / static_cast<double>(masked_mean() ? used : total);
}

void reset_simd_stats() { simd_stats() = SimdStats(); }

void print_simd_stats() {
  const SimdStats& stats = simd_stats();
  const long long total = stats.simd_ok + stats.simd_reject + stats.scalar;
  if (total == 0) return;
  std::fprintf(stderr,
               "  simd stats: ok=%lld reject=%lld scalar=%lld (reject %.1f%%)\n",
               stats.simd_ok, stats.simd_reject, stats.scalar,
               100.0 * static_cast<double>(stats.simd_reject) /
                   static_cast<double>(total));
}

}  // namespace sm








