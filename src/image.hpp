// Internal image primitives: gray images, mean pyramid, Sobel gradients and
// Canny-style edge extraction with hysteresis, which is the front end HALCON's
// shape-model builder applies before model-point selection.

#ifndef SM_IMAGE_HPP
#define SM_IMAGE_HPP

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace sm {

/// Allocator that omits default zero-initialization on `resize(n)` for POD buffers
/// whose valid regions are explicitly populated (e.g. tiled GradientField & DT patches),
/// eliminating ~110 MB of eager memset / 28,000 soft page faults on cold calls.
template <typename T>
struct NoInitAllocator : std::allocator<T> {
  using std::allocator<T>::allocator;
  template <typename U>
  struct rebind {
    using other = NoInitAllocator<U>;
  };
  template <typename U>
  void construct(U*) noexcept {}
  template <typename U, typename... Args>
  void construct(U* p, Args&&... args) {
    ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
  }
};

using FloatBuf = std::vector<float, NoInitAllocator<float>>;
using Int32Buf = std::vector<int32_t, NoInitAllocator<int32_t>>;
using ByteBuf = std::vector<uint8_t, NoInitAllocator<uint8_t>>;

/// Number of worker threads. 0 or unset means "auto" (hardware concurrency, capped at 12); SM_THREADS=1 forces
/// single-threaded so results stay comparable.
int worker_threads();

/// Dispatches `fn(ctx, worker_id, begin, end)` over `[0, count)` across the persistent worker thread pool.
/// Safe for nested calls (nested calls execute serially on the calling worker) and safe inside a Windows DLL
/// (workers are detached on a heap-immortal state so DllMain unload never deadlocks on thread join).
void dispatch_parallel_ranges(int count, int max_threads,
                              void (*fn)(void* ctx, int worker_id, int begin, int end),
                              void* ctx);

/// Parallel range loop with zero heap allocations.
template <typename Body>
inline void parallel_for(int count, Body&& body) {
  const int threads = worker_threads();
  if (threads <= 1 || count <= 1) {
    if (count > 0) body(0, count);
    return;
  }
  constexpr int kMaxPoolThreads = 32;
  const int actual = std::min(std::min(threads, count), kMaxPoolThreads);
  std::exception_ptr errors[kMaxPoolThreads];
  using BodyT = typename std::remove_reference<Body>::type;
  struct Pack {
    BodyT* body_ptr;
    std::exception_ptr* errors;
  } pack{&body, errors};
  dispatch_parallel_ranges(
      count, actual,
      [](void* raw, int wid, int begin, int end) {
        auto* p = static_cast<Pack*>(raw);
        try {
          (*p->body_ptr)(begin, end);
        } catch (...) {
          p->errors[wid] = std::current_exception();
        }
      },
      &pack);
  for (int i = 0; i < actual; ++i)
    if (errors[i]) std::rethrow_exception(errors[i]);
}

/// Runs `body(begin, end)` over [0, count) in parallel chunks and concatenates each worker's output IN ORDER,
/// so a caller whose chunks cover contiguous rows gets exactly the same sequence it would have got serially.
template <typename Body>
auto parallel_chunks(int count, Body body) -> std::vector<decltype(body(0, 0))> {
  using Part = decltype(body(0, 0));
  const int threads = worker_threads();
  std::vector<Part> parts;
  if (threads <= 1 || count <= 1) {
    if (count > 0) parts.push_back(body(0, count));
    else parts.push_back(body(0, 0));
    return parts;
  }
  const int actual = std::min(threads, count);
  std::vector<Part> slots(static_cast<size_t>(actual));
  std::vector<std::exception_ptr> failures(static_cast<size_t>(actual));
  struct Pack {
    Body* body_ptr;
    Part* slots;
    std::exception_ptr* failures;
  } pack{&body, slots.data(), failures.data()};
  dispatch_parallel_ranges(
      count, actual,
      [](void* raw, int wid, int begin, int end) {
        auto* p = static_cast<Pack*>(raw);
        try {
          p->slots[wid] = (*p->body_ptr)(begin, end);
        } catch (...) {
          p->failures[wid] = std::current_exception();
        }
      },
      &pack);
  for (const std::exception_ptr& failure : failures)
    if (failure) std::rethrow_exception(failure);
  parts.reserve(static_cast<size_t>(actual));
  for (auto& slot : slots)
    if (!slot.empty()) parts.push_back(std::move(slot));
  return parts;
}

struct GrayImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> data;

  GrayImage() = default;
  GrayImage(int w, int h) : width(w), height(h), data(static_cast<size_t>(w) * h, 0) {}

  uint8_t at(int row, int col) const {
    return data[static_cast<size_t>(row) * width + col];
  }
  void set(int row, int col, uint8_t value) {
    data[static_cast<size_t>(row) * width + col] = value;
  }
  bool inside(int row, int col) const {
    return row >= 0 && col >= 0 && row < height && col < width;
  }
  size_t size() const { return data.size(); }
};

/// 2x2 mean reduction. Odd trailing row/column is dropped, as HALCON's pyramid
/// halves the size with floor().
GrayImage reduce_half(const GrayImage& src);

/// Separable 3x3 binomial (1-2-1) smoothing with edge replication. Applied
/// before the derivative so the gradient field is smooth enough for bilinear
/// sampling to be approximately rotation invariant: without it, sub-pixel
/// refinement drifts with the model angle (0.02 px at 0 deg but 0.3 px at 30 deg).
GrayImage smooth3x3(const GrayImage& src);

/// Whether gradient extraction runs on a smoothed image. Enabled by default;
/// set SM_SMOOTH=0 to compare against the unsmoothed pipeline.
bool smooth_gradients();

/// Applies SM_SMOOTH passes of 3x3 binomial smoothing (default 1).
int model_smooth_passes();
int scene_smooth_passes();
GrayImage smooth_applied(const GrayImage& image);

/// Scene-side smoothing, separately controllable (SM_SMOOTH_SCENE) so the model
/// and the scene can be filtered differently: HALCON scores a pixel-exact copy
/// 0.9952 where matched filtering gives exactly 1.0.
GrayImage smooth_scene_applied(const GrayImage& image);

/// Builds `levels` images; element 0 is `src` itself.
std::vector<GrayImage> build_pyramid(const GrayImage& src, int levels);
void build_pyramid_into(const uint8_t* pixels, int width, int height, int stride,
                        int levels, std::vector<GrayImage>* pyramid);

struct GradientField {
  int width = 0;
  int height = 0;
  /// Source intensities, so edge localisation can read the grey profile. Owned by
  /// the caller; the field only borrows it.
  const GrayImage* source = nullptr;
  FloatBuf gx;   // Sobel, scaled by 1/8 so values stay in [-1020, 1020]
  FloatBuf gy;
  FloatBuf mag;  // sqrt(gx^2 + gy^2)
  FloatBuf ux;   // gx / max(sqrt(gx^2+gy^2), 1e-20f) for coarse levels
  FloatBuf uy;   // gy / max(sqrt(gx^2+gy^2), 1e-20f) for coarse levels

  float magnitude(int row, int col) const {
    return mag[static_cast<size_t>(row) * width + col];
  }
};

/// 3x3 Sobel with border replication.
GradientField sobel(const GrayImage& image);
void sobel_into(const GrayImage& image, GradientField* field, bool compute_mag = true);

/// Fused L1-cached 3x3 binomial smoothing (0 or 1 pass) + 3x3 Sobel over [r_begin, r_end) x [c_begin, c_end).
/// Bit-identical to smooth3x3 followed by sobel. `field` buffers must already be sized to src.width * src.height.
void compute_smooth_sobel_rect(const GrayImage& src, int passes,
                               int r_begin, int r_end, int c_begin, int c_end,
                               GradientField* field, GrayImage* smoothed_out,
                               bool compute_mag, bool compute_unit = false);
void compute_smooth_sobel_into(const GrayImage& src, int passes,
                               GradientField* field, GrayImage* smoothed_out,
                               bool compute_mag, bool compute_unit = false);

/// Derivative of a Gaussian at the given scale: the operator family HALCON's Canny-based
/// edges_sub_pix uses (its `alpha`, default 1.0). Selectable with SM_EDGE_GAUSS.
GradientField derivative_gauss(const GrayImage& image, double sigma);

/// Wider Savitzky-Golay first derivative, for comparison with sobel (SM_EDGE_SG5=1).
GradientField sobel_sg5(const GrayImage& image);

struct EdgePoint {
  float row = 0;     // pixel-centre coordinates
  float col = 0;
  float nx = 0;      // unit gradient direction (points across the edge)
  float ny = 0;
  float mag = 0;
};

struct EdgeOptions {
  double high = 0;  ///< hysteresis high threshold on |g|
  double low = 0;   ///< hysteresis low threshold on |g|; must be <= high
  /// Sub-pixel estimator:
  ///   0 = centroid of the gradient profile (default)
  ///   1 = midpoint (50%) crossing of the intensity profile, which is less
  ///       sensitive to the asymmetric blur that rotation resampling introduces
  /// Set with SM_EDGE_EST=0|1.
  int estimator = 0;
};

/// Non-maximum suppression along the gradient direction followed by hysteresis.
/// Points are returned in raster order with sub-pixel maxima resolved along the
/// gradient by parabolic interpolation of the magnitude.
/// `source` is the grey image the field was computed from, needed by the grey-value based
/// sub-pixel estimators. It must outlive the call; `GradientField::source` is NOT usable,
/// because every call site computes the gradient from a temporary smoothed image.
/// Sub-pixel edge position along the normal at (row, col), from the grey-value profile
/// crossing the midpoint between its own local minimum and maximum. Returns the signed
/// offset along the normal, or 1e9 when no crossing is found. This is the per-point
/// localisation HALCON's least-squares sub-pixel mode is documented to minimise against,
/// as opposed to the positions of an extracted contour.
double edge_offset_along_normal(const GrayImage& image, double row, double col,
                                double nx, double ny);

/// The other two per-point localisers, for comparison at the criterion level:
///  - the centroid of the gradient-magnitude profile along the normal (what extract_edges
///    has used since an early round), and
///  - a parabola through the three samples around the profile's maximum.
/// Both return the signed offset along the normal, or 1e9 when nothing is found.
double edge_offset_profile_centroid(const GradientField& field, double row, double col,
                                    double nx, double ny);
double edge_offset_gradient_peak(const GradientField& field, double row, double col,
                                 double nx, double ny);

std::vector<EdgePoint> extract_edges(const GradientField& field,
                                     const GrayImage* source,
                                     const EdgeOptions& options);
void extract_edges_roi(const GradientField& field, const GrayImage* source,
                       const EdgeOptions& options, int r0, int c0, int r1,
                       int c1, std::vector<EdgePoint>* out_points,
                       ByteBuf* scratch_cand);
void build_dt_features_patch(const EdgePoint* edges, size_t edge_count, int r0,
                             int c0, int pw, int ph,
                             FloatBuf* dt_out,
                             Int32Buf* nearest_out,
                             const uint32_t* active_block_mask = nullptr,
                             int mask_words_per_row = 0);

/// Counts edge points only; useful for threshold calibration.

/// Exact Euclidean distance transform (Felzenszwalb & Huttenlocher, two 1-D
/// passes) of a binary mask: the value at each pixel is the distance to the
/// nearest set pixel. Used as a smooth, drop-free objective for pose refinement:
/// nearest-point ICP drops model points that find no correspondence, which biases
/// the optimum away from the true pose.
/// Exact Euclidean squared-distance transform that ALSO records, for every pixel, an
/// arbitrary per-feature payload: `initial` supplies a value for each mask pixel (for
/// example the index of the edge point that produced it) and the result carries the
/// payload of the nearest mask pixel through both passes. When `initial` is null the
/// payload is the mask pixel's own linear index, or -1 where the mask is empty.
std::vector<float> distance_transform_features(const std::vector<uint8_t>& mask,
                                               int width, int height,
                                               std::vector<int32_t>* nearest,
                                               const std::vector<int32_t>* initial = nullptr);

std::vector<float> distance_transform(const std::vector<uint8_t>& mask, int width,
                                      int height);

}  // namespace sm

#endif  // SM_IMAGE_HPP
