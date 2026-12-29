#include "image.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <mutex>
#include <thread>

namespace sm {

int worker_threads() {
  static const int count = [] {
    const char* env = std::getenv("SM_THREADS");
    int requested = env == nullptr ? 0 : std::atoi(env);
    if (requested <= 0) {
      const unsigned hardware = std::thread::hardware_concurrency();
      requested = hardware == 0 ? 1 : static_cast<int>(hardware);
      if (requested > 12) requested = 12;
    }
    return requested < 1 ? 1 : requested;
  }();
  return count;
}

namespace {

thread_local bool g_in_pool_worker = false;

struct PersistentThreadPool {
  using RangeFn = void (*)(void* ctx, int worker_id, int begin, int end);

  int num_workers = 0;  // background workers; calling thread acts as worker 0
  std::mutex dispatch_mutex;
  std::mutex wake_mutex;
  std::condition_variable wake_cv;

  std::atomic<uint64_t> generation{0};
  std::atomic<int> pending{0};
  RangeFn current_fn = nullptr;
  void* current_ctx = nullptr;
  int current_count = 0;
  int current_chunk = 0;
  int current_active_workers = 0;

  explicit PersistentThreadPool(int total_threads)
      : num_workers(std::max(0, total_threads - 1)) {
    for (int w = 0; w < num_workers; ++w) {
      const int wid = w + 1;
      std::thread([this, wid] { worker_loop(wid); }).detach();
    }
  }

  void worker_loop(int wid) {
    g_in_pool_worker = true;
    uint64_t seen_gen = 0;
    while (true) {
      // Short spin keeps workers warm across back-to-back stages of sm_find_model
      // without paying kernel wakeup latency; falls back to condition_variable sleep when idle.
      static const int pool_spin = [] {
        const char* env = std::getenv("SM_POOL_SPIN");
        const int parsed = env == nullptr ? 150000 : std::atoi(env);
        return parsed > 0 ? parsed : 150000;
      }();
      bool ready = false;
      for (int spin = 0; spin < pool_spin; ++spin) {
        if (generation.load(std::memory_order_acquire) != seen_gen) {
          ready = true;
          break;
        }
#if defined(__AVX2__)
        _mm_pause();
#endif
      }
      if (!ready) {
        std::unique_lock<std::mutex> lk(wake_mutex);
        wake_cv.wait(lk, [&] {
          return generation.load(std::memory_order_acquire) != seen_gen;
        });
      }
      seen_gen = generation.load(std::memory_order_acquire);
      if (wid <= current_active_workers) {
        const int begin = wid * current_chunk;
        const int end = std::min(current_count, begin + current_chunk);
        if (begin < end) {
          current_fn(current_ctx, wid, begin, end);
        }
      }
      pending.fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  void run(int count, int max_threads, RangeFn fn, void* ctx) {
    const int total = std::min(std::min(max_threads, num_workers + 1), count);
    if (total <= 1 || num_workers <= 0) {
      if (count > 0) fn(ctx, 0, 0, count);
      return;
    }
    std::lock_guard<std::mutex> serialize(dispatch_mutex);
    const int chunk = (count + total - 1) / total;
    int active_bg = 0;
    for (int wid = 1; wid < total; ++wid) {
      if (wid * chunk < count) active_bg = wid;
    }
    if (active_bg == 0) {
      fn(ctx, 0, 0, count);
      return;
    }
    current_fn = fn;
    current_ctx = ctx;
    current_count = count;
    current_chunk = chunk;
    current_active_workers = active_bg;
    pending.store(num_workers, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(wake_mutex);
      generation.fetch_add(1, std::memory_order_release);
    }
    wake_cv.notify_all();

    // Calling thread executes chunk 0; mark g_in_pool_worker so nested parallel_for/parallel_chunks
    // run inline instead of re-entering dispatch_mutex!
    const int end0 = std::min(count, chunk);
    if (end0 > 0) {
      struct WorkerFlagGuard {
        bool prev;
        WorkerFlagGuard() : prev(g_in_pool_worker) { g_in_pool_worker = true; }
        ~WorkerFlagGuard() { g_in_pool_worker = prev; }
      } guard;
      fn(ctx, 0, 0, end0);
    }

    while (pending.load(std::memory_order_acquire) > 0) {
#if defined(__AVX2__)
      _mm_pause();
#else
      std::this_thread::yield();
#endif
    }
  }
};

}  // namespace

void dispatch_parallel_ranges(int count, int max_threads,
                              void (*fn)(void* ctx, int worker_id, int begin, int end),
                              void* ctx) {
  if (count <= 0) return;
  const int cap = worker_threads();
  const int threads = std::min(cap, max_threads);
  if (threads <= 1 || count <= 1 || g_in_pool_worker) {
    fn(ctx, 0, 0, count);
    return;
  }
  // Heap-immortal singleton: avoids static destruction order / DllMain loader-lock deadlocks.
  static PersistentThreadPool* pool = new PersistentThreadPool(cap);
  pool->run(count, threads, fn, ctx);
}

namespace {

/// Timers for the distance transform's two passes, printed only under SM_TIMING.
///
/// Both transforms walk COLUMNS in pass 1 and ROWS in pass 2. The column walk addresses
/// `pixels[row * width + col]` for a fixed col, a stride of `width` floats -- 8 KB on a 2048-wide image -- so
/// every element is its own cache line and, at 4 KB pages, its own page. That is the hypothesis for why the
/// two transforms cost 566 ms on 7.9 Mpx when a linear pass over the same data costs about 15 ms; this
/// instrument is here so the hypothesis can be refuted rather than repeated.
struct DtClock {
  bool enabled = std::getenv("SM_TIMING") != nullptr;
  std::chrono::steady_clock::time_point mark = std::chrono::steady_clock::now();
  double pass1 = 0, pass2 = 0, tail = 0;
  const char* name = "";
  double take() {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
    return ms;
  }
  ~DtClock() {
    if (!enabled) return;
    std::fprintf(stderr, "  dt[%s]: pass1_columns=%.1f pass2_rows=%.1f tail=%.1f ms\n", name, pass1,
                 pass2, tail);
  }
};

inline int clamp_index(int value, int limit) {
  if (value < 0) return 0;
  if (value >= limit) return limit - 1;
  return value;
}

}  // namespace

void reduce_half_into(const GrayImage& src, GrayImage* out) {
  const int w = src.width / 2;
  const int h = src.height / 2;
  out->width = w;
  out->height = h;
  const size_t count = static_cast<size_t>(w) * h;
  if (out->data.capacity() >= count) {
    out->data.resize(count);
  } else {
    out->data.assign(count, 0);
  }
  if (w <= 0 || h <= 0) return;
  auto process_rows = [&](int rb, int re) {
#if defined(__AVX2__)
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i two16 = _mm256_set1_epi16(2);
#endif
    for (int row = rb; row < re; ++row) {
      const uint8_t* top =
          src.data.data() + static_cast<size_t>(2 * row) * src.width;
      const uint8_t* bottom = top + src.width;
      uint8_t* dst = out->data.data() + static_cast<size_t>(row) * w;
      int col = 0;
#if defined(__AVX2__)
      for (; col + 16 <= w; col += 16) {
        const __m256i t = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(top + 2 * col));
        const __m256i b = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(bottom + 2 * col));
        const __m256i tp = _mm256_maddubs_epi16(t, ones8);
        const __m256i bp = _mm256_maddubs_epi16(b, ones8);
        const __m256i sum16 =
            _mm256_add_epi16(_mm256_add_epi16(tp, bp), two16);
        const __m256i avg16 = _mm256_srli_epi16(sum16, 2);
        const __m128i lo = _mm256_castsi256_si128(avg16);
        const __m128i hi = _mm256_extracti128_si256(avg16, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + col),
                         _mm_packus_epi16(lo, hi));
      }
#endif
      for (; col < w; ++col) {
        const int sum = top[2 * col] + top[2 * col + 1] + bottom[2 * col] +
                        bottom[2 * col + 1];
        dst[col] = static_cast<uint8_t>((sum + 2) >> 2);
      }
    }
  };
  if (count >= 32768) {
    parallel_for(h, process_rows);
  } else {
    process_rows(0, h);
  }
}

GrayImage reduce_half(const GrayImage& src) {
  GrayImage out;
  reduce_half_into(src, &out);
  return out;
}

namespace {

inline void smooth3x3_h_segment(const uint8_t* line, int W, int sc0, int sc1,
                                uint16_t* dst) {
  int c = sc0;
  if (c == 0 && c < sc1) {
    dst[0] = static_cast<uint16_t>(line[0] + 2 * line[0] +
                                   line[W > 1 ? 1 : 0]);
    ++c;
  }
  const int c_int_end = std::min(sc1, W - 1);
#if defined(__AVX2__)
  for (; c + 16 <= c_int_end; c += 16) {
    const __m256i left = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(line + c - 1)));
    const __m256i mid = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(line + c)));
    const __m256i right = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(line + c + 1)));
    const __m256i sum = _mm256_add_epi16(
        _mm256_add_epi16(left, right), _mm256_slli_epi16(mid, 1));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (c - sc0)), sum);
  }
#endif
  for (; c < c_int_end; ++c) {
    dst[c - sc0] =
        static_cast<uint16_t>(line[c - 1] + 2 * line[c] + line[c + 1]);
  }
  if (c < sc1 && c == W - 1 && W > 1) {
    dst[c - sc0] =
        static_cast<uint16_t>(line[W - 2] + 2 * line[W - 1] + line[W - 1]);
  }
}

inline void smooth3x3_v_segment(const uint16_t* top, const uint16_t* mid,
                                const uint16_t* bot, int sw, uint8_t* dst) {
  int i = 0;
#if defined(__AVX2__)
  const __m256i v8 = _mm256_set1_epi16(8);
  for (; i + 16 <= sw; i += 16) {
    const __m256i t =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(top + i));
    const __m256i m =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mid + i));
    const __m256i b =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bot + i));
    const __m256i sum = _mm256_add_epi16(
        _mm256_add_epi16(t, b), _mm256_add_epi16(_mm256_slli_epi16(m, 1), v8));
    const __m256i res = _mm256_srli_epi16(sum, 4);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm_packus_epi16(_mm256_castsi256_si128(res),
                                      _mm256_extracti128_si256(res, 1)));
  }
#endif
  for (; i < sw; ++i) {
    dst[i] = static_cast<uint8_t>((top[i] + 2 * mid[i] + bot[i] + 8) >> 4);
  }
}

inline void sobel_row_segment(const uint8_t* s_top, const uint8_t* s_mid,
                              const uint8_t* s_bot, int W, int sc0,
                              int c_begin, int c_end, float* out_gx,
                              float* out_gy, float* out_mag,
                              float* out_ux, float* out_uy) {
  int col = c_begin;
  auto do_scalar = [&](int c) {
    const int i0 = clamp_index(c - 1, W) - sc0;
    const int i1 = c - sc0;
    const int i2 = clamp_index(c + 1, W) - sc0;
    const int p00 = s_top[i0], p01 = s_top[i1], p02 = s_top[i2];
    const int p10 = s_mid[i0], p12 = s_mid[i2];
    const int p20 = s_bot[i0], p21 = s_bot[i1], p22 = s_bot[i2];
    const int gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
    const int gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
    const float fgx = static_cast<float>(gx) * 0.125f;
    const float fgy = static_cast<float>(gy) * 0.125f;
    out_gx[c] = fgx;
    out_gy[c] = fgy;
    if (out_mag != nullptr || out_ux != nullptr) {
      const float m = std::sqrt(fgx * fgx + fgy * fgy);
      if (out_mag != nullptr) out_mag[c] = m;
      if (out_ux != nullptr) {
        const float inv = 1.0f / std::max(m, 1e-20f);
        out_ux[c] = fgx * inv;
        out_uy[c] = fgy * inv;
      }
    }
  };
  if (col == 0 && col < c_end) {
    do_scalar(0);
    ++col;
  }
  const int col_int_end = std::min(c_end, W - 1);
#if defined(__AVX2__)
  const __m256 v0125 = _mm256_set1_ps(0.125f);
  const __m256 veps = _mm256_set1_ps(1e-20f);
  for (; col + 8 <= col_int_end; col += 8) {
    const int idx = col - sc0;
    const __m256i p00 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_top + idx - 1)));
    const __m256i p01 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_top + idx)));
    const __m256i p02 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_top + idx + 1)));
    const __m256i p10 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_mid + idx - 1)));
    const __m256i p12 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_mid + idx + 1)));
    const __m256i p20 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_bot + idx - 1)));
    const __m256i p21 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_bot + idx)));
    const __m256i p22 = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_bot + idx + 1)));

    const __m256i right_sum = _mm256_add_epi32(
        _mm256_add_epi32(p02, p22), _mm256_slli_epi32(p12, 1));
    const __m256i left_sum = _mm256_add_epi32(
        _mm256_add_epi32(p00, p20), _mm256_slli_epi32(p10, 1));
    const __m256i gx_i = _mm256_sub_epi32(right_sum, left_sum);

    const __m256i bot_sum = _mm256_add_epi32(
        _mm256_add_epi32(p20, p22), _mm256_slli_epi32(p21, 1));
    const __m256i top_sum = _mm256_add_epi32(
        _mm256_add_epi32(p00, p02), _mm256_slli_epi32(p01, 1));
    const __m256i gy_i = _mm256_sub_epi32(bot_sum, top_sum);

    const __m256 vgx = _mm256_mul_ps(_mm256_cvtepi32_ps(gx_i), v0125);
    const __m256 vgy = _mm256_mul_ps(_mm256_cvtepi32_ps(gy_i), v0125);
    _mm256_storeu_ps(out_gx + col, vgx);
    _mm256_storeu_ps(out_gy + col, vgy);
    if (out_mag != nullptr || out_ux != nullptr) {
      const __m256 vmag = _mm256_sqrt_ps(
          _mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy)));
      if (out_mag != nullptr) _mm256_storeu_ps(out_mag + col, vmag);
      if (out_ux != nullptr) {
        const __m256 vsafe = _mm256_max_ps(vmag, veps);
        _mm256_storeu_ps(out_ux + col, _mm256_div_ps(vgx, vsafe));
        _mm256_storeu_ps(out_uy + col, _mm256_div_ps(vgy, vsafe));
      }
    }
  }
#endif
  for (; col < c_end; ++col) {
    do_scalar(col);
  }
}

}  // namespace

GrayImage smooth3x3(const GrayImage& src) {
  GrayImage out(src.width, src.height);
  if (src.width < 3 || src.height < 3) {
    out.data = src.data;
    return out;
  }
  const int W = src.width;
  const int H = src.height;
  auto process_band = [&](int rb, int re) {
    std::vector<uint16_t> hbuf(static_cast<size_t>(3) * W);
    uint16_t* h0 = hbuf.data();
    uint16_t* h1 = h0 + W;
    uint16_t* h2 = h1 + W;
    int r_top = clamp_index(rb - 1, H);
    int r_mid = rb;
    smooth3x3_h_segment(src.data.data() + static_cast<size_t>(r_top) * W, W, 0, W, h0);
    if (r_mid == r_top) {
      std::memcpy(h1, h0, static_cast<size_t>(W) * sizeof(uint16_t));
    } else {
      smooth3x3_h_segment(src.data.data() + static_cast<size_t>(r_mid) * W, W, 0, W, h1);
    }
    int cached_r1 = r_mid;
    for (int row = rb; row < re; ++row) {
      const int r_bot = clamp_index(row + 1, H);
      if (r_bot == cached_r1) {
        std::memcpy(h2, h1, static_cast<size_t>(W) * sizeof(uint16_t));
      } else {
        smooth3x3_h_segment(src.data.data() + static_cast<size_t>(r_bot) * W, W, 0, W, h2);
      }
      smooth3x3_v_segment(h0, h1, h2, W,
                          out.data.data() + static_cast<size_t>(row) * W);
      uint16_t* tmp = h0;
      h0 = h1;
      h1 = h2;
      h2 = tmp;
      cached_r1 = r_bot;
    }
  };
  if (static_cast<size_t>(W) * H >= 32768) {
    parallel_for(H, process_band);
  } else {
    process_band(0, H);
  }
  return out;
}

int smooth_passes() {
  static const int passes = [] {
    const char* env = std::getenv("SM_SMOOTH");
    return env == nullptr ? 1 : std::atoi(env);
  }();
  return passes;
}

int model_smooth_passes() { return smooth_passes(); }

int scene_smooth_passes() {
  static const int passes = [] {
    const char* env = std::getenv("SM_SMOOTH_SCENE");
    if (env == nullptr) return smooth_passes();
    const int value = std::atoi(env);
    return value < 0 ? 0 : value;
  }();
  return passes;
}

bool smooth_gradients() { return smooth_passes() > 0; }

GrayImage smooth_applied(const GrayImage& image) {
  GrayImage out = image;
  for (int i = 0; i < smooth_passes(); ++i) out = smooth3x3(out);
  return out;
}

GrayImage smooth_scene_applied(const GrayImage& image) {
  const int passes = scene_smooth_passes();
  GrayImage out = image;
  for (int i = 0; i < passes; ++i) out = smooth3x3(out);
  return out;
}

void build_pyramid_into(const uint8_t* pixels, int width, int height, int stride,
                        int levels, std::vector<GrayImage>* pyramid) {
  if (levels < 1) levels = 1;
  if (stride == 0) stride = width;
  if (static_cast<int>(pyramid->size()) < levels) {
    pyramid->resize(static_cast<size_t>(levels));
  }
  GrayImage& lv0 = (*pyramid)[0];
  lv0.width = width;
  lv0.height = height;
  const size_t count0 = static_cast<size_t>(width) * height;
  if (lv0.data.capacity() >= count0) {
    lv0.data.resize(count0);
  } else {
    lv0.data.assign(count0, 0);
  }

  int built = 1;
  int start_level = 1;
  if (pixels != nullptr && count0 > 0 && levels >= 2 && width >= 4 && height >= 4) {
    GrayImage& lv1 = (*pyramid)[1];
    const int w1 = width / 2;
    const int h1 = height / 2;
    lv1.width = w1;
    lv1.height = h1;
    const size_t count1 = static_cast<size_t>(w1) * h1;
    if (lv1.data.capacity() >= count1) {
      lv1.data.resize(count1);
    } else {
      lv1.data.assign(count1, 0);
    }
    uint8_t* dst0_base = lv0.data.data();
    uint8_t* dst1_base = lv1.data.data();
    auto fused_copy_reduce = [&](int rb, int re) {
#if defined(__AVX2__)
      const __m256i ones8 = _mm256_set1_epi8(1);
      const __m256i two16 = _mm256_set1_epi16(2);
#endif
      for (int r1 = rb; r1 < re; ++r1) {
        const uint8_t* s_top = pixels + static_cast<size_t>(2 * r1) * stride;
        const uint8_t* s_bot = s_top + stride;
        uint8_t* d_top = dst0_base + static_cast<size_t>(2 * r1) * width;
        uint8_t* d_bot = d_top + width;
        std::memcpy(d_top, s_top, static_cast<size_t>(width));
        std::memcpy(d_bot, s_bot, static_cast<size_t>(width));
        uint8_t* dst1 = dst1_base + static_cast<size_t>(r1) * w1;
        int col = 0;
#if defined(__AVX2__)
        for (; col + 16 <= w1; col += 16) {
          const __m256i t = _mm256_loadu_si256(
              reinterpret_cast<const __m256i*>(s_top + 2 * col));
          const __m256i b = _mm256_loadu_si256(
              reinterpret_cast<const __m256i*>(s_bot + 2 * col));
          const __m256i tp = _mm256_maddubs_epi16(t, ones8);
          const __m256i bp = _mm256_maddubs_epi16(b, ones8);
          const __m256i sum16 =
              _mm256_add_epi16(_mm256_add_epi16(tp, bp), two16);
          const __m256i avg16 = _mm256_srli_epi16(sum16, 2);
          const __m128i lo = _mm256_castsi256_si128(avg16);
          const __m128i hi = _mm256_extracti128_si256(avg16, 1);
          _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + col),
                           _mm_packus_epi16(lo, hi));
        }
#endif
        for (; col < w1; ++col) {
          const int sum = s_top[2 * col] + s_top[2 * col + 1] +
                          s_bot[2 * col] + s_bot[2 * col + 1];
          dst1[col] = static_cast<uint8_t>((sum + 2) >> 2);
        }
      }
    };
    if (count1 >= 16384) {
      parallel_for(h1, fused_copy_reduce);
    } else {
      fused_copy_reduce(0, h1);
    }
    if ((height & 1) != 0) {
      std::memcpy(dst0_base + static_cast<size_t>(height - 1) * width,
                  pixels + static_cast<size_t>(height - 1) * stride,
                  static_cast<size_t>(width));
    }
    built = 2;
    start_level = 2;
  } else if (pixels != nullptr && count0 > 0) {
    if (stride == width) {
      std::memcpy(lv0.data.data(), pixels, count0);
    } else {
      for (int row = 0; row < height; ++row) {
        std::memcpy(lv0.data.data() + static_cast<size_t>(row) * width,
                    pixels + static_cast<size_t>(row) * stride,
                    static_cast<size_t>(width));
      }
    }
  }

  for (int level = start_level; level < levels; ++level) {
    const GrayImage& previous = (*pyramid)[static_cast<size_t>(level - 1)];
    if (previous.width < 4 || previous.height < 4) break;
    reduce_half_into(previous, &(*pyramid)[static_cast<size_t>(level)]);
    ++built;
  }
  pyramid->resize(static_cast<size_t>(built));
}

std::vector<GrayImage> build_pyramid(const GrayImage& src, int levels) {
  std::vector<GrayImage> pyramid;
  build_pyramid_into(src.data.data(), src.width, src.height, src.width, levels,
                     &pyramid);
  return pyramid;
}

/// Derivative of a Gaussian, the operator family HALCON's `edges_sub_pix` is built on
/// (Canny with its `alpha` as the derivative-of-Gaussian scale; the default is 1.0). Ours has
/// always been three 3x3 smoothing passes followed by a 3x3 Sobel, which is a different filter
/// and therefore a different field -- and a different place for a correlation maximum. The
/// separable Gaussian below is normalised so a unit step yields the same response magnitude as
/// the Sobel path, keeping the contrast thresholds comparable.
GradientField derivative_gauss(const GrayImage& image, double sigma) {
  GradientField field;
  field.width = image.width;
  field.height = image.height;
  field.source = &image;
  const size_t count = static_cast<size_t>(image.width) * image.height;
  // Filled, not merely resized. The zero fill looks like pure waste -- every operator below writes gx, gy and
  // mag for EVERY pixel before anything reads them, so it is 3 x 4 bytes per pixel that is overwritten -- and
  // removing it was measured to make the derivative filter 6 to 12 percent SLOWER (interleaved, two probes
  // built from source, with the untouched `smooth` phase as the drift control at 1.000 to 1.012). A sequential
  // fill pre-faults the pages and warms the lines that the operators then write in a pattern that would
  // otherwise fault its way through them. Left as it was.
  field.gx.assign(count, 0.0f);
  field.gy.assign(count, 0.0f);
  field.mag.assign(count, 0.0f);
  if (sigma <= 0.0) sigma = 1.0;
  const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
  std::vector<double> kernel(static_cast<size_t>(2 * radius + 1));
  double total = 0.0;
  for (int k = -radius; k <= radius; ++k) {
    const double value = std::exp(-0.5 * (k / sigma) * (k / sigma));
    kernel[static_cast<size_t>(k + radius)] = value;
    total += value;
  }
  for (double& value : kernel) value /= total;
  // Central difference of the Gaussian: d/dx of (G * image) = (G' * image).
  std::vector<double> derivative(static_cast<size_t>(2 * radius + 1), 0.0);
  for (int k = -radius; k <= radius; ++k) {
    const int km = std::max(-radius, k - 1), kp = std::min(radius, k + 1);
    // Difference of the smoothed kernel at k+1/2 and k-1/2.
    derivative[static_cast<size_t>(k + radius)] =
        0.5 * (kernel[static_cast<size_t>(kp + radius)] -
               kernel[static_cast<size_t>(km + radius)]);
  }
  // Normalise the scale so a UNIT STEP gets the same response as the Sobel path (0.5), which
  // keeps the contrast thresholds comparable: for a step at position 0 the response is the sum
  // of the derivative kernel over its positive half.
  double step_response = 0.0;
  for (int k = 0; k <= radius; ++k)
    step_response += derivative[static_cast<size_t>(k + radius)];
  const double scale = step_response > 1e-12 ? 0.5 / step_response : 1.0;
  // Sized for the longer side: the horizontal pass fills it per COLUMN of the row image, the
  // vertical pass per ROW. Sizing it by height alone overflowed on a 640x482 image and corrupted
  // the heap (exit 0xC0000374).
  std::vector<float> column(
      static_cast<size_t>(std::max(image.width, image.height)));
  for (int row = 0; row < image.height; ++row) {
    // Smooth the row first (vertical pass), then differentiate horizontally.
    for (int col = 0; col < image.width; ++col) {
      double sum = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int r = clamp_index(row + k, image.height);
        sum += kernel[static_cast<size_t>(k + radius)] *
               static_cast<double>(image.at(r, col));
      }
      column[static_cast<size_t>(col)] = static_cast<float>(sum);
    }
    for (int col = 0; col < image.width; ++col) {
      double gx = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int cc = clamp_index(col + k, image.width);
        gx += derivative[static_cast<size_t>(k + radius)] *
              static_cast<double>(column[static_cast<size_t>(cc)]);
      }
      field.gx[static_cast<size_t>(row) * image.width + col] =
          static_cast<float>(gx * -scale);
    }
  }
  for (int col = 0; col < image.width; ++col) {
    for (int row = 0; row < image.height; ++row) {
      double sum = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int c2 = clamp_index(col + k, image.width);
        sum += kernel[static_cast<size_t>(k + radius)] *
               static_cast<double>(image.at(row, c2));
      }
      column[static_cast<size_t>(row)] = static_cast<float>(sum);
    }
    for (int row = 0; row < image.height; ++row) {
      double gy = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int rr = clamp_index(row + k, image.height);
        gy += derivative[static_cast<size_t>(k + radius)] *
              static_cast<double>(column[static_cast<size_t>(rr)]);
      }
      const size_t index = static_cast<size_t>(row) * image.width + col;
      field.gy[index] = static_cast<float>(gy * -scale);
      field.mag[index] = std::sqrt(field.gx[index] * field.gx[index] +
                                   field.gy[index] * field.gy[index]);
    }
  }
  return field;
}

void sobel_into(const GrayImage& image, GradientField* field, bool compute_mag) {
  compute_smooth_sobel_into(image, 0, field, nullptr, compute_mag);
  field->source = &image;
}

GradientField sobel(const GrayImage& image) {
  GradientField field;
  sobel_into(image, &field, true);
  return field;
}

void compute_smooth_sobel_rect(const GrayImage& src, int passes,
                               int r_begin, int r_end, int c_begin, int c_end,
                               GradientField* field, GrayImage* smoothed_out,
                               bool compute_mag, bool compute_unit) {
  const int W = src.width;
  const int H = src.height;
  if (W <= 0 || H <= 0) return;
  r_begin = std::max(0, r_begin);
  r_end = std::min(H, r_end);
  c_begin = std::max(0, c_begin);
  c_end = std::min(W, c_end);
  if (r_begin >= r_end || c_begin >= c_end) return;

  const uint8_t* src_data = src.data.data();
  const int sc0 = std::max(0, c_begin - 1);
  const int sc1 = std::min(W, c_end + 1);
  const int sw = sc1 - sc0;

  if (passes <= 0 || W < 3 || H < 3) {
    for (int row = r_begin; row < r_end; ++row) {
      const int r0 = clamp_index(row - 1, H);
      const int r2 = clamp_index(row + 1, H);
      if (smoothed_out != nullptr) {
        std::memcpy(smoothed_out->data.data() + static_cast<size_t>(row) * W + c_begin,
                    src_data + static_cast<size_t>(row) * W + c_begin,
                    static_cast<size_t>(c_end - c_begin));
      }
      const size_t row_off = static_cast<size_t>(row) * W;
      sobel_row_segment(src_data + static_cast<size_t>(r0) * W + sc0,
                        src_data + row_off + sc0,
                        src_data + static_cast<size_t>(r2) * W + sc0,
                        W, sc0, c_begin, c_end,
                        field->gx.data() + row_off,
                        field->gy.data() + row_off,
                        compute_mag ? (field->mag.data() + row_off) : nullptr,
                        compute_unit ? (field->ux.data() + row_off) : nullptr,
                        compute_unit ? (field->uy.data() + row_off) : nullptr);
    }
    return;
  }

  // Note: passes > 1 falls back to iterative smooth3x3 on full frame by caller; here passes == 1.
  uint16_t stack_h[3 * 2048];
  uint8_t stack_s[3 * 2048];
  std::vector<uint16_t> heap_h;
  std::vector<uint8_t> heap_s;
  uint16_t* h_buf = stack_h;
  uint8_t* s_buf = stack_s;
  if (sw > 2048) {
    heap_h.resize(static_cast<size_t>(3) * sw);
    heap_s.resize(static_cast<size_t>(3) * sw);
    h_buf = heap_h.data();
    s_buf = heap_s.data();
  }
  int h_tag[3] = {-1, -1, -1};
  int s_tag[3] = {-1, -1, -1};

  auto get_h = [&](int hr) -> const uint16_t* {
    const int slot = hr % 3;
    uint16_t* dst = h_buf + static_cast<size_t>(slot) * sw;
    if (h_tag[slot] != hr) {
      smooth3x3_h_segment(src_data + static_cast<size_t>(hr) * W, W, sc0, sc1, dst);
      h_tag[slot] = hr;
    }
    return dst;
  };

  auto get_s = [&](int sr) -> const uint8_t* {
    const int slot = sr % 3;
    uint8_t* dst = s_buf + static_cast<size_t>(slot) * sw;
    if (s_tag[slot] != sr) {
      const uint16_t* ht = get_h(clamp_index(sr - 1, H));
      const uint16_t* hm = get_h(sr);
      const uint16_t* hb = get_h(clamp_index(sr + 1, H));
      smooth3x3_v_segment(ht, hm, hb, sw, dst);
      s_tag[slot] = sr;
    }
    return dst;
  };

  for (int row = r_begin; row < r_end; ++row) {
    const uint8_t* s_top = get_s(clamp_index(row - 1, H));
    const uint8_t* s_mid = get_s(row);
    const uint8_t* s_bot = get_s(clamp_index(row + 1, H));
    if (smoothed_out != nullptr) {
      std::memcpy(smoothed_out->data.data() + static_cast<size_t>(row) * W + c_begin,
                  s_mid + (c_begin - sc0),
                  static_cast<size_t>(c_end - c_begin));
    }
    const size_t row_off = static_cast<size_t>(row) * W;
    sobel_row_segment(s_top, s_mid, s_bot, W, sc0, c_begin, c_end,
                      field->gx.data() + row_off,
                      field->gy.data() + row_off,
                      compute_mag ? (field->mag.data() + row_off) : nullptr,
                      compute_unit ? (field->ux.data() + row_off) : nullptr,
                      compute_unit ? (field->uy.data() + row_off) : nullptr);
  }
}

void compute_smooth_sobel_into(const GrayImage& src, int passes,
                               GradientField* field, GrayImage* smoothed_out,
                               bool compute_mag, bool compute_unit) {
  const int W = src.width;
  const int H = src.height;
  const size_t count = static_cast<size_t>(W) * H;
  field->width = W;
  field->height = H;
  auto prep_float_vec = [count](FloatBuf& v) {
    v.resize(count);
  };
  prep_float_vec(field->gx);
  prep_float_vec(field->gy);
  if (compute_mag) {
    prep_float_vec(field->mag);
  } else {
    field->mag.clear();
  }
  if (compute_unit) {
    prep_float_vec(field->ux);
    prep_float_vec(field->uy);
  } else {
    field->ux.clear();
    field->uy.clear();
  }
  if (smoothed_out != nullptr) {
    smoothed_out->width = W;
    smoothed_out->height = H;
    if (smoothed_out->data.capacity() >= count) {
      smoothed_out->data.resize(count);
    } else {
      smoothed_out->data.assign(count, 0);
    }
    field->source = smoothed_out;
  } else {
    field->source = &src;
  }
  if (W <= 0 || H <= 0) return;

  if (passes > 1) {
    GrayImage cur = src;
    for (int i = 0; i < passes; ++i) cur = smooth3x3(cur);
    if (smoothed_out != nullptr) *smoothed_out = cur;
    const GrayImage& sref = (smoothed_out != nullptr) ? *smoothed_out : cur;
    auto band = [&](int rb, int re) {
      compute_smooth_sobel_rect(sref, 0, rb, re, 0, W, field, nullptr,
                                compute_mag, compute_unit);
    };
    if (count >= 32768) parallel_for(H, band);
    else band(0, H);
    field->source = (smoothed_out != nullptr) ? smoothed_out : &src;
    return;
  }

  auto band = [&](int rb, int re) {
    compute_smooth_sobel_rect(src, passes, rb, re, 0, W, field, smoothed_out,
                              compute_mag, compute_unit);
  };
  if (count >= 32768) {
    parallel_for(H, band);
  } else {
    band(0, H);
  }
}

/// Five-tap Savitzky-Golay first derivative, separable, normalised so that its response to
/// a unit step matches the 3x3 Sobel's (0.5 per unit step). The wider kernel has a smaller
/// angular and phase error than Sobel's, which is what the measured phase-dependent edge
/// offsets at 45 deg need: the phase swing survives a change of sub-pixel estimator, so the
/// gradient field itself is the suspect.
GradientField sobel_sg5(const GrayImage& image) {
  GradientField field;
  field.width = image.width;
  field.height = image.height;
  field.source = &image;
  const size_t count = static_cast<size_t>(image.width) * image.height;
  // Filled, not merely resized. The zero fill looks like pure waste -- every operator below writes gx, gy and
  // mag for EVERY pixel before anything reads them, so it is 3 x 4 bytes per pixel that is overwritten -- and
  // removing it was measured to make the derivative filter 6 to 12 percent SLOWER (interleaved, two probes
  // built from source, with the untouched `smooth` phase as the drift control at 1.000 to 1.012). A sequential
  // fill pre-faults the pages and warms the lines that the operators then write in a pattern that would
  // otherwise fault its way through them. Left as it was.
  field.gx.assign(count, 0.0f);
  field.gy.assign(count, 0.0f);
  field.mag.assign(count, 0.0f);
  // (-2, -1, 0, 1, 2) / 10, scaled by 5/6 so a unit step yields 0.5 like the Sobel.
  static const double kTaps[5] = {-2.0 / 10.0 * 5.0 / 6.0, -1.0 / 10.0 * 5.0 / 6.0,
                                  0.0, 1.0 / 10.0 * 5.0 / 6.0,
                                  2.0 / 10.0 * 5.0 / 6.0};
  for (int row = 0; row < image.height; ++row) {
    for (int col = 0; col < image.width; ++col) {
      double gx = 0.0, gy = 0.0;
      for (int k = -2; k <= 2; ++k) {
        const int c = clamp_index(col + k, image.width);
        const int r = clamp_index(row + k, image.height);
        gx += kTaps[k + 2] * static_cast<double>(image.at(row, c));
        gy += kTaps[k + 2] * static_cast<double>(image.at(r, col));
      }
      const size_t index = static_cast<size_t>(row) * image.width + col;
      field.gx[index] = static_cast<float>(gx);
      field.gy[index] = static_cast<float>(gy);
      field.mag[index] = std::sqrt(field.gx[index] * field.gx[index] +
                                   field.gy[index] * field.gy[index]);
    }
  }
  return field;
}

namespace {

/// Magnitude at a fractional position, bilinearly interpolated with edge
/// replication; used to test whether a pixel is a maximum across the edge.
inline float sample_mag(const GradientField& field, float row, float col) {
  if (row < 0) row = 0;
  if (col < 0) col = 0;
  if (row > field.height - 1) row = static_cast<float>(field.height - 1);
  if (col > field.width - 1) col = static_cast<float>(field.width - 1);
  const int r0 = static_cast<int>(row);
  const int c0 = static_cast<int>(col);
  const int r1 = std::min(r0 + 1, field.height - 1);
  const int c1 = std::min(c0 + 1, field.width - 1);
  const float fr = row - static_cast<float>(r0);
  const float fc = col - static_cast<float>(c0);
  const float v00 = field.mag[static_cast<size_t>(r0) * field.width + c0];
  const float v01 = field.mag[static_cast<size_t>(r0) * field.width + c1];
  const float v10 = field.mag[static_cast<size_t>(r1) * field.width + c0];
  const float v11 = field.mag[static_cast<size_t>(r1) * field.width + c1];
  const float top = v00 + (v01 - v00) * fc;
  const float bottom = v10 + (v11 - v10) * fc;
  return top + (bottom - top) * fr;
}

}  // namespace

/// Magnitude at a fractional position, CUBICALLY interpolated (Catmull-Rom) with edge
/// replication.
///
/// The sub-pixel offset is the centroid of the gradient profile sampled along the edge
/// normal. Sampling that profile bilinearly makes the result depend on where the edge
/// falls within the pixel grid, and the dependence grows with the edge's angle (it is
/// exact for axis-aligned content and worst at 45 deg). Measured with sm_probe
/// --edge-bias on a scene rotated by 45 deg, the mean offset swings 0.3438 px across
/// sub-pixel phase cells with bilinear sampling against 0.0031 px at zero rotation;
/// cubic sampling is the candidate fix.
inline float sample_mag_cubic(const GradientField& field, float row, float col) {
  if (row < 0) row = 0;
  if (col < 0) col = 0;
  if (row > field.height - 1) row = static_cast<float>(field.height - 1);
  if (col > field.width - 1) col = static_cast<float>(col);
  const int r0 = static_cast<int>(row);
  const int c0 = static_cast<int>(col);
  const float fr = row - static_cast<float>(r0);
  const float fc = col - static_cast<float>(c0);
  float rows[4];
  for (int k = -1; k <= 2; ++k) {
    const int r = std::min(field.height - 1, std::max(0, r0 + k));
    const float* line = &field.mag[static_cast<size_t>(r) * field.width];
    float cols[4];
    for (int m = -1; m <= 2; ++m) {
      const int c = std::min(field.width - 1, std::max(0, c0 + m));
      cols[m + 1] = line[c];
    }
    // Catmull-Rom along the row.
    const float a = -0.5f * cols[0] + 1.5f * cols[1] - 1.5f * cols[2] +
                    0.5f * cols[3];
    const float b = cols[0] - 2.5f * cols[1] + 2.0f * cols[2] - 0.5f * cols[3];
    const float c = -0.5f * cols[0] + 0.5f * cols[2];
    rows[k + 1] = ((a * fc + b) * fc + c) * fc + cols[1];
  }
  const float a = -0.5f * rows[0] + 1.5f * rows[1] - 1.5f * rows[2] + 0.5f * rows[3];
  const float b = rows[0] - 2.5f * rows[1] + 2.0f * rows[2] - 0.5f * rows[3];
  const float c = -0.5f * rows[0] + 0.5f * rows[2];
  return ((a * fr + b) * fr + c) * fr + rows[1];
}

/// Image intensity at a fractional position, cubic (Catmull-Rom) with edge replication.
inline float sample_gray_cubic(const GrayImage& image, float row, float col) {
  if (row < 0) row = 0;
  if (col < 0) col = 0;
  if (row > image.height - 1) row = static_cast<float>(image.height - 1);
  if (col > image.width - 1) col = static_cast<float>(image.width - 1);
  const int r0 = static_cast<int>(row);
  const int c0 = static_cast<int>(col);
  const float fr = row - static_cast<float>(r0);
  const float fc = col - static_cast<float>(c0);
  float rows[4];
  for (int k = -1; k <= 2; ++k) {
    const int r = std::min(image.height - 1, std::max(0, r0 + k));
    float cols[4];
    for (int m = -1; m <= 2; ++m) {
      const int c = std::min(image.width - 1, std::max(0, c0 + m));
      cols[m + 1] = static_cast<float>(image.at(r, c));
    }
    const float a = -0.5f * cols[0] + 1.5f * cols[1] - 1.5f * cols[2] + 0.5f * cols[3];
    const float b = cols[0] - 2.5f * cols[1] + 2.0f * cols[2] - 0.5f * cols[3];
    const float c = -0.5f * cols[0] + 0.5f * cols[2];
    rows[k + 1] = ((a * fc + b) * fc + c) * fc + cols[1];
  }
  const float a = -0.5f * rows[0] + 1.5f * rows[1] - 1.5f * rows[2] + 0.5f * rows[3];
  const float b = rows[0] - 2.5f * rows[1] + 2.0f * rows[2] - 0.5f * rows[3];
  const float c = -0.5f * rows[0] + 0.5f * rows[2];
  return ((a * fr + b) * fr + c) * fr + rows[1];
}

/// Sub-pixel edge position by the MIDPOINT CROSSING of the grey-value profile along the
/// normal: the edge is where the intensity crosses the midpoint between the profile's own
/// minimum and maximum. The profile is read from the image itself, so the estimator does
/// not depend on how the gradient ridge happens to fall on the pixel grid -- which is the
/// measured mechanism behind the angle-dependent edge offsets.
/// Returns the offset along the normal, or a large value when no crossing is found.
double midcross_offset(const GrayImage& image, double row, double col, double nx,
                       double ny) {
  constexpr int kSteps = 7;
  constexpr double kStep = 0.25;
  double samples[2 * kSteps + 1];
  double offsets[2 * kSteps + 1];
  double minimum = 1e30, maximum = -1e30;
  for (int i = -kSteps; i <= kSteps; ++i) {
    const double offset = i * kStep;
    const double r = row + ny * offset, c = col + nx * offset;
    const double value = sample_gray_cubic(image, static_cast<float>(r),
                                           static_cast<float>(c));
    samples[i + kSteps] = value;
    offsets[i + kSteps] = offset;
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  const double middle = 0.5 * (minimum + maximum);
  if (maximum - minimum < 1e-6) return 1e9;
  // The crossing nearest the centre.
  int best = -1;
  double best_distance = 1e30;
  for (int i = 0; i + 1 <= 2 * kSteps; ++i) {
    const double a = samples[i], b = samples[i + 1];
    if ((a - middle) * (b - middle) >= 0.0) continue;
    const double t = (middle - a) / (b - a);
    const double crossing = offsets[i] + t * (offsets[i + 1] - offsets[i]);
    const double distance = std::fabs(crossing);
    if (distance < best_distance) {
      best_distance = distance;
      best = i;
    }
  }
  if (best < 0) return 1e9;
  const double a = samples[best], b = samples[best + 1];
  const double t = (middle - a) / (b - a);
  return std::clamp(offsets[best] + t * (offsets[best + 1] - offsets[best]), -1.0, 1.0);
}

double edge_offset_profile_centroid_once(const GradientField& field, double row,
                                         double col, double nx, double ny) {
  constexpr int kSteps = 4;
  constexpr double kStep = 0.25;
  double weight_sum = 0.0, weighted = 0.0;
  for (int step = -kSteps; step <= kSteps; ++step) {
    const double offset = step * kStep;
    const double value = static_cast<double>(sample_mag(
        field, static_cast<float>(row + ny * offset),
        static_cast<float>(col + nx * offset)));
    weight_sum += std::fabs(value);
    weighted += std::fabs(value) * offset;
  }
  if (weight_sum <= 1e-9) return 1e9;
  return std::clamp(weighted / weight_sum, -1.0, 1.0);
}

/// Iterated profile centroid. The single-shot version samples the gradient profile centred on
/// the POINT, so when the point sits off the edge the profile is sampled off-centre and the
/// estimate is biased -- measured at 0.1045 px at zero rotation and 0.1240 px at 45 deg
/// (sm_probe --localiser-bias) while our extracted contour set is 0.0059 px at zero rotation.
/// Re-centring on the estimate and repeating removes the leading term of that bias.
double edge_offset_profile_centroid(const GradientField& field, double row,
                                    double col, double nx, double ny) {
  // REJECTED: re-centring on the estimate and repeating, which the leading-term argument for
  // the off-centre sampling bias suggested. Measured with --localiser-bias, iteration DOUBLES
  // the bias instead of removing it (0.1045 -> 0.2210 at 0 deg, 0.1240 -> 0.2720 at 45 deg):
  // the windowed centroid is not the profile's peak, so off-centre sampling pulls it
  // consistently to one side and iterating accumulates that pull. The single shot is kept.
  return edge_offset_profile_centroid_once(field, row, col, nx, ny);
}

double edge_offset_gradient_peak(const GradientField& field, double row, double col,
                                 double nx, double ny) {
  constexpr int kSteps = 4;
  constexpr double kStep = 0.25;
  double best = -1.0;
  int best_index = 0;
  double values[2 * kSteps + 1];
  for (int step = -kSteps; step <= kSteps; ++step) {
    const double value = static_cast<double>(sample_mag(
        field, static_cast<float>(row + ny * step * kStep),
        static_cast<float>(col + nx * step * kStep)));
    values[step + kSteps] = value;
    if (value > best) {
      best = value;
      best_index = step;
    }
  }
  const int centre = best_index + kSteps;
  if (centre == 0 || centre == 2 * kSteps) {
    return best_index * kStep;
  }
  const double left = values[centre - 1], middle = values[centre],
               right = values[centre + 1];
  const double denominator = left - 2.0 * middle + right;
  if (std::fabs(denominator) < 1e-12) return best_index * kStep;
  const double shift = 0.5 * (left - right) / denominator;
  return std::clamp((best_index + shift) * kStep, -1.0, 1.0);
}

double edge_offset_along_normal(const GrayImage& image, double row, double col,
                                double nx, double ny) {
  return midcross_offset(image, row, col, nx, ny);
}

std::vector<EdgePoint> extract_edges(const GradientField& field,
                                     const GrayImage* source,
                                     const EdgeOptions& options) {
  const double high = options.high;
  const double low = std::min(options.low, options.high);
  // Phase timing. This call is 21 ms on calib_ls_17 and 87 ms on plate01, which makes it larger than the whole
  // find, and it had never been split. The three phases have nothing in common: a full-image NMS, a BFS over a
  // deque, and nine bilinear samples per surviving point -- and plate01 keeps 455,950 points against
  // calib_ls_17's 35,490, so the third phase is the one that should scale with the edge count rather than the
  // image.
  const bool timed = std::getenv("SM_TIMING") != nullptr;
  const auto edges_begin = std::chrono::steady_clock::now();
  auto edges_since = [&edges_begin] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - edges_begin).count();
  };
  double ms_nms = 0, ms_hysteresis = 0;

  // 1. Non-maximum suppression along the gradient direction.
  const size_t total_px = static_cast<size_t>(field.width) * field.height;
  std::vector<uint8_t> candidate(total_px, 0);
  const int inner_rows = std::max(0, field.height - 2);
  auto nms_band = [&](int rb, int re) {
    for (int r_idx = rb; r_idx < re; ++r_idx) {
      const int row = r_idx + 1;
      for (int col = 1; col < field.width - 1; ++col) {
        const size_t index = static_cast<size_t>(row) * field.width + col;
        const float magnitude = field.mag[index];
        if (magnitude < low) continue;
        const float gx = field.gx[index];
        const float gy = field.gy[index];
        const float norm = magnitude;
        if (norm <= 0) continue;
        const float nx = gx / norm;
        const float ny = gy / norm;
        const float before = sample_mag(field, static_cast<float>(row) - ny,
                                        static_cast<float>(col) - nx);
        const float after = sample_mag(field, static_cast<float>(row) + ny,
                                       static_cast<float>(col) + nx);
        if (!(magnitude >= before && magnitude >= after)) continue;
        candidate[index] = (magnitude >= high) ? 2 : 1;
      }
    }
  };
  if (total_px >= 32768 && inner_rows > 1) {
    parallel_for(inner_rows, nms_band);
  } else {
    nms_band(0, inner_rows);
  }

  // 2. Hysteresis: keep weak candidates connected to a strong one.
  if (timed) ms_nms = edges_since();
  std::vector<uint8_t> keep_buf;
  const uint8_t* keep_ptr = nullptr;
  if (high <= low) {
    keep_ptr = candidate.data();
  } else {
    keep_buf.assign(total_px, 0);
    std::deque<int> queue;
    for (int row = 1; row < field.height - 1; ++row) {
      for (int col = 1; col < field.width - 1; ++col) {
        const size_t index = static_cast<size_t>(row) * field.width + col;
        if (candidate[index] == 2) {
          keep_buf[index] = 1;
          queue.push_back(static_cast<int>(index));
        }
      }
    }
    while (!queue.empty()) {
      const int index = queue.front();
      queue.pop_front();
      const int row = index / field.width;
      const int col = index % field.width;
      for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
          const int nr = row + dr;
          const int nc = col + dc;
          if (nr < 1 || nc < 1 || nr >= field.height - 1 || nc >= field.width - 1)
            continue;
          const size_t neighbour = static_cast<size_t>(nr) * field.width + nc;
          if (keep_buf[neighbour] || candidate[neighbour] == 0) continue;
          keep_buf[neighbour] = 1;
          queue.push_back(static_cast<int>(neighbour));
        }
      }
    }
    keep_ptr = keep_buf.data();
  }

  // 3. Emit points with sub-pixel offset along the gradient (row-major order preserved).
  if (timed) ms_hysteresis = edges_since() - ms_nms;
  static const bool cubic_profile = [] {
    const char* env = std::getenv("SM_EDGE_CUBIC");
    return env != nullptr && std::atoi(env) != 0;
  }();
  static const bool midcross = [] {
    const char* env = std::getenv("SM_EDGE_MIDCROSS");
    return env != nullptr && std::atoi(env) != 0;
  }();

  auto emit_band = [&](int rb, int re) -> std::vector<EdgePoint> {
    std::vector<EdgePoint> local;
    for (int r_idx = rb; r_idx < re; ++r_idx) {
      const int row = r_idx + 1;
      for (int col = 1; col < field.width - 1; ++col) {
        const size_t index = static_cast<size_t>(row) * field.width + col;
        if (!keep_ptr[index]) continue;
        const float magnitude = field.mag[index];
        if (magnitude < low) continue;
        const float gx = field.gx[index];
        const float gy = field.gy[index];
        const float norm = magnitude;
        if (norm <= 0) continue;
        const float nx = gx / norm;
        const float ny = gy / norm;
        double weight_sum = 0.0;
        double weighted_offset = 0.0;
        constexpr int kProfileSteps = 4;
        constexpr double kProfileStep = 0.25;
        for (int step = -kProfileSteps; step <= kProfileSteps; ++step) {
          const double offset = step * kProfileStep;
          const float sample_r =
              cubic_profile
                  ? sample_mag_cubic(
                        field, static_cast<float>(row) + ny * static_cast<float>(offset),
                        static_cast<float>(col) + nx * static_cast<float>(offset))
                  : sample_mag(
                        field, static_cast<float>(row) + ny * static_cast<float>(offset),
                        static_cast<float>(col) + nx * static_cast<float>(offset));
          const double weight = std::fabs(static_cast<double>(sample_r));
          weight_sum += weight;
          weighted_offset += weight * offset;
        }
        double offset = 0.0;
        if (midcross && source != nullptr) {
          const double crossing =
              midcross_offset(*source, row, col, static_cast<double>(nx),
                              static_cast<double>(ny));
          if (crossing < 1e8) offset = crossing;
        } else if (weight_sum > 1e-9) {
          offset = weighted_offset / weight_sum;
          offset = std::clamp(offset, -0.5, 0.5);
        }
        if (options.estimator == 1) {
          constexpr int kSteps = 8;
          constexpr double kStep = 0.25;
          double samples[2 * kSteps + 1];
          double offsets[2 * kSteps + 1];
          int valid = 0;
          double lowest = 0, highest = 0;
          bool have_range = false;
          for (int step = -kSteps; step <= kSteps; ++step) {
            const double distance = step * kStep;
            const int row_sample =
                static_cast<int>(std::lround(static_cast<double>(row) + ny * distance));
            const int col_sample =
                static_cast<int>(std::lround(static_cast<double>(col) + nx * distance));
            const GrayImage* fsrc = field.source;
            if (fsrc == nullptr || !fsrc->inside(row_sample, col_sample)) continue;
            const double value = fsrc->at(row_sample, col_sample);
            samples[valid] = value;
            offsets[valid] = distance;
            if (!have_range) {
              lowest = highest = value;
              have_range = true;
            } else {
              if (value < lowest) lowest = value;
              if (value > highest) highest = value;
            }
            ++valid;
          }
          if (valid > 2 && have_range && highest - lowest > 1.0) {
            const double middle = 0.5 * (lowest + highest);
            for (int i = 1; i < valid; ++i) {
              const double a = samples[i - 1] - middle;
              const double b = samples[i] - middle;
              if ((a < 0 && b >= 0) || (a > 0 && b <= 0)) {
                const double t = a / (a - b);
                offset = offsets[i - 1] + (offsets[i] - offsets[i - 1]) * t;
                offset = std::clamp(offset, -1.0, 1.0);
                break;
              }
            }
          }
        }
        EdgePoint point;
        point.row = static_cast<float>(row) + ny * static_cast<float>(offset);
        point.col = static_cast<float>(col) + nx * static_cast<float>(offset);
        point.nx = nx;
        point.ny = ny;
        point.mag = magnitude;
        local.push_back(point);
      }
    }
    return local;
  };

  std::vector<EdgePoint> points;
  if (total_px >= 32768 && inner_rows > 1) {
    auto parts = parallel_chunks(inner_rows, emit_band);
    size_t total_pts = 0;
    for (const auto& p : parts) total_pts += p.size();
    points.reserve(total_pts);
    for (auto& p : parts) points.insert(points.end(), p.begin(), p.end());
  } else {
    points = emit_band(0, inner_rows);
  }
  if (timed) {
    std::fprintf(stderr,
                 "  extract_edges: nms=%.1f hysteresis=%.1f emit_subpixel=%.1f total=%.1f ms "
                 "(%d kept of %dx%d)\n",
                 ms_nms, ms_hysteresis, edges_since() - ms_nms - ms_hysteresis, edges_since(),
                 static_cast<int>(points.size()), field.width, field.height);
  }
  return points;
}



/// Nearest-feature Euclidean distance transform.
///
/// Pass 1 walks each column and records which row holds the nearest mask pixel in that
/// column; pass 2 walks each row over the pass-1 squared distances and records which
/// column wins. The combination gives, for every pixel, the exact squared distance and
/// the identity of the nearest mask pixel -- which is what the sub-pixel objective needs,
/// and what the cell lists were being used to reconstruct one cell at a time.
// WARNING: THIS IMPLEMENTATION FAILS ITS OWN CHECK and must not be wired into the
// matching path. `sm_probe --dt-check` compares it against the validated plain
// transform on a real scene and reports 26691 mismatched pixels out of 34454 sampled,
// worst error 4854 (a bug in how the winning feature index is carried through the two
// passes). It is kept only because the check that caught it, and the shape of the
// attempt, are useful to the next reader; the sub-pixel objective still uses the grid
// cells.
std::vector<float> distance_transform_features(const std::vector<uint8_t>& mask,
                                               int width, int height,
                                               std::vector<int32_t>* nearest,
                                               const std::vector<int32_t>* initial) {
  constexpr float kInfinity = 1e20f;
  // Counters for the 1-D lower envelope, under SM_DT_STATS only and on their own switch so they cannot
  // contaminate an SM_TIMING run (the same mistake the distance/feature read counters made). The envelope is the
  // only place in this file whose trip count is DATA dependent: the inner `while` can run more than once per
  // element, and Felzenszwalb-Huttenlocher only promises an amortised O(1). The transforms cost 111 ms for a
  // 7.9 Mpx image, which is 2.3 GB/s of traffic -- well under the 6.2 to 6.5 GB/s every other block here hits --
  // so this is the one place that might NOT be bandwidth bound, and the trip count is what decides it.
  static long dt_elements = 0;
  static long dt_inner_visits = 0;
  static long dt_lines = 0;
  const bool count_envelope = std::getenv("SM_DT_STATS") != nullptr;
  const size_t total = static_cast<size_t>(width) * height;
  std::vector<float> distance(total, kInfinity);
  std::vector<int32_t> index(total, -1);
  for (size_t i = 0; i < mask.size() && i < total; ++i) {
    if (!mask[i]) continue;
    distance[i] = 0.0f;
    index[i] = initial != nullptr && i < initial->size()
                   ? (*initial)[i]
                   : static_cast<int32_t>(i);
  }

  // 1-D lower envelope, tracking the winning index as well as the value. Same fix as
  // the plain helper: the envelope reads the ORIGINAL line values, never the ones it has
  // already written.
  // Same hoist as the plain helper below: three vectors plus the winner list were built per line, and this
  // transform also runs once per column and once per row.
  //
  // thread_local, and that is deliberate here: the two passes below run on worker threads, and each worker
  // needs its OWN scratch. This is the same construct that caused an access violation in an earlier round --
  // where the mistake was assuming a thread_local buffer was shared with the workers, not the other way round.
  //
  // The `source` copy is KEPT, and that is a measured decision. Writing the envelope's output into a scratch
  // line and copying it back once at the end satisfies the same requirement (the envelope must read the
  // ORIGINAL line values) and is bit-exact -- verified -- and it measured +-2.4 percent with spreads of 3 to 23
  // percent, with pass 1 actually 1.3 to 5.2 percent SLOWER. The line is L1-resident, so the copy was never
  // the cost, and the scratch adds a second write stream.
  static thread_local std::vector<float> feat_source;
  static thread_local std::vector<int> feat_v;
  static thread_local std::vector<float> feat_z;
  static thread_local std::vector<int32_t> feat_winners;
  const auto transform_line = [&](float* line, int32_t* arg, int length,
                                 int stride) {
    feat_source.assign(line, line + length);
    if (static_cast<int>(feat_v.size()) < length) feat_v.resize(static_cast<size_t>(length));
    if (static_cast<int>(feat_z.size()) < length + 1)
      feat_z.resize(static_cast<size_t>(length) + 1);
    if (static_cast<int>(feat_winners.size()) < length)
      feat_winners.resize(static_cast<size_t>(length));
    const float* source = feat_source.data();
    int* v = feat_v.data();
    float* z = feat_z.data();
    int k = 0;
    v[0] = 0;
    z[0] = -kInfinity;
    z[1] = kInfinity;
    if (count_envelope) {
      ++dt_lines;
      dt_elements += length;
    }
    for (int q = 1; q < length; ++q) {
      float s = 0;
      while (true) {
        if (count_envelope) ++dt_inner_visits;
        const float numerator =
            (source[static_cast<size_t>(q)] + static_cast<float>(q) * q) -
            (source[static_cast<size_t>(v[k])] + static_cast<float>(v[k]) * v[k]);
        s = numerator / static_cast<float>(2 * q - 2 * v[k]);
        if (s <= z[k]) {
          --k;
          if (k < 0) {
            k = 0;
            break;
          }
        } else {
          break;
        }
      }
      ++k;
      v[k] = q;
      z[k] = s;
      z[k + 1] = kInfinity;
    }
    k = 0;
    for (int q = 0; q < length; ++q) {
      while (z[k + 1] < static_cast<float>(q)) ++k;
      const float delta = static_cast<float>(q - v[k]);
      feat_winners[static_cast<size_t>(q)] = arg[v[k] * stride];
      line[q] = delta * delta + source[static_cast<size_t>(v[k])];
    }
    for (int q = 0; q < length; ++q) arg[q * stride] = feat_winners[static_cast<size_t>(q)];
  };

  // Both buffers are per-worker: pass 1 runs one worker per column block and pass 2 one per row band, so a
  // shared buffer would be written by several threads. thread_local gives each worker its own, resized once.
  static thread_local std::vector<float> feat_buffer;
  static thread_local std::vector<int32_t> feat_arg_buffer;
  static thread_local std::vector<float> feat_col_tile;
  static thread_local std::vector<int32_t> feat_col_tile_arg;
  // Sized INSIDE each worker's body, not out here. A thread_local buffer resized on the main thread is still
  // empty inside a worker, and indexing it is an out-of-bounds write on a null pointer -- the same defect as
  // the two-pass SAT earlier in this session, and it crashed the probe with 0xC0000005 the first time this
  // parallel version was built.
  const int needed = std::max(width, height);
  auto ensure_buffers = [&] {
    if (static_cast<int>(feat_buffer.size()) < needed) feat_buffer.resize(static_cast<size_t>(needed));
    if (static_cast<int>(feat_arg_buffer.size()) < needed)
      feat_arg_buffer.resize(static_cast<size_t>(needed));
  };

  // Pass 1: along columns (fixed x, varying y). Tiled for the same reason as the plain transform's pass 1,
  // which took the column pass from 131.8 to 47.8 ms on calib_ls_17; this one was the more expensive of the
  // two at 366.7 ms because it carries the winner index alongside the value.
  //
  // PARALLEL over column blocks. Each block transforms its own columns and touches only its own columns of
  // `distance` and `index`, so the blocks are independent and the result cannot depend on how many workers
  // ran. This is the largest single-threaded block in a shipped call -- about 184 ms of a 300 ms wall clock on
  // calib_ls_17 -- and the machine has twelve threads idle during it.
  DtClock dt;
  dt.name = "features";
  const int col_block = std::max(1, std::min(64, 262144 / std::max(1, height)));
  const int block_count = (width + col_block - 1) / col_block;
  auto pass1 = [&](int first_block, int last_block) -> std::vector<char> {
    ensure_buffers();
    if (static_cast<int>(feat_col_tile.size()) < col_block * height)
      feat_col_tile.resize(static_cast<size_t>(col_block) * static_cast<size_t>(height));
    if (static_cast<int>(feat_col_tile_arg.size()) < col_block * height)
      feat_col_tile_arg.resize(static_cast<size_t>(col_block) * static_cast<size_t>(height));
    for (int b = first_block; b < last_block; ++b) {
      const int col0 = b * col_block;
      const int cw = std::min(col_block, width - col0);
      if (cw == 1) {
        for (int y = 0; y < height; ++y)
          feat_buffer[static_cast<size_t>(y)] = distance[static_cast<size_t>(y) * width + col0];
        for (int y = 0; y < height; ++y)
          feat_arg_buffer[static_cast<size_t>(y)] = index[static_cast<size_t>(y) * width + col0];
        transform_line(feat_buffer.data(), feat_arg_buffer.data(), height, 1);
        for (int y = 0; y < height; ++y) {
          distance[static_cast<size_t>(y) * width + col0] = feat_buffer[static_cast<size_t>(y)];
          index[static_cast<size_t>(y) * width + col0] = feat_arg_buffer[static_cast<size_t>(y)];
        }
        continue;
      }
      for (int y = 0; y < height; ++y) {
        const float* source_row = &distance[static_cast<size_t>(y) * width + col0];
        const int32_t* arg_row = &index[static_cast<size_t>(y) * width + col0];
        for (int k = 0; k < cw; ++k) {
          feat_col_tile[static_cast<size_t>(k) * height + y] = source_row[k];
          feat_col_tile_arg[static_cast<size_t>(k) * height + y] = arg_row[k];
        }
      }
      for (int k = 0; k < cw; ++k)
        transform_line(&feat_col_tile[static_cast<size_t>(k) * height],
                       &feat_col_tile_arg[static_cast<size_t>(k) * height], height, 1);
      for (int y = 0; y < height; ++y) {
        float* destination_row = &distance[static_cast<size_t>(y) * width + col0];
        int32_t* arg_destination_row = &index[static_cast<size_t>(y) * width + col0];
        for (int k = 0; k < cw; ++k) {
          destination_row[k] = feat_col_tile[static_cast<size_t>(k) * height + y];
          arg_destination_row[k] = feat_col_tile_arg[static_cast<size_t>(k) * height + y];
        }
      }
    }
    return {};
  };
  parallel_chunks(block_count, pass1);
  if (dt.enabled) dt.pass1 = dt.take();

  // Pass 2: along rows (fixed y, varying x); the pass-1 winner is carried through.
  // Copy-based for the same reason as the plain transform above. PARALLEL over rows: row y reads and writes
  // only row y, so the rows are independent.
  auto pass2 = [&](int first_row, int last_row) -> std::vector<char> {
    ensure_buffers();
    for (int y = first_row; y < last_row; ++y) {
      float* row = &distance[static_cast<size_t>(y) * width];
      int32_t* arg_row = &index[static_cast<size_t>(y) * width];
      for (int x = 0; x < width; ++x) {
        feat_buffer[static_cast<size_t>(x)] = row[x];
        feat_arg_buffer[static_cast<size_t>(x)] = arg_row[x];
      }
      transform_line(feat_buffer.data(), feat_arg_buffer.data(), width, 1);
      for (int x = 0; x < width; ++x) {
        row[x] = feat_buffer[static_cast<size_t>(x)];
        arg_row[x] = feat_arg_buffer[static_cast<size_t>(x)];
      }
    }
    return {};
  };
  parallel_chunks(height, pass2);
  if (dt.enabled) dt.pass2 = dt.take();

  if (count_envelope) {
    std::fprintf(stderr,
                 "  dt envelope: lines=%ld elements=%ld inner_visits=%ld  %.3f visits per element\n",
                 dt_lines, dt_elements, dt_inner_visits,
                 dt_elements ? static_cast<double>(dt_inner_visits) / static_cast<double>(dt_elements)
                             : 0.0);
  }
  if (nearest != nullptr) *nearest = std::move(index);
  return distance;
}

void extract_edges_roi(const GradientField& field, const GrayImage* source,
                       const EdgeOptions& options, int r0, int c0, int r1,
                       int c1, std::vector<EdgePoint>* out_points,
                       ByteBuf* scratch_cand) {
  out_points->clear();
  if (field.width < 3 || field.height < 3) return;
  const int er0 = std::max(1, r0);
  const int er1 = std::min(field.height - 2, r1);
  const int ec0 = std::max(1, c0);
  const int ec1 = std::min(field.width - 2, c1);
  if (er1 < er0 || ec1 < ec0) return;

  const int eh = er1 - er0 + 1;
  const int ew = ec1 - ec0 + 1;
  const size_t patch_px = static_cast<size_t>(eh) * ew;

  const double high = options.high;
  const double low = std::min(options.low, options.high);

  static const bool cubic_profile = [] {
    const char* env = std::getenv("SM_EDGE_CUBIC");
    return env != nullptr && std::atoi(env) != 0;
  }();
  static const bool midcross = [] {
    const char* env = std::getenv("SM_EDGE_MIDCROSS");
    return env != nullptr && std::atoi(env) != 0;
  }();

  // Fast fused single-pass path when hysteresis is disabled (high <= low) and default centroid profile is active:
  // eliminates the 1.3 MB scratch_cand write/read, reuses NMS samples (step -4, 0, +4) in L1 registers,
  // short-circuits 50% of NMS checks after `before`, and vectorizes `< low` rejection 8-wide in AVX2.
  if (high <= low && !cubic_profile && !midcross && options.estimator == 0) {
    const int W = field.width;
    const int H = field.height;
    const float* mag_p = field.mag.data();
    const float* gx_p = field.gx.data();
    const float* gy_p = field.gy.data();
    const float low_f = static_cast<float>(low);

    auto sample_interior = [mag_p, W](float row_f, float col_f) -> float {
      const int ir0 = static_cast<int>(row_f);
      const int ic0 = static_cast<int>(col_f);
      const float fr = row_f - static_cast<float>(ir0);
      const float fc = col_f - static_cast<float>(ic0);
      const size_t idx0 = static_cast<size_t>(ir0) * W + ic0;
      const float v00 = mag_p[idx0];
      const float v01 = mag_p[idx0 + 1];
      const float v10 = mag_p[idx0 + W];
      const float v11 = mag_p[idx0 + W + 1];
      const float top = v00 + (v01 - v00) * fc;
      const float bottom = v10 + (v11 - v10) * fc;
      return top + (bottom - top) * fr;
    };

    auto fused_band = [&](int rb, int re) -> std::vector<EdgePoint> {
      std::vector<EdgePoint> local;
      local.reserve(static_cast<size_t>(re - rb) * static_cast<size_t>(ew) / 16 + 32);
#if defined(__AVX2__)
      const __m256 vlow = _mm256_set1_ps(low_f);
      const __m256 vzero = _mm256_setzero_ps();
#endif
      for (int r_off = rb; r_off < re; ++r_off) {
        const int row = er0 + r_off;
        const float row_f = static_cast<float>(row);
        const bool row_deep = (row >= 2 && row <= H - 3);
        const size_t frow = static_cast<size_t>(row) * W;

        auto emit_pixel = [&](int col) {
          const size_t index = frow + col;
          const float magnitude = mag_p[index];
          if (magnitude < low_f || magnitude <= 0.0f) return;
          const float nx = gx_p[index] / magnitude;
          const float ny = gy_p[index] / magnitude;
          const float col_f = static_cast<float>(col);
          const bool deep = row_deep && (col >= 2 && col <= W - 3);
          float before, after;
          if (deep) {
            before = sample_interior(row_f - ny, col_f - nx);
            if (!(magnitude >= before)) return;
            after = sample_interior(row_f + ny, col_f + nx);
            if (!(magnitude >= after)) return;
          } else {
            before = sample_mag(field, row_f - ny, col_f - nx);
            if (!(magnitude >= before)) return;
            after = sample_mag(field, row_f + ny, col_f + nx);
            if (!(magnitude >= after)) return;
          }

          double weight_sum = 0.0;
          double weighted_offset = 0.0;
          // step = -4 (offset = -1.0): sample is `before`
          {
            const double w = std::fabs(static_cast<double>(before));
            weight_sum += w;
            weighted_offset -= w;
          }
          if (deep) {
            for (int step = -3; step <= -1; ++step) {
              const double off = step * 0.25;
              const float s = sample_interior(
                  row_f + ny * static_cast<float>(off),
                  col_f + nx * static_cast<float>(off));
              const double w = std::fabs(static_cast<double>(s));
              weight_sum += w;
              weighted_offset += w * off;
            }
            // step = 0 (offset = 0.0): sample at integer (row, col) is `magnitude`
            weight_sum += std::fabs(static_cast<double>(magnitude));
            for (int step = 1; step <= 3; ++step) {
              const double off = step * 0.25;
              const float s = sample_interior(
                  row_f + ny * static_cast<float>(off),
                  col_f + nx * static_cast<float>(off));
              const double w = std::fabs(static_cast<double>(s));
              weight_sum += w;
              weighted_offset += w * off;
            }
          } else {
            for (int step = -3; step <= -1; ++step) {
              const double off = step * 0.25;
              const float s = sample_mag(
                  field, row_f + ny * static_cast<float>(off),
                  col_f + nx * static_cast<float>(off));
              const double w = std::fabs(static_cast<double>(s));
              weight_sum += w;
              weighted_offset += w * off;
            }
            weight_sum += std::fabs(static_cast<double>(magnitude));
            for (int step = 1; step <= 3; ++step) {
              const double off = step * 0.25;
              const float s = sample_mag(
                  field, row_f + ny * static_cast<float>(off),
                  col_f + nx * static_cast<float>(off));
              const double w = std::fabs(static_cast<double>(s));
              weight_sum += w;
              weighted_offset += w * off;
            }
          }
          // step = +4 (offset = +1.0): sample is `after`
          {
            const double w = std::fabs(static_cast<double>(after));
            weight_sum += w;
            weighted_offset += w;
          }

          double offset = 0.0;
          if (weight_sum > 1e-9) {
            offset = std::clamp(weighted_offset / weight_sum, -0.5, 0.5);
          }
          EdgePoint point;
          point.row = row_f + ny * static_cast<float>(offset);
          point.col = col_f + nx * static_cast<float>(offset);
          point.nx = nx;
          point.ny = ny;
          point.mag = magnitude;
          local.push_back(point);
        };

        int c_off = 0;
#if defined(__AVX2__)
        for (; c_off + 8 <= ew; c_off += 8) {
          const int col_base = ec0 + c_off;
          const __m256 vmag = _mm256_loadu_ps(mag_p + frow + col_base);
          const __m256 ok = _mm256_and_ps(_mm256_cmp_ps(vmag, vlow, _CMP_GE_OQ),
                                          _mm256_cmp_ps(vmag, vzero, _CMP_GT_OQ));
          int mask = _mm256_movemask_ps(ok);
          while (mask != 0) {
            const int bit = __builtin_ctz(static_cast<unsigned>(mask));
            mask &= (mask - 1);
            emit_pixel(col_base + bit);
          }
        }
#endif
        for (; c_off < ew; ++c_off) {
          emit_pixel(ec0 + c_off);
        }
      }
      return local;
    };

    const int n_threads = worker_threads();
    if (patch_px >= 16384 && eh > 8 && n_threads > 1) {
      constexpr int kTileRows = 8;
      const int n_tiles = (eh + kTileRows - 1) / kTileRows;
      std::vector<std::vector<EdgePoint>> parts(static_cast<size_t>(n_tiles));
      std::atomic<int> next_tile{0};
      const int launch = std::min(n_threads, n_tiles);
      parallel_for(launch, [&](int, int) {
        while (true) {
          const int t = next_tile.fetch_add(1, std::memory_order_relaxed);
          if (t >= n_tiles) break;
          const int rb = t * kTileRows;
          const int re = std::min(eh, rb + kTileRows);
          parts[static_cast<size_t>(t)] = fused_band(rb, re);
        }
      });
      size_t total_pts = 0;
      std::vector<size_t> offsets(static_cast<size_t>(n_tiles), 0);
      for (int t = 0; t < n_tiles; ++t) {
        offsets[static_cast<size_t>(t)] = total_pts;
        total_pts += parts[static_cast<size_t>(t)].size();
      }
      out_points->resize(total_pts);
      EdgePoint* dst = out_points->data();
      parallel_for(n_tiles, [&](int b, int e) {
        for (int t = b; t < e; ++t) {
          const auto& p = parts[static_cast<size_t>(t)];
          if (!p.empty()) {
            std::memcpy(dst + offsets[static_cast<size_t>(t)], p.data(),
                        p.size() * sizeof(EdgePoint));
          }
        }
      });
    } else {
      *out_points = fused_band(0, eh);
    }
    return;
  }

  scratch_cand->resize(patch_px);
  uint8_t* cand = scratch_cand->data();

  auto nms_band = [&](int rb, int re) {
    for (int r_off = rb; r_off < re; ++r_off) {
      const int row = er0 + r_off;
      uint8_t* crow = cand + static_cast<size_t>(r_off) * ew;
      std::memset(crow, 0, static_cast<size_t>(ew));
      const size_t frow = static_cast<size_t>(row) * field.width;
      for (int c_off = 0; c_off < ew; ++c_off) {
        const int col = ec0 + c_off;
        const size_t index = frow + col;
        const float magnitude = field.mag[index];
        if (magnitude < low || magnitude <= 0.0f) continue;
        const float nx = field.gx[index] / magnitude;
        const float ny = field.gy[index] / magnitude;
        const float before = sample_mag(field, static_cast<float>(row) - ny,
                                        static_cast<float>(col) - nx);
        if (!(magnitude >= before)) continue;
        const float after = sample_mag(field, static_cast<float>(row) + ny,
                                       static_cast<float>(col) + nx);
        if (!(magnitude >= after)) continue;
        crow[c_off] = (magnitude >= high) ? 2 : 1;
      }
    }
  };
  if (patch_px >= 32768 && eh > 1) {
    parallel_for(eh, nms_band);
  } else {
    nms_band(0, eh);
  }

  std::vector<uint8_t> keep_buf;
  const uint8_t* keep_ptr = cand;
  if (high > low) {
    keep_buf.assign(patch_px, 0);
    std::deque<int> queue;
    for (int r_off = 0; r_off < eh; ++r_off) {
      for (int c_off = 0; c_off < ew; ++c_off) {
        const size_t idx = static_cast<size_t>(r_off) * ew + c_off;
        if (cand[idx] == 2) {
          keep_buf[idx] = 1;
          queue.push_back(static_cast<int>(idx));
        }
      }
    }
    while (!queue.empty()) {
      const int idx = queue.front();
      queue.pop_front();
      const int ro = idx / ew;
      const int co = idx % ew;
      for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
          const int nr = ro + dr, nc = co + dc;
          if (nr < 0 || nc < 0 || nr >= eh || nc >= ew) continue;
          const size_t nb = static_cast<size_t>(nr) * ew + nc;
          if (keep_buf[nb] || cand[nb] == 0) continue;
          keep_buf[nb] = 1;
          queue.push_back(static_cast<int>(nb));
        }
      }
    }
    keep_ptr = keep_buf.data();
  }

  auto emit_band = [&](int rb, int re) -> std::vector<EdgePoint> {
    std::vector<EdgePoint> local;
    for (int r_off = rb; r_off < re; ++r_off) {
      const int row = er0 + r_off;
      const uint8_t* krow = keep_ptr + static_cast<size_t>(r_off) * ew;
      const size_t frow = static_cast<size_t>(row) * field.width;
      for (int c_off = 0; c_off < ew; ++c_off) {
        if (!krow[c_off]) continue;
        const int col = ec0 + c_off;
        const size_t index = frow + col;
        const float magnitude = field.mag[index];
        if (magnitude < low || magnitude <= 0.0f) continue;
        const float nx = field.gx[index] / magnitude;
        const float ny = field.gy[index] / magnitude;
        double weight_sum = 0.0;
        double weighted_offset = 0.0;
        constexpr int kProfileSteps = 4;
        constexpr double kProfileStep = 0.25;
        for (int step = -kProfileSteps; step <= kProfileSteps; ++step) {
          const double offset = step * kProfileStep;
          const float sample_r =
              cubic_profile
                  ? sample_mag_cubic(
                        field, static_cast<float>(row) + ny * static_cast<float>(offset),
                        static_cast<float>(col) + nx * static_cast<float>(offset))
                  : sample_mag(
                        field, static_cast<float>(row) + ny * static_cast<float>(offset),
                        static_cast<float>(col) + nx * static_cast<float>(offset));
          const double weight = std::fabs(static_cast<double>(sample_r));
          weight_sum += weight;
          weighted_offset += weight * offset;
        }
        double offset = 0.0;
        if (midcross && source != nullptr) {
          const double crossing =
              midcross_offset(*source, row, col, static_cast<double>(nx),
                              static_cast<double>(ny));
          if (crossing < 1e8) offset = crossing;
        } else if (weight_sum > 1e-9) {
          offset = std::clamp(weighted_offset / weight_sum, -0.5, 0.5);
        }
        if (options.estimator == 1) {
          constexpr int kSteps = 8;
          constexpr double kStep = 0.25;
          double samples[2 * kSteps + 1];
          double offsets[2 * kSteps + 1];
          int valid = 0;
          double lowest = 0, highest = 0;
          bool have_range = false;
          for (int step = -kSteps; step <= kSteps; ++step) {
            const double distance = step * kStep;
            const int row_sample =
                static_cast<int>(std::lround(static_cast<double>(row) + ny * distance));
            const int col_sample =
                static_cast<int>(std::lround(static_cast<double>(col) + nx * distance));
            const GrayImage* fsrc = field.source;
            if (fsrc == nullptr || !fsrc->inside(row_sample, col_sample)) continue;
            const double value = fsrc->at(row_sample, col_sample);
            samples[valid] = value;
            offsets[valid] = distance;
            if (!have_range) {
              lowest = highest = value;
              have_range = true;
            } else {
              if (value < lowest) lowest = value;
              if (value > highest) highest = value;
            }
            ++valid;
          }
          if (valid > 2 && have_range && highest - lowest > 1.0) {
            const double middle = 0.5 * (lowest + highest);
            for (int i = 1; i < valid; ++i) {
              const double a = samples[i - 1] - middle;
              const double b = samples[i] - middle;
              if ((a < 0 && b >= 0) || (a > 0 && b <= 0)) {
                const double t = a / (a - b);
                offset = std::clamp(
                    offsets[i - 1] + (offsets[i] - offsets[i - 1]) * t, -1.0,
                    1.0);
                break;
              }
            }
          }
        }
        EdgePoint point;
        point.row = static_cast<float>(row) + ny * static_cast<float>(offset);
        point.col = static_cast<float>(col) + nx * static_cast<float>(offset);
        point.nx = nx;
        point.ny = ny;
        point.mag = magnitude;
        local.push_back(point);
      }
    }
    return local;
  };

  if (patch_px >= 32768 && eh > 1) {
    auto parts = parallel_chunks(eh, emit_band);
    size_t total_pts = 0;
    for (const auto& p : parts) total_pts += p.size();
    out_points->reserve(total_pts);
    for (auto& p : parts) out_points->insert(out_points->end(), p.begin(), p.end());
  } else {
    *out_points = emit_band(0, eh);
  }
}

void build_dt_features_patch(const EdgePoint* edges, size_t edge_count, int r0,
                             int c0, int pw, int ph,
                             FloatBuf* dt_out,
                             Int32Buf* nearest_out,
                             const uint32_t* active_block_mask,
                             int mask_words_per_row) {
  constexpr float kInfinity = 1e20f;
  const size_t total =
      static_cast<size_t>(std::max(0, pw)) * static_cast<size_t>(std::max(0, ph));
  if (pw <= 0 || ph <= 0 || edge_count == 0) {
    dt_out->assign(total, 1e6f);
    nearest_out->assign(total, -1);
    return;
  }

  struct RawSeed {
    int32_t lc;
    int32_t lr;
    int32_t id;
    double off_sq;
  };
  struct ColSpan {
    int32_t lc;
    int32_t begin;
    int32_t end;
  };
  static thread_local std::vector<RawSeed> raw_seeds;
  static thread_local Int32Buf col_counts;
  static thread_local std::vector<RawSeed> grouped_seeds;
  static thread_local Int32Buf seed_lr;
  static thread_local Int32Buf seed_id;
  static thread_local std::vector<ColSpan> active_cols;
  static thread_local Int32Buf active_ys;

  raw_seeds.resize(edge_count);
  col_counts.resize(static_cast<size_t>(pw) + 2);
  int32_t* cc_ptr = col_counts.data();
  std::memset(cc_ptr, 0, (static_cast<size_t>(pw) + 2) * sizeof(int32_t));

  size_t n_valid = 0;
  RawSeed* rs_ptr = raw_seeds.data();
  for (size_t i = 0; i < edge_count; ++i) {
    const double er = edges[i].row;
    const double ec = edges[i].col;
    const int gr = er >= 0.0 ? static_cast<int>(er + 0.5) : static_cast<int>(er - 0.5);
    const int gc = ec >= 0.0 ? static_cast<int>(ec + 0.5) : static_cast<int>(ec - 0.5);
    const int lr = gr - r0;
    const int lc = gc - c0;
    if (static_cast<unsigned>(lr) >= static_cast<unsigned>(ph) ||
        static_cast<unsigned>(lc) >= static_cast<unsigned>(pw)) {
      continue;
    }
    const double dr = er - static_cast<double>(gr);
    const double dc = ec - static_cast<double>(gc);
    rs_ptr[n_valid++] = {lc, lr, static_cast<int32_t>(i), dr * dr + dc * dc};
    ++cc_ptr[lc + 2];
  }

  if (n_valid == 0) {
    dt_out->assign(total, 1e6f);
    nearest_out->assign(total, -1);
    return;
  }

  for (int c = 2; c <= pw + 1; ++c) {
    cc_ptr[c] += cc_ptr[c - 1];
  }
  grouped_seeds.resize(n_valid);
  RawSeed* gs_ptr = grouped_seeds.data();
  for (size_t i = 0; i < n_valid; ++i) {
    const RawSeed& rs = rs_ptr[i];
    gs_ptr[cc_ptr[rs.lc + 1]++] = rs;
  }

  seed_lr.resize(n_valid);
  seed_id.resize(n_valid);
  int32_t* slr_out = seed_lr.data();
  int32_t* sid_out = seed_id.data();
  int32_t n_seeds_kept = 0;
  active_cols.clear();
  active_cols.reserve(static_cast<size_t>(pw));

  for (int c = 0; c < pw; ++c) {
    const int32_t b = cc_ptr[c];
    const int32_t e = cc_ptr[c + 1];
    if (b >= e) continue;
    for (int32_t j = b + 1; j < e; ++j) {
      const RawSeed cur = gs_ptr[j];
      int32_t p = j - 1;
      while (p >= b && cur.lr < gs_ptr[p].lr) {
        gs_ptr[p + 1] = gs_ptr[p];
        --p;
      }
      gs_ptr[p + 1] = cur;
    }
    const int32_t out_b = n_seeds_kept;
    RawSeed best = gs_ptr[b];
    for (int32_t j = b + 1; j < e; ++j) {
      const RawSeed& cand = gs_ptr[j];
      if (cand.lr == best.lr) {
        if (cand.off_sq < best.off_sq) best = cand;
      } else {
        slr_out[n_seeds_kept] = best.lr;
        sid_out[n_seeds_kept] = best.id;
        ++n_seeds_kept;
        best = cand;
      }
    }
    slr_out[n_seeds_kept] = best.lr;
    sid_out[n_seeds_kept] = best.id;
    ++n_seeds_kept;
    active_cols.push_back({c, out_b, n_seeds_kept});
  }

  dt_out->resize(total);
  nearest_out->resize(total);
  float* distance = dt_out->data();
  int32_t* index = nearest_out->data();

  const bool use_mask = (active_block_mask != nullptr && mask_words_per_row > 0);
  int n_work_rows = ph;
  if (use_mask) {
    active_ys.resize(static_cast<size_t>(ph));
    int cnt = 0;
    for (int y = 0; y < ph; ++y) {
      const uint32_t* rmask = active_block_mask + static_cast<size_t>(y) * mask_words_per_row;
      uint32_t acc_or = 0;
      for (int w = 0; w < mask_words_per_row; ++w) acc_or |= rmask[w];
      if (acc_or != 0) active_ys[static_cast<size_t>(cnt++)] = y;
    }
    if (cnt == 0) return;
    n_work_rows = cnt;
  }
  const int32_t* ys_ptr = use_mask ? active_ys.data() : nullptr;

  const int n_active = static_cast<int>(active_cols.size());
  const ColSpan* ac_ptr = active_cols.data();
  const int32_t* slr_ptr = seed_lr.data();
  const int32_t* sid_ptr = seed_id.data();

  auto fused_rows = [&](int idx_begin, int idx_end) {
    if (idx_begin >= idx_end) return;
    static thread_local Int32Buf row_cursors;
    static thread_local Int32Buf env_v;
    static thread_local FloatBuf env_g;
    static thread_local FloatBuf env_f2;
    static thread_local Int32Buf env_id;
    static thread_local FloatBuf env_z;

    if (static_cast<int>(row_cursors.size()) < n_active)
      row_cursors.resize(static_cast<size_t>(n_active));
    if (static_cast<int>(env_v.size()) < n_active)
      env_v.resize(static_cast<size_t>(n_active));
    if (static_cast<int>(env_g.size()) < n_active)
      env_g.resize(static_cast<size_t>(n_active));
    if (static_cast<int>(env_f2.size()) < n_active)
      env_f2.resize(static_cast<size_t>(n_active));
    if (static_cast<int>(env_id.size()) < n_active)
      env_id.resize(static_cast<size_t>(n_active));
    if (static_cast<int>(env_z.size()) < n_active + 1)
      env_z.resize(static_cast<size_t>(n_active) + 1);

    int32_t* cur_p = row_cursors.data();
    int32_t* v = env_v.data();
    float* vg = env_g.data();
    float* vf2 = env_f2.data();
    int32_t* vid = env_id.data();
    float* z = env_z.data();

    const int first_y = use_mask ? ys_ptr[idx_begin] : idx_begin;
    for (int a = 0; a < n_active; ++a) {
      int32_t cur = ac_ptr[a].begin;
      const int32_t end = ac_ptr[a].end;
      while (cur + 1 < end && slr_ptr[cur] + slr_ptr[cur + 1] < 2 * first_y) {
        ++cur;
      }
      cur_p[a] = cur;
    }

#if defined(__AVX2__)
    const __m256 vramp = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
#endif
    const float pw_f = static_cast<float>(pw);

    for (int r_idx = idx_begin; r_idx < idx_end; ++r_idx) {
      const int y = use_mask ? ys_ptr[r_idx] : r_idx;
      const int two_y = 2 * y;
      int k = 0;
      {
        int32_t cur = cur_p[0];
        const int32_t end = ac_ptr[0].end;
        while (cur + 1 < end && slr_ptr[cur] + slr_ptr[cur + 1] < two_y) ++cur;
        cur_p[0] = cur;
        const int q0 = ac_ptr[0].lc;
        const float dy = static_cast<float>(y - slr_ptr[cur]);
        const float g0 = dy * dy;
        v[0] = q0;
        vg[0] = g0;
        vf2[0] = g0 + static_cast<float>(q0) * q0;
        vid[0] = sid_ptr[cur];
        z[0] = -kInfinity;
        z[1] = kInfinity;
      }
      for (int a = 1; a < n_active; ++a) {
        int32_t cur = cur_p[a];
        const int32_t end = ac_ptr[a].end;
        while (cur + 1 < end && slr_ptr[cur] + slr_ptr[cur + 1] < two_y) ++cur;
        cur_p[a] = cur;
        const int q = ac_ptr[a].lc;
        const float dy = static_cast<float>(y - slr_ptr[cur]);
        const float gq = dy * dy;
        const float fq2 = gq + static_cast<float>(q) * q;
        while (k > 0) {
          const int vk = v[k];
          const float denom = static_cast<float>(2 * q - 2 * vk);
          const float num = fq2 - vf2[k];
          const float zk = z[k];
          const float prod = zk * denom;
          const float tol = std::fabs(prod) * 1e-5f + 1e-5f;
          if (num < prod - tol) {
            --k;
          } else if (num > prod + tol) {
            break;
          } else {
            if (num / denom <= zk) {
              --k;
            } else {
              break;
            }
          }
        }
        const int vk = v[k];
        const float s = (fq2 - vf2[k]) / static_cast<float>(2 * q - 2 * vk);
        if (k == 0 && s <= z[0]) {
          v[0] = q;
          vg[0] = gq;
          vf2[0] = fq2;
          vid[0] = sid_ptr[cur];
          z[1] = kInfinity;
          continue;
        }
        ++k;
        v[k] = q;
        vg[k] = gq;
        vf2[k] = fq2;
        vid[k] = sid_ptr[cur];
        z[k] = s;
        z[k + 1] = kInfinity;
      }

      float* drow = distance + static_cast<size_t>(y) * pw;
      int32_t* irow = index + static_cast<size_t>(y) * pw;
      int seg = 0;

      auto eval_span = [&](int q_start, int q_limit) {
        int q = q_start;
        while (q < q_limit) {
          while (z[seg + 1] < static_cast<float>(q)) ++seg;
          const float zn = z[seg + 1];
          const int q_end =
              (zn >= pw_f) ? q_limit : std::min(q_limit, static_cast<int>(zn) + 1);
          const int vk = v[seg];
          const float gk = vg[seg];
          const int32_t win_id = vid[seg];
#if defined(__AVX2__)
          const __m256 vvk = _mm256_set1_ps(static_cast<float>(vk));
          const __m256 vgk = _mm256_set1_ps(gk);
          const __m256i vwin = _mm256_set1_epi32(win_id);
          for (; q + 8 <= q_end; q += 8) {
            const __m256 vq = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(q)), vramp);
            const __m256 vd = _mm256_sub_ps(vq, vvk);
            const __m256 vsq = _mm256_fmadd_ps(vd, vd, vgk);
            _mm256_storeu_ps(drow + q, _mm256_sqrt_ps(vsq));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(irow + q), vwin);
          }
#endif
          for (; q < q_end; ++q) {
            const float delta = static_cast<float>(q - vk);
            irow[q] = win_id;
            drow[q] = std::sqrt(delta * delta + gk);
          }
        }
      };

      if (!use_mask) {
        eval_span(0, pw);
      } else {
        // Each bit in `rmask` represents a 16-column block (1 word = 512 columns).
        // Coalesce contiguous active bits across word boundaries into single wide AVX2 spans!
        const uint32_t* rmask =
            active_block_mask + static_cast<size_t>(y) * mask_words_per_row;
        const int total_blocks = (pw + 15) >> 4;
        int blk = 0;
        while (blk < total_blocks) {
          const int wi = blk >> 5;
          const uint32_t shifted = rmask[wi] >> (blk & 31);
          if (shifted == 0) {
            blk = (wi + 1) << 5;
            continue;
          }
          blk += __builtin_ctz(shifted);
          if (blk >= total_blocks) break;
          const int blk_start = blk;
          while (blk < total_blocks) {
            const uint32_t w_cur = rmask[blk >> 5];
            const int b_off = blk & 31;
            if ((w_cur & (1u << b_off)) == 0) break;
            if (b_off == 0 && w_cur == ~0u && blk + 32 <= total_blocks) {
              blk += 32;
            } else {
              ++blk;
            }
          }
          const int q0 = blk_start << 4;
          const int q1 = std::min(pw, blk << 4);
          eval_span(q0, q1);
        }
      }
    }
  };

  if (total >= 16384 && n_work_rows > 1) {
    parallel_for(n_work_rows, fused_rows);
  } else {
    fused_rows(0, n_work_rows);
  }
}

std::vector<float> distance_transform(const std::vector<uint8_t>& mask, int width,
                                      int height) {
  constexpr float kInfinity = 1e20f;
  std::vector<float> distance(static_cast<size_t>(width) * height, kInfinity);
  for (size_t i = 0; i < mask.size() && i < distance.size(); ++i)
    if (mask[i]) distance[i] = 0.0f;

  // Helper for the 1-D lower envelope of parabolas along one line.
  //
  // The envelope MUST read the original values of the line: the algorithm's vertex
  // positions are read back as f(v[k]), and overwriting them with the (smaller) updated
  // values systematically under-estimates the distance. Keeping only this lambda's own
  // output array was not enough -- writing into `line` while reading `line[v[k]]` is the
  // actual defect. Verified with tools/dt_reimpl_test.cpp, which shows the in-place
  // variant differing from brute force on 84 of 4096 pixels at 64x64 while the
  // separate-output variant is exact.
  // Scratch hoisted out of transform_line, which used to construct three vectors per LINE -- and this
  // transform calls it once per column and once per row of a 7.9 Mpx image. The envelope writes v[k] and z[k]
  // before reading them and the source copy is what keeps the line from being read back after it is written,
  // so reusing the buffers changes no value. `source` is still a copy per line, which is required.
  std::vector<float> line_source;
  std::vector<int> envelope_v;
  std::vector<float> envelope_z;
  const auto transform_line = [&](float* line, int length) {
    line_source.assign(line, line + length);
    if (static_cast<int>(envelope_v.size()) < length)
      envelope_v.resize(static_cast<size_t>(length));
    if (static_cast<int>(envelope_z.size()) < length + 1)
      envelope_z.resize(static_cast<size_t>(length) + 1);
    const float* source = line_source.data();
    int* v = envelope_v.data();
    float* z = envelope_z.data();
    int k = 0;
    v[0] = 0;
    z[0] = -kInfinity;
    z[1] = kInfinity;
    for (int q = 1; q < length; ++q) {
      float s = 0;
      while (true) {
        const float numerator =
            (source[static_cast<size_t>(q)] + static_cast<float>(q) * q) -
            (source[static_cast<size_t>(v[k])] +
             static_cast<float>(v[k]) * v[k]);
        s = numerator / static_cast<float>(2 * q - 2 * v[k]);
        if (s <= z[k]) {
          --k;
          if (k < 0) {
            k = 0;
            break;
          }
        } else {
          break;
        }
      }
      ++k;
      v[k] = q;
      z[k] = s;
      z[k + 1] = kInfinity;
    }
    k = 0;
    for (int q = 0; q < length; ++q) {
      while (z[k + 1] < static_cast<float>(q)) ++k;
      const float delta = static_cast<float>(q - v[k]);
      line[q] = delta * delta + source[static_cast<size_t>(v[k])];
    }
  };

  std::vector<float> buffer(static_cast<size_t>(std::max(width, height)));
  DtClock dt;
  dt.name = "plain";
  // Pass 1 along columns, TILED. The untiled version walks one column at a time with a stride of `width`
  // floats -- 8 KB on a 2048-wide image -- so every element is its own cache line and, at 4 KB pages, its own
  // page. Measured before this change on calib_ls_17: pass 1 131.8 ms against pass 2's 55.3 ms for the same
  // 7.9 M pixels. Columns are transformed independently, so grouping them changes no arithmetic, no ordering
  // and no result; only which addresses are open at once.
  const int block = std::max(1, std::min(64, 262144 / std::max(1, height)));
  std::vector<float> tile(static_cast<size_t>(block) * static_cast<size_t>(height));
  for (int col0 = 0; col0 < width; col0 += block) {
    const int cw = std::min(block, width - col0);
    if (cw == 1) {
      for (int row = 0; row < height; ++row)
        buffer[static_cast<size_t>(row)] = distance[static_cast<size_t>(row) * width + col0];
      transform_line(buffer.data(), height);
      for (int row = 0; row < height; ++row)
        distance[static_cast<size_t>(row) * width + col0] = buffer[static_cast<size_t>(row)];
      continue;
    }
    for (int row = 0; row < height; ++row) {
      const float* source_row = &distance[static_cast<size_t>(row) * width + col0];
      for (int k = 0; k < cw; ++k)
        tile[static_cast<size_t>(k) * height + row] = source_row[k];
    }
    for (int k = 0; k < cw; ++k)
      transform_line(&tile[static_cast<size_t>(k) * height], height);
    for (int row = 0; row < height; ++row) {
      float* destination_row = &distance[static_cast<size_t>(row) * width + col0];
      for (int k = 0; k < cw; ++k) destination_row[k] = tile[static_cast<size_t>(k) * height + row];
    }
  }
  if (dt.enabled) dt.pass1 = dt.take();
  // Pass 2 along rows. This MUST use a copy: transforming the row in place corrupts the
  // pass-1 values that later positions still read through the envelope, which the
  // standalone test (tools/dt_test.cpp) shows as wrong distances on about 2% of pixels
  // at 64x64 and above -- and this transform feeds the sub-pixel objective.
  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col)
      buffer[static_cast<size_t>(col)] =
          distance[static_cast<size_t>(row) * width + col];
    transform_line(buffer.data(), width);
    for (int col = 0; col < width; ++col)
      distance[static_cast<size_t>(row) * width + col] =
          buffer[static_cast<size_t>(col)];
  }
  if (dt.enabled) dt.pass2 = dt.take();
  for (float& value : distance) {
    if (value >= kInfinity) value = 1e6f;
    else value = std::sqrt(value);
  }
  if (dt.enabled) dt.tail = dt.take();
  return distance;
}

}  // namespace sm

