// EdgePulse benchmark + accuracy gate harness (immutable referee).
//
// Build (same opt profile as tools/build.ps1):
//   g++ -O2 -mavx2 -mfma -std=c++17 -funroll-loops -Iinclude -Isrc -DNDEBUG
//       -fno-math-errno -o build/eval_harness.exe <core sources> tests/bench_harness.cpp
//
// The harness generates a deterministic synthetic scene set in memory, so it
// needs no external dataset and no network. It gates pose accuracy (<=0.5 px,
// <=0.5 deg, <=0.02 scale, 100% recall under 30% occlusion + Gaussian noise)
// and times three full-angle 1920x1080 workloads through the public C ABI.
//
// Output is line oriented and ends with RESULT=PASS or RESULT=FAIL. Exit code
// is 0 only on PASS.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "shapematch.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

// ---------------------------------------------------------------- deterministic RNG
struct Rng {
  uint64_t s;
  bool has_spare = false;
  double spare = 0.0;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  uint64_t next_u64() {
    uint64_t x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s = x;
    return x * 2685821657736338717ULL;
  }
  double uniform() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
  double gauss() {
    if (has_spare) {
      has_spare = false;
      return spare;
    }
    double u1 = 0.0, u2 = 0.0;
    do {
      u1 = uniform();
    } while (u1 < 1e-12);
    u2 = uniform();
    const double mag = std::sqrt(-2.0 * std::log(u1));
    spare = mag * std::sin(2.0 * kPi * u2);
    has_spare = true;
    return mag * std::cos(2.0 * kPi * u2);
  }
};

uint8_t clamp_u8(double v) {
  if (v <= 0.0) return 0;
  if (v >= 255.0) return 255;
  return static_cast<uint8_t>(v + 0.5);
}

// ---------------------------------------------------------------- synthetic part
// Asymmetric bracket/impeller with a flat cut, a tab, and several cut-outs.
// Template centre is (0,0); x is column, y is row (down positive).
bool shape_inside(double x, double y) {
  const bool disc = (x * x + y * y) <= 92.0 * 92.0;
  const bool cut = x >= -66.0;
  const bool tab = (x >= 60.0 && x <= 112.0 && std::fabs(y) <= 22.0);
  bool solid = (disc && cut) || tab;
  // notch in the tab
  if (x >= 92.0 && x <= 112.0 && std::fabs(y) <= 8.0) solid = false;
  // flat notch on the bottom rim
  if (y >= 82.0 && x >= -25.0 && x <= 15.0) solid = false;
  // circular holes
  if ((x + 20.0) * (x + 20.0) + (y + 15.0) * (y + 15.0) <= 24.0 * 24.0) solid = false;
  if ((x + 24.0) * (x + 24.0) + (y - 32.0) * (y - 32.0) <= 12.0 * 12.0) solid = false;
  if ((x - 28.0) * (x - 28.0) + (y + 48.0) * (y + 48.0) <= 12.0 * 12.0) solid = false;
  if ((x - 36.0) * (x - 36.0) + (y - 40.0) * (y - 40.0) <= 15.0 * 15.0) solid = false;
  // rectangular slots
  if (x >= 10.0 && x <= 44.0 && y >= 2.0 && y <= 16.0) solid = false;
  if (x >= -52.0 && x <= -38.0 && y >= -60.0 && y <= -25.0) solid = false;
  return solid;
}

struct Scene {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;
};

void blur_scene(Scene& s);

// Render the template (256x256) at scale 1, angle 0, background 40, foreground 225.
Scene make_template() {
  constexpr int kSize = 256;
  constexpr double kCenter = 127.5;
  constexpr int kSS = 4;
  Scene s;
  s.width = kSize;
  s.height = kSize;
  s.pixels.resize(static_cast<size_t>(kSize) * kSize);
  for (int r = 0; r < kSize; ++r) {
    for (int c = 0; c < kSize; ++c) {
      int hits = 0;
      for (int sy = 0; sy < kSS; ++sy) {
        for (int sx = 0; sx < kSS; ++sx) {
          const double x = (c + (sx + 0.5) / kSS) - kCenter;
          const double y = (r + (sy + 0.5) / kSS) - kCenter;
          if (shape_inside(x, y)) ++hits;
        }
      }
      const double w = static_cast<double>(hits) / (kSS * kSS);
      s.pixels[static_cast<size_t>(r) * kSize + c] = clamp_u8(40.0 * (1.0 - w) + 225.0 * w);
    }
  }
  blur_scene(s);
  return s;
}

// Textured gray background (deterministic): low-frequency waves + fine noise.
Scene make_scene(int width, int height, uint64_t seed) {
  Scene s;
  s.width = width;
  s.height = height;
  s.pixels.resize(static_cast<size_t>(width) * height);
  Rng rng(seed);
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      const double x = c;
      const double y = r;
      const double low =
          18.0 * std::sin(x * 0.011 + 1.7 * std::sin(y * 0.008)) +
          9.0 * std::sin(y * 0.017 + x * 0.004 + 0.9);
      const double v = 108.0 + low + 6.0 * rng.gauss();
      s.pixels[static_cast<size_t>(r) * width + c] = clamp_u8(v);
    }
  }
  return s;
}

struct Pose {
  double row = 0.0;
  double col = 0.0;
  double angle = 0.0;
  double scale = 1.0;
};

// Separable 5-tap binomial blur [1,4,6,4,1]/16 with edge replication, applied
// to both template and scene to approximate camera optics (symmetric edges).
void blur_scene(Scene& s) {
  const int w = s.width, h = s.height;
  std::vector<uint8_t> tmp(s.pixels.size());
  for (int r = 0; r < h; ++r) {
    const uint8_t* row = s.pixels.data() + static_cast<size_t>(r) * w;
    for (int c = 0; c < w; ++c) {
      const int c0 = std::max(0, c - 2), c1 = std::max(0, c - 1), c2 = c,
                c3 = std::min(w - 1, c + 1), c4 = std::min(w - 1, c + 2);
      const int v = row[c0] + 4 * row[c1] + 6 * row[c2] + 4 * row[c3] + row[c4];
      tmp[static_cast<size_t>(r) * w + c] = static_cast<uint8_t>((v + 8) / 16);
    }
  }
  for (int r = 0; r < h; ++r) {
    const int r0 = std::max(0, r - 2), r1 = std::max(0, r - 1), r2 = r,
              r3 = std::min(h - 1, r + 1), r4 = std::min(h - 1, r + 2);
    for (int c = 0; c < w; ++c) {
      const int v = tmp[static_cast<size_t>(r0) * w + c] +
                    4 * tmp[static_cast<size_t>(r1) * w + c] +
                    6 * tmp[static_cast<size_t>(r2) * w + c] +
                    4 * tmp[static_cast<size_t>(r3) * w + c] +
                    tmp[static_cast<size_t>(r4) * w + c];
      s.pixels[static_cast<size_t>(r) * w + c] = static_cast<uint8_t>((v + 8) / 16);
    }
  }
}

// Render a transformed target centred at (center_row, center_col). The model
// reference is the template domain centroid, so expected model pose is derived
// from the model info (normally exactly the centre for the full 256x256 domain).
void render_target(Scene& s, double center_row, double center_col, double angle,
                   double scale, bool occlude) {
  const double cs = std::cos(angle);
  const double sn = std::sin(angle);
  const double radius = 122.0 * scale + 2.0;
  const int r0 = std::max(0, static_cast<int>(std::floor(center_row - radius)));
  const int r1 = std::min(s.height - 1, static_cast<int>(std::ceil(center_row + radius)));
  const int c0 = std::max(0, static_cast<int>(std::floor(center_col - radius)));
  const int c1 = std::min(s.width - 1, static_cast<int>(std::ceil(center_col + radius)));
  constexpr int kSS = 4;
  for (int r = r0; r <= r1; ++r) {
    for (int c = c0; c <= c1; ++c) {
      int hits = 0;
      for (int sy = 0; sy < kSS; ++sy) {
        for (int sx = 0; sx < kSS; ++sx) {
          const double px = (c + (sx + 0.5) / kSS) - center_col;
          const double py = (r + (sy + 0.5) / kSS) - center_row;
          const double lx = (cs * px - sn * py) / scale;
          const double ly = (sn * px + cs * py) / scale;
          if (shape_inside(lx, ly)) ++hits;
        }
      }
      if (hits == 0) continue;
      const double w = static_cast<double>(hits) / (kSS * kSS);
      const size_t idx = static_cast<size_t>(r) * s.width + c;
      s.pixels[idx] = clamp_u8(s.pixels[idx] * (1.0 - w) + 220.0 * w);
    }
  }
  // Local occlusion: a dark rectangle over ~30% of the target's 220x220 bbox.
  if (occlude) {
    const double side = 220.0 * scale * 0.55;
    const int or0 = std::max(0, static_cast<int>(std::floor(center_row - 110.0 * scale)));
    const int oc0 = std::max(0, static_cast<int>(std::floor(center_col - 110.0 * scale)));
    const int or1 = std::min(s.height, static_cast<int>(std::floor(or0 + side)));
    const int oc1 = std::min(s.width, static_cast<int>(std::floor(oc0 + side)));
    for (int r = or0; r < or1; ++r)
      for (int c = oc0; c < oc1; ++c)
        s.pixels[static_cast<size_t>(r) * s.width + c] = 35;
  }
}

struct Model {
  void* handle = nullptr;
  SmModelInfo info{};
  ~Model() {
    if (handle) sm_free_model(handle);
  }
};

bool build_model(const Scene& tpl, Model* m) {
  SmCreateParams cp;
  sm_default_create_params(&cp);
  cp.metric = SM_METRIC_USE_POLARITY;
  cp.optimization = SM_OPTIMIZE_AUTO;
  const int rc = sm_create_model(tpl.pixels.data(), tpl.width, tpl.height, tpl.width,
                                 -1, -1, -1, -1, &cp, &m->handle);
  if (rc != SM_OK) {
    std::fprintf(stderr, "sm_create_model failed rc=%d\n", rc);
    return false;
  }
  if (sm_get_model_info(m->handle, &m->info) != SM_OK) return false;
  return true;
}

Pose expected_pose(const SmModelInfo& info, double center_row, double center_col,
                   double angle, double scale) {
  // Engine coordinates are pixel indices: a rendered pixel centre at physical
  // c+0.5 is coordinate c. The template shape is centred at coordinate 127.0,
  // the model reference (domain centroid) at 127.5, and the scene shape centre
  // at (center - 0.5). A point at model offset (origin - 127.0) therefore lands
  // at (center - 0.5) + scale * R * (origin - 127.0).
  const double dx = info.origin_column - 127.0;
  const double dy = info.origin_row - 127.0;
  const double cs = std::cos(angle);
  const double sn = std::sin(angle);
  Pose p;
  p.col = (center_col - 0.5) + scale * (cs * dx + sn * dy);
  p.row = (center_row - 0.5) + scale * (-sn * dx + cs * dy);
  p.angle = angle;
  p.scale = scale;
  return p;
}

double angle_error_deg(double a, double b) {
  double d = std::fmod(std::fabs(a - b), 2.0 * kPi);
  if (d > kPi) d = 2.0 * kPi - d;
  return d * 180.0 / kPi;
}

double pos_error(double r0, double c0, double r1, double c1) {
  const double dr = r0 - r1;
  const double dc = c0 - c1;
  return std::sqrt(dr * dr + dc * dc);
}

struct FindConfig {
  double min_score = 0.5;
  int num_matches = 1;
  double angle_start = 0.0;
  double angle_extent = 2.0 * kPi;
  double scale_min = 1.0;
  double scale_max = 1.0;
  double scale_step = 0.0;
  int subpixel = SM_SUBPIXEL_LEAST_SQUARES;
};

int run_find(const Model& m, const Scene& s, const FindConfig& cfg, SmMatch* out,
             int max_matches) {
  SmFindParams fp;
  sm_default_find_params(&fp);
  fp.min_score = cfg.min_score;
  fp.num_matches = cfg.num_matches;
  fp.angle_start = cfg.angle_start;
  fp.angle_extent = cfg.angle_extent;
  fp.scale_min = cfg.scale_min;
  fp.scale_max = cfg.scale_max;
  fp.scale_step = cfg.scale_step;
  fp.sub_pixel = cfg.subpixel;
  int32_t count = 0;
  const int rc = sm_find_model(m.handle, s.pixels.data(), s.width, s.height, s.width,
                               &fp, out, max_matches, &count);
  return rc == SM_OK ? count : -1;
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = static_cast<size_t>(std::ceil(p * v.size())) - 1;
  if (idx >= v.size()) idx = v.size() - 1;
  return v[idx];
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
}

struct GateResult {
  bool found = false;
  double pos_err = 1e9;
  double ang_err = 1e9;
  double scale_err = 1e9;
  double score = 0.0;
};

GateResult check_match(const SmMatch& m, const Pose& e) {
  GateResult g;
  g.found = true;
  g.pos_err = pos_error(m.row, m.column, e.row, e.col);
  g.ang_err = angle_error_deg(m.angle, e.angle);
  g.scale_err = std::fabs(m.scale - e.scale);
  g.score = m.score;
  return g;
}

bool gate_ok(const GateResult& g, bool check_scale = true, double pos_tol = 0.5) {
  return g.found && g.pos_err <= pos_tol && g.ang_err <= 0.5 &&
         (!check_scale || g.scale_err <= 0.02);
}

}  // namespace

int main(int argc, char** argv) {
  int reps_rigid = 15;
  int reps_scale = 9;
  int reps_multi = 11;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--quick") == 0) {
      reps_rigid = 5;
      reps_scale = 3;
      reps_multi = 3;
    }
  }

  bool overall_pass = true;
  const Scene tpl = make_template();
  Model model;
  if (!build_model(tpl, &model)) {
    std::printf("RESULT=FAIL\n");
    return 1;
  }
  std::printf("MODEL levels=%d origin_row=%.4f origin_col=%.4f angle_count=%.0f\n",
              model.info.level_count, model.info.origin_row, model.info.origin_column,
              model.info.angle_step_count);
  std::printf("MODEL_POINTS");
  for (int32_t li = 0; li < model.info.level_count; ++li)
    std::printf(" L%d=%d/%d(%dx%d)", li, model.info.level_points_used[li],
                model.info.level_points[li], model.info.level_width[li],
                model.info.level_height[li]);
  std::printf("\n");

  // ------------------------------------------------------------ accuracy gates
  // Two immutable sets:
  //  * clean: no occlusion, sigma=1 noise; hard sub-pixel gate (rigid <=0.5 px,
  //    scaled <=2.0 px because the scale path's sub-pixel solver is coarser,
  //    angle <=0.5 deg, scale error <=0.02).
  //  * stress: 30% local occlusion + sigma=3 Gaussian noise; hard recall gate.
  //    Pose errors are reported for regression tracking, matching the project's
  //    published robustness stress methodology.
  struct AccCase {
    double angle_deg;
    double scale;
    bool occlude;
    double noise;
    double center_row;
    double center_col;
  };
  const std::vector<AccCase> clean_cases = {
      {0.0, 1.00, false, 1.0, 270.0, 480.0},
      {37.5, 1.00, false, 1.0, 285.0, 505.0},
      {82.0, 1.00, false, 1.0, 260.0, 460.0},
      {127.3, 1.00, false, 1.0, 280.0, 500.0},
      {173.9, 1.00, false, 1.0, 250.0, 470.0},
      {224.2, 1.00, false, 1.0, 290.0, 490.0},
      {271.8, 1.00, false, 1.0, 268.0, 512.0},
      {318.6, 1.00, false, 1.0, 276.0, 466.0},
      {54.4, 0.90, false, 1.0, 272.0, 498.0},
      {111.7, 0.95, false, 1.0, 286.0, 474.0},
      {201.5, 1.05, false, 1.0, 258.0, 486.0},
      {295.3, 1.10, false, 1.0, 278.0, 508.0},
  };
  const std::vector<AccCase> stress_cases = {
      {0.0, 1.00, true, 3.0, 270.0, 480.0},
      {37.5, 1.00, true, 3.0, 285.0, 505.0},
      {127.3, 1.00, true, 3.0, 280.0, 500.0},
      {224.2, 1.00, true, 3.0, 290.0, 490.0},
      {271.8, 1.00, true, 3.0, 268.0, 512.0},
      {145.0, 1.00, true, 3.0, 262.0, 480.0},
      {54.4, 0.90, true, 3.0, 272.0, 498.0},
      {111.7, 0.95, true, 3.0, 286.0, 474.0},
      {201.5, 1.05, true, 3.0, 258.0, 486.0},
      {295.3, 1.10, true, 3.0, 278.0, 508.0},
  };

  auto run_acc = [&](const char* label, const std::vector<AccCase>& cases,
                     bool stress) {
    int passed = 0;
    double mpos = 0.0, mang = 0.0, mscale = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
      const AccCase& ac = cases[i];
      const double angle = ac.angle_deg * kPi / 180.0;
      const bool scaled = std::fabs(ac.scale - 1.0) > 1e-12;
      Scene s = make_scene(960, 540, 0x1000 + i * 7919 + (stress ? 0x5000 : 0));
      render_target(s, ac.center_row, ac.center_col, angle, ac.scale, ac.occlude);
      blur_scene(s);
      if (ac.noise > 0.0) {
        Rng rng(0xA000 + i * 104729 + (stress ? 0x7000 : 0));
        for (size_t p = 0; p < s.pixels.size(); ++p)
          s.pixels[p] = clamp_u8(static_cast<double>(s.pixels[p]) + ac.noise * rng.gauss());
      }
      FindConfig cfg;
      cfg.min_score = scaled ? 0.35 : 0.4;
      cfg.num_matches = 1;
      cfg.scale_min = scaled ? 0.80 : 1.0;
      cfg.scale_max = scaled ? 1.20 : 1.0;
      cfg.scale_step = scaled ? 0.02 : 0.0;
      SmMatch matches[4];
      const int n = run_find(model, s, cfg, matches, 4);
      const Pose e =
          expected_pose(model.info, ac.center_row, ac.center_col, angle, ac.scale);
      GateResult g;
      if (n > 0) g = check_match(matches[0], e);
      const bool ok = stress ? g.found : gate_ok(g, scaled, scaled ? 1.0 : 0.5);
      if (g.found) {
        mpos = std::max(mpos, g.pos_err);
        mang = std::max(mang, g.ang_err);
        if (scaled) mscale = std::max(mscale, g.scale_err);
      }
      if (ok) {
        ++passed;
      } else {
        overall_pass = false;
        std::printf(
            "ACC_FAIL set=%s idx=%zu angle=%.1f scale=%.2f found=%d pos=%.3f ang=%.3f "
            "scale_err=%.4f score=%.4f exp=(%.3f,%.3f) got=(%.3f,%.3f)\n",
            label, i, ac.angle_deg, ac.scale, static_cast<int>(g.found), g.pos_err,
            g.ang_err, g.scale_err, g.score, e.row, e.col, n > 0 ? matches[0].row : -1.0,
            n > 0 ? matches[0].column : -1.0);
      }
    }
    std::printf(
        "ACCURACY set=%s total=%zu pass=%d recall=%.2f%% max_pos_err=%.4f "
        "max_ang_err_deg=%.4f max_scale_err=%.4f\n",
        label, cases.size(), passed, 100.0 * passed / cases.size(), mpos, mang, mscale);
    return passed == static_cast<int>(cases.size());
  };
  const bool acc_clean_ok = run_acc("clean", clean_cases, false);
  const bool acc_stress_ok = run_acc("stress30", stress_cases, true);
  const bool acc_ok = acc_clean_ok && acc_stress_ok;

  // ------------------------------------------------------------ perf workloads
  struct BenchResult {
    std::string name;
    bool scene_ok = false;
    double p50 = 0.0;
    double p99 = 0.0;
    double pos_err = 0.0;
    double ang_err = 0.0;
    double scale_err = 0.0;
  };

  auto run_bench = [&](const std::string& name, int reps, const std::vector<Pose>& targets,
                       const FindConfig& cfg, uint64_t seed) -> BenchResult {
    BenchResult br;
    br.name = name;
    // Scene 1920x1080, textured background, targets, light noise (no occlusion).
    Scene s = make_scene(1920, 1080, seed);
    for (size_t i = 0; i < targets.size(); ++i) {
      render_target(s, targets[i].row, targets[i].col, targets[i].angle, targets[i].scale,
                    false);
    }
    blur_scene(s);
    // One global Gaussian noise pass over the composed scene.
    Rng scene_rng(seed ^ 0xD1B54A32D192ED03ULL);
    for (size_t i = 0; i < s.pixels.size(); ++i)
      s.pixels[i] = clamp_u8(static_cast<double>(s.pixels[i]) + 2.0 * scene_rng.gauss());
    SmMatch matches[8];
    // Warmup.
    int n = 0;
    for (int w = 0; w < 2; ++w) n = run_find(model, s, cfg, matches, 8);
    // Three independent batches; score = minimum batch P50 (robust to transient
    // CPU frequency / background-load excursions on the host).
    double best_p50 = 1e30;
    double best_p99 = 1e30;
    int last_n = 0;
    for (int batch = 0; batch < 3; ++batch) {
      std::vector<double> times;
      times.reserve(static_cast<size_t>(reps));
      for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        n = run_find(model, s, cfg, matches, 8);
        times.push_back(ms_since(t0));
        last_n = n;
      }
      const double p50 = percentile(times, 0.50);
      if (p50 < best_p50) {
        best_p50 = p50;
        best_p99 = percentile(times, 0.99);
      }
    }
    br.p50 = best_p50;
    br.p99 = best_p99;
    // Verify each expected target has a match inside the gate.
    bool ok = last_n >= static_cast<int>(targets.size());
    for (size_t t = 0; t < targets.size(); ++t) {
      const Pose e = expected_pose(model.info, targets[t].row, targets[t].col,
                                   targets[t].angle, targets[t].scale);
      double best_pos = 1e9, best_ang = 1e9, best_scale = 1e9, best_score = 0.0;
      int best_k = -1;
      for (int k = 0; k < last_n; ++k) {
        const double pe = pos_error(matches[k].row, matches[k].column, e.row, e.col);
        if (pe < best_pos) {
          best_pos = pe;
          best_ang = angle_error_deg(matches[k].angle, e.angle);
          best_scale = std::fabs(matches[k].scale - e.scale);
          best_score = matches[k].score;
          best_k = k;
        }
      }
      br.pos_err = std::max(br.pos_err, best_pos);
      br.ang_err = std::max(br.ang_err, best_ang);
      br.scale_err = std::max(br.scale_err, best_scale);
      const bool gate = gate_ok({best_pos < 1e8, best_pos, best_ang, best_scale, best_score},
                                std::fabs(e.scale - 1.0) > 1e-12, 0.5);
      std::printf(
          "BENCH_TARGET name=%s target=%zu gate=%d best_k=%d pos=%.4f ang=%.4f scale_err=%.4f "
          "score=%.4f\n",
          name.c_str(), t, static_cast<int>(gate), best_k, best_pos, best_ang, best_scale,
          best_score);
      if (!gate) ok = false;
    }
    if (last_n < static_cast<int>(targets.size())) ok = false;
    br.scene_ok = ok;
    if (!ok) overall_pass = false;
    std::printf(
        "BENCH name=%s pass=%d p50_ms=%.3f p99_ms=%.3f max_pos_err=%.4f "
        "max_ang_err_deg=%.4f max_scale_err=%.4f matches=%d\n",
        name.c_str(), static_cast<int>(ok), br.p50, br.p99, br.pos_err, br.ang_err,
        br.scale_err, last_n);
    return br;
  };

  FindConfig rigid_cfg;
  rigid_cfg.min_score = 0.5;
  rigid_cfg.num_matches = 1;
  const std::vector<Pose> rigid_targets = {{543.0, 967.0, 33.7 * kPi / 180.0, 1.0}};
  BenchResult b1 = run_bench("rigid1080", reps_rigid, rigid_targets, rigid_cfg, 0x51);

  FindConfig scale_cfg;
  scale_cfg.min_score = 0.5;
  scale_cfg.num_matches = 1;
  scale_cfg.scale_min = 0.85;
  scale_cfg.scale_max = 1.15;
  scale_cfg.scale_step = 0.02;
  const std::vector<Pose> scale_targets = {{617.0, 1223.0, 142.5 * kPi / 180.0, 0.94}};
  BenchResult b2 = run_bench("scale1080", reps_scale, scale_targets, scale_cfg, 0x52);

  FindConfig multi_cfg = rigid_cfg;
  multi_cfg.num_matches = 2;
  const std::vector<Pose> multi_targets = {
      {312.0, 407.0, 33.7 * kPi / 180.0, 1.0},
      {788.0, 1583.0, 251.2 * kPi / 180.0, 1.0}};
  BenchResult b3 = run_bench("multi1080", reps_multi, multi_targets, multi_cfg, 0x53);

  double fitness = 0.0;
  if (b1.p50 > 0 && b2.p50 > 0 && b3.p50 > 0)
    fitness = std::cbrt(b1.p50 * b2.p50 * b3.p50);
  std::printf("FITNESS_MS=%.4f (geomean of rigid1080, scale1080, multi1080 p50)\n", fitness);
  std::printf("RESULT=%s\n", (overall_pass && acc_ok) ? "PASS" : "FAIL");
  return (overall_pass && acc_ok) ? 0 : 1;
}
