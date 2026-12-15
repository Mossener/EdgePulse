#include "contour.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace sm {
namespace {

constexpr double kLinkRadius = 1.75;   ///< max gap between consecutive points
constexpr double kDirectionAgreement = 0.75;
constexpr double kMaxTurnCos = 0.5;    ///< reject a step that reverses direction

struct Grid {
  double cell = 2.0;
  int width = 0;
  int height = 0;
  int width_cells = 0;
  int height_cells = 0;
  std::vector<int> head;
  std::vector<int> next;

  Grid(int w, int h, size_t n_pts) : width(w), height(h) {
    const int cols = static_cast<int>(w / cell) + 2;
    const int rows = static_cast<int>(h / cell) + 2;
    width_cells = cols;
    height_cells = rows;
    head.assign(static_cast<size_t>(cols) * rows, -1);
    next.assign(n_pts, -1);
  }

  void add(int index, float row, float col) {
    const int cx = clamp_cell(static_cast<int>(col / cell), width_cells);
    const int cy = clamp_cell(static_cast<int>(row / cell), height_cells);
    const size_t bucket = static_cast<size_t>(cy) * width_cells + cx;
    next[static_cast<size_t>(index)] = head[bucket];
    head[bucket] = index;
  }

  static int clamp_cell(int value, int limit) {
    if (value < 0) return 0;
    if (value >= limit) return limit - 1;
    return value;
  }
};

/// Total-least-squares line through the window, returned as a direction.
void fit_line(const std::vector<ContourPoint>& window, double* direction_row,
              double* direction_col) {
  double mean_row = 0, mean_col = 0;
  for (const ContourPoint& point : window) {
    mean_row += point.row;
    mean_col += point.col;
  }
  mean_row /= static_cast<double>(window.size());
  mean_col /= static_cast<double>(window.size());
  double srr = 0, scc = 0, src = 0;
  for (const ContourPoint& point : window) {
    const double dr = point.row - mean_row;
    const double dc = point.col - mean_col;
    srr += dr * dr;
    scc += dc * dc;
    src += dr * dc;
  }
  // Principal direction of the 2x2 covariance matrix.
  const double trace = srr + scc;
  const double delta = std::sqrt((srr - scc) * (srr - scc) + 4.0 * src * src);
  const double lambda = 0.5 * (trace + delta);
  double vr = src;
  double vc = lambda - srr;
  if (std::fabs(vr) + std::fabs(vc) < 1e-12) {
    vr = 1.0;
    vc = 0.0;
  }
  const double norm = std::sqrt(vr * vr + vc * vc);
  *direction_row = vr / norm;
  *direction_col = vc / norm;
}

}  // namespace

std::vector<Contour> link_and_refine_contours(const std::vector<EdgePoint>& points,
                                              int width, int height,
                                              int fit_window) {
  std::vector<Contour> contours;
  if (points.empty()) return contours;

  const size_t count = points.size();
  Grid grid(width, height, count);
  for (size_t i = 0; i < count; ++i)
    grid.add(static_cast<int>(i), points[i].row, points[i].col);

  std::vector<uint8_t> visited(count, 0);
  // Walk from the strongest points so contours start on reliable edges.
  std::vector<int> order(count);
  for (size_t i = 0; i < count; ++i) order[i] = static_cast<int>(i);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return points[static_cast<size_t>(a)].mag > points[static_cast<size_t>(b)].mag;
  });

  const double link_radius_squared = kLinkRadius * kLinkRadius;
  auto extend_chain = [&](int start_idx, float init_sr, float init_sc,
                          bool has_init_step, std::vector<ContourPoint>& out) {
    int current = start_idx;
    float previous_row = points[static_cast<size_t>(start_idx)].row;
    float previous_col = points[static_cast<size_t>(start_idx)].col;
    float step_row = init_sr;
    float step_col = init_sc;
    bool have_step = has_init_step;
    while (true) {
      const EdgePoint& edge = points[static_cast<size_t>(current)];
      const int cx = Grid::clamp_cell(static_cast<int>(edge.col / grid.cell),
                                      grid.width_cells);
      const int cy = Grid::clamp_cell(static_cast<int>(edge.row / grid.cell),
                                      grid.height_cells);
      int best = -1;
      double best_cost = 1e18;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const int gx = cx + dx, gy = cy + dy;
          if (gx < 0 || gy < 0 || gx >= grid.width_cells ||
              gy >= grid.height_cells)
            continue;
          for (int candidate =
                   grid.head[static_cast<size_t>(gy) * grid.width_cells + gx];
               candidate >= 0;
               candidate = grid.next[static_cast<size_t>(candidate)]) {
            if (visited[static_cast<size_t>(candidate)]) continue;
            const EdgePoint& other = points[static_cast<size_t>(candidate)];
            const double dr = other.row - edge.row;
            const double dc = other.col - edge.col;
            const double distance = dr * dr + dc * dc;
            if (distance >= link_radius_squared || distance <= 1e-9) continue;
            const double dir_dot = edge.nx * other.nx + edge.ny * other.ny;
            if (dir_dot < kDirectionAgreement) continue;
            const double length = std::sqrt(distance);
            const double unit_row = dr / length;
            const double unit_col = dc / length;
            if (have_step &&
                unit_row * step_row + unit_col * step_col < kMaxTurnCos)
              continue;
            // Steger/Canny-style combined cost: prefer close points with
            // aligned normal and tangent continuity.
            const double cost =
                length + 0.6 * (1.0 - dir_dot) +
                (have_step ? 0.4 * (1.0 - (unit_row * step_row + unit_col * step_col)) : 0.0);
            if (cost < best_cost) {
              best_cost = cost;
              best = candidate;
            }
          }
        }
      }
      if (best < 0) break;
      visited[static_cast<size_t>(best)] = 1;
      const EdgePoint& next = points[static_cast<size_t>(best)];
      ContourPoint pt;
      pt.row = next.row;
      pt.col = next.col;
      pt.nx = next.nx;
      pt.ny = next.ny;
      pt.magnitude = next.mag;
      out.push_back(pt);
      const double dr = next.row - previous_row;
      const double dc = next.col - previous_col;
      const double length = std::sqrt(dr * dr + dc * dc);
      if (length > 1e-9) {
        step_row = static_cast<float>(dr / length);
        step_col = static_cast<float>(dc / length);
        have_step = true;
      }
      previous_row = next.row;
      previous_col = next.col;
      current = best;
    }
  };

  for (const int start : order) {
    if (visited[static_cast<size_t>(start)]) continue;
    visited[static_cast<size_t>(start)] = 1;
    const EdgePoint& seed = points[static_cast<size_t>(start)];
    ContourPoint seed_pt{seed.row, seed.col, seed.nx, seed.ny, seed.mag};

    // Bidirectional Steger-style tracing from the strongest seed:
    // trace forward along tangent, then backward along opposite tangent.
    std::vector<ContourPoint> fwd;
    extend_chain(start, 0.0f, 0.0f, false, fwd);

    std::vector<ContourPoint> bwd;
    if (!fwd.empty()) {
      const double dr = fwd[0].row - seed.row;
      const double dc = fwd[0].col - seed.col;
      const double len = std::sqrt(dr * dr + dc * dc);
      if (len > 1e-9) {
        extend_chain(start, static_cast<float>(-dr / len),
                     static_cast<float>(-dc / len), true, bwd);
      }
    }

    Contour contour;
    contour.points.reserve(bwd.size() + 1 + fwd.size());
    for (auto it = bwd.rbegin(); it != bwd.rend(); ++it)
      contour.points.push_back(*it);
    contour.points.push_back(seed_pt);
    contour.points.insert(contour.points.end(), fwd.begin(), fwd.end());

    // Re-localise: fit a line over a sliding window and move each point onto it,
    // re-deriving the normal from the line.
    if (fit_window > 0 && contour.points.size() >= static_cast<size_t>(2 * fit_window + 1)) {
      const std::vector<ContourPoint> original = contour.points;
      const int n = static_cast<int>(original.size());
      for (int i = 0; i < n; ++i) {
        const int from = std::max(0, i - fit_window);
        const int to = std::min(n - 1, i + fit_window);
        std::vector<ContourPoint> window(original.begin() + from,
                                        original.begin() + to + 1);
        double direction_row = 0, direction_col = 0;
        fit_line(window, &direction_row, &direction_col);
        // Normal is perpendicular to the tangent, oriented like the original.
        double nx = -direction_col;
        double ny = direction_row;
        const double norm = std::sqrt(nx * nx + ny * ny);
        if (norm > 1e-12) {
          nx /= norm;
          ny /= norm;
        }
        if (nx * original[static_cast<size_t>(i)].nx +
                ny * original[static_cast<size_t>(i)].ny <
            0) {
          nx = -nx;
          ny = -ny;
        }
        // Project the point onto the line through the window's centroid.
        double mean_row = 0, mean_col = 0;
        for (const ContourPoint& point : window) {
          mean_row += point.row;
          mean_col += point.col;
        }
        mean_row /= static_cast<double>(window.size());
        mean_col /= static_cast<double>(window.size());
        const double dr = original[static_cast<size_t>(i)].row - mean_row;
        const double dc = original[static_cast<size_t>(i)].col - mean_col;
        const double along = dr * direction_row + dc * direction_col;
        contour.points[static_cast<size_t>(i)].row =
            static_cast<float>(mean_row + along * direction_row);
        contour.points[static_cast<size_t>(i)].col =
            static_cast<float>(mean_col + along * direction_col);
        contour.points[static_cast<size_t>(i)].nx = static_cast<float>(nx);
        contour.points[static_cast<size_t>(i)].ny = static_cast<float>(ny);
      }
    }
    contours.push_back(std::move(contour));
  }
  return contours;
}

}  // namespace sm