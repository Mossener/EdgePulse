// Contour linking and unbiased edge localisation.
//
// Non-maximum suppression returns points whose position comes from a parabolic
// fit of the gradient magnitude along the gradient direction. On a curved edge
// that fit is biased toward the centre of curvature, and because the model comes
// from the unrotated template while the scene is a rotated copy, the two biases
// do not cancel: our pose error grows with the model angle (0.04 px at 0 deg but
// 0.35 px at 30 deg) while HALCON stays under 0.02 px.
//
// HALCON represents its model as linked contours (3 contours for green-dot), so
// the same structure is built here: points are linked into polylines by
// proximity plus direction agreement, then each point is re-positioned onto a
// line fitted through its neighbours and its normal is re-derived from that
// line, which cancels the per-point bias.

#ifndef SM_CONTOUR_HPP
#define SM_CONTOUR_HPP

#include <vector>

#include "image.hpp"

namespace sm {

struct ContourPoint {
  float row = 0;
  float col = 0;
  float nx = 0;  ///< unit normal, oriented like the gradient
  float ny = 0;
  float magnitude = 0;
};

struct Contour {
  std::vector<ContourPoint> points;
};

/// Links edge points into polylines and re-localises each point on its contour.
/// `points` should be the output of extract_edges. Points that cannot be linked
/// (isolated or direction-inconsistent) are returned as single-point contours
/// with their original position and direction.
std::vector<Contour> link_and_refine_contours(const std::vector<EdgePoint>& points,
                                              int width, int height,
                                              int fit_window = 4);

}  // namespace sm

#endif  // SM_CONTOUR_HPP