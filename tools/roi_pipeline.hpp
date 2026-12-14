// HALCON-example-style ROI pipeline shared by the calibration and probe tools.
// It reproduces: threshold(0..128) -> connected components -> area filter ->
// fill holes -> disk dilation, which is how the shipped shape-matching examples
// build the template domain.

#ifndef SM_TOOLS_ROI_PIPELINE_HPP
#define SM_TOOLS_ROI_PIPELINE_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

#include "../src/image.hpp"

namespace smtools {

inline std::vector<uint8_t> region_pipeline(const sm::GrayImage& image,
                                            uint8_t dark_threshold,
                                            double area_min, double area_max,
                                            double dilation) {
  const int width = image.width, height = image.height;
  const size_t total = static_cast<size_t>(width) * height;
  std::vector<int> label(total, 0);
  std::vector<int> component_area;
  std::vector<int> queue;

  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col) {
      const size_t index = static_cast<size_t>(row) * width + col;
      if (label[index] != 0 || image.data[index] > dark_threshold) continue;
      const int id = static_cast<int>(component_area.size()) + 1;
      int area = 0;
      queue.clear();
      queue.push_back(static_cast<int>(index));
      label[index] = id;
      while (!queue.empty()) {
        const int current = queue.back();
        queue.pop_back();
        ++area;
        const int r = current / width, c = current % width;
        const int dr[4] = {-1, 1, 0, 0};
        const int dc[4] = {0, 0, -1, 1};
        for (int k = 0; k < 4; ++k) {
          const int nr = r + dr[k], nc = c + dc[k];
          if (nr < 0 || nc < 0 || nr >= height || nc >= width) continue;
          const size_t neighbour = static_cast<size_t>(nr) * width + nc;
          if (label[neighbour] != 0 || image.data[neighbour] > dark_threshold)
            continue;
          label[neighbour] = id;
          queue.push_back(static_cast<int>(neighbour));
        }
      }
      component_area.push_back(area);
    }
  }

  std::vector<uint8_t> mask(total, 0);
  for (size_t index = 0; index < label.size(); ++index) {
    const int id = label[index];
    if (id == 0) continue;
    const int area = component_area[static_cast<size_t>(id - 1)];
    if (area >= area_min && area <= area_max) mask[index] = 1;
  }

  std::vector<uint8_t> outside(total, 0);
  std::deque<int> frontier;
  auto seed = [&](size_t index) {
    if (!mask[index] && !outside[index]) {
      outside[index] = 1;
      frontier.push_back(static_cast<int>(index));
    }
  };
  for (int col = 0; col < width; ++col) {
    seed(static_cast<size_t>(0) * width + col);
    seed(static_cast<size_t>(height - 1) * width + col);
  }
  for (int row = 0; row < height; ++row) {
    seed(static_cast<size_t>(row) * width);
    seed(static_cast<size_t>(row) * width + width - 1);
  }
  while (!frontier.empty()) {
    const int current = frontier.front();
    frontier.pop_front();
    const int r = current / width, c = current % width;
    const int dr[4] = {-1, 1, 0, 0};
    const int dc[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
      const int nr = r + dr[k], nc = c + dc[k];
      if (nr < 0 || nc < 0 || nr >= height || nc >= width) continue;
      const size_t neighbour = static_cast<size_t>(nr) * width + nc;
      if (mask[neighbour] || outside[neighbour]) continue;
      outside[neighbour] = 1;
      frontier.push_back(static_cast<int>(neighbour));
    }
  }
  for (size_t index = 0; index < mask.size(); ++index)
    if (!outside[index]) mask[index] = 1;

  if (dilation > 0) {
    const int radius = static_cast<int>(std::ceil(dilation));
    const double radius_squared = dilation * dilation;
    std::vector<int> offsets;
    for (int dr = -radius; dr <= radius; ++dr)
      for (int dc = -radius; dc <= radius; ++dc)
        if (static_cast<double>(dr * dr + dc * dc) <= radius_squared)
          offsets.push_back(dr * width + dc);
    std::vector<uint8_t> dilated(total, 0);
    for (int row = 0; row < height; ++row) {
      for (int col = 0; col < width; ++col) {
        const size_t index = static_cast<size_t>(row) * width + col;
        if (!mask[index]) continue;
        for (const int offset : offsets) {
          const long target = static_cast<long>(index) + offset;
          if (target < 0 || target >= static_cast<long>(total)) continue;
          dilated[static_cast<size_t>(target)] = 1;
        }
      }
    }
    mask.swap(dilated);
  }
  return mask;
}

inline bool read_pgm(const char* path, sm::GrayImage* out) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr) return false;
  char magic[3] = {0};
  if (std::fscanf(file, "%2s", magic) != 1 || std::strcmp(magic, "P5") != 0) {
    std::fclose(file);
    return false;
  }
  int width = 0, height = 0, maxval = 0;
  if (std::fscanf(file, "%d %d %d", &width, &height, &maxval) != 3) {
    std::fclose(file);
    return false;
  }
  std::fgetc(file);  // the single whitespace byte after maxval
  out->width = width;
  out->height = height;
  out->data.assign(static_cast<size_t>(width) * height, 0);
  const size_t read = std::fread(out->data.data(), 1, out->data.size(), file);
  std::fclose(file);
  return read == out->data.size();
}

}  // namespace smtools

#endif  // SM_TOOLS_ROI_PIPELINE_HPP