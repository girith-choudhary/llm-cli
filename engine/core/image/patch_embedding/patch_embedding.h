#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "image/image.h"

namespace llm {

// How one model turns an image into patch tokens.
struct PatchConfig {
  int patch = 14;
  int merge = 2;
  int64_t min_pixels = 112 * 112;
  int64_t max_pixels = 6144 * 1568;
  std::array<float, 3> mean = {0.0f, 0.0f, 0.0f};
  std::array<float, 3> std = {1.0f, 1.0f, 1.0f};
};

struct PatchGrid {
  std::vector<float> values;
  int grid_h = 0;
  int grid_w = 0;
};

// Rounds to the patch grid and keeps the pixel count inside the budget.
std::pair<int, int> smart_resize(int height, int width, int factor,
                                int64_t min_pixels, int64_t max_pixels);

// smart_resize + bicubic resize + normalize + patchify in one step.
PatchGrid patch_embedding(const Image &image, const PatchConfig &config);

}  // namespace llm
