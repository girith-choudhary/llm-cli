#include "patch_embedding.h"

#include <algorithm>
#include <cmath>

namespace llm {

std::pair<int, int> smart_resize(int height, int width, int factor,
                                int64_t min_pixels, int64_t max_pixels) {
  int h = std::max(factor, static_cast<int>(std::lround(
                              static_cast<double>(height) / factor)) *
                              factor);
  int w = std::max(factor, static_cast<int>(std::lround(
                              static_cast<double>(width) / factor)) *
                              factor);
  if (static_cast<int64_t>(h) * w > max_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(height) * width / max_pixels);
    h = std::max(factor,
                 static_cast<int>(std::floor(height / beta / factor)) * factor);
    w = std::max(factor,
                 static_cast<int>(std::floor(width / beta / factor)) * factor);
  } else if (static_cast<int64_t>(h) * w < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * width));
    h = static_cast<int>(std::ceil(height * beta / factor)) * factor;
    w = static_cast<int>(std::ceil(width * beta / factor)) * factor;
  }
  return {h, w};
}

PatchGrid patch_embedding(const Image &image, const PatchConfig &config) {
  PatchGrid out;
  if (image.empty()) return out;
  const int factor = config.patch * config.merge;
  const std::pair<int, int> size =
      smart_resize(image.height, image.width, factor, config.min_pixels,
                   config.max_pixels);
  const Image resized = resize_bicubic(image, size.second, size.first);
  const std::vector<float> chw = normalize_chw(resized, config.mean,
                                              config.std);
  out.values = patchify(chw, resized.channels, size.first, size.second,
                        config.patch, config.merge);
  out.grid_h = size.first / factor;
  out.grid_w = size.second / factor;
  return out;
}

}  // namespace llm
