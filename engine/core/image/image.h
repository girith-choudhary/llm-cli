#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {

// Interleaved 8-bit image, row-major (HWC).
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<uint8_t> pixels;

  bool empty() const { return pixels.empty(); }
};

// Binary PPM (P6) or PGM (P5), maxval 255.
bool load_ppm(const std::string &path, Image *image, std::string *error);

// Separable bicubic resize (Pillow's BICUBIC kernel, antialiased when
// shrinking).
Image resize_bicubic(const Image &image, int width, int height);

// HWC uint8 -> CHW float: (value / 255 - mean) / std, per channel.
std::vector<float> normalize_chw(const Image &image,
                                 const std::array<float, 3> &mean,
                                 const std::array<float, 3> &std);

// Cuts the image into patch x patch tiles and groups merge x merge
// neighbouring tiles into one token. Returns tokens x
// (channels * patch * patch), in merge-window order.
std::vector<float> patchify(const std::vector<float> &chw, int channels,
                            int height, int width, int patch, int merge);

}  // namespace llm
