#include "image.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

namespace llm {
namespace {

double cubic(double x) {
  const double a = -0.5;
  x = std::fabs(x);
  if (x <= 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

struct Tap {
  int first = 0;
  std::vector<double> weights;
};

std::vector<Tap> make_taps(int source, int target) {
  const double scale = static_cast<double>(source) / target;
  const double filter_scale = std::max(1.0, scale);
  const double support = 2.0 * filter_scale;
  std::vector<Tap> taps(static_cast<size_t>(target));
  for (int i = 0; i < target; ++i) {
    const double center = (i + 0.5) * scale - 0.5;
    const int left = static_cast<int>(std::ceil(center - support));
    const int right = static_cast<int>(std::floor(center + support));
    Tap tap;
    tap.first = left;
    double total = 0.0;
    for (int x = left; x <= right; ++x) {
      const double weight = cubic((x - center) / filter_scale);
      tap.weights.push_back(weight);
      total += weight;
    }
    for (double &weight : tap.weights) weight /= total;
    taps[static_cast<size_t>(i)] = std::move(tap);
  }
  return taps;
}

}  // namespace

bool load_ppm(const std::string &path, Image *image, std::string *error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = path + ": cannot open";
    return false;
  }

  std::string magic;
  if (!(in >> magic)) {
    *error = path + ": empty file";
    return false;
  }
  const int channels = magic == "P6" ? 3 : magic == "P5" ? 1 : 0;
  if (channels == 0) {
    *error = path + ": only binary PPM (P6) and PGM (P5) are supported";
    return false;
  }

  auto read_int = [&in](int *value) {
    while (true) {
      const int c = in.peek();
      if (c == '#') {
        std::string line;
        std::getline(in, line);
        continue;
      }
      if (c == EOF || !std::isspace(c)) break;
      in.get();
    }
    return bool(in >> *value);
  };

  int width = 0;
  int height = 0;
  int maxval = 0;
  if (!read_int(&width) || !read_int(&height) || !read_int(&maxval)) {
    *error = path + ": malformed header";
    return false;
  }
  if (width <= 0 || height <= 0) {
    *error = path + ": invalid dimensions";
    return false;
  }
  if (maxval != 255) {
    *error = path + ": only maxval 255 is supported";
    return false;
  }

  int c = in.get();
  if (c == '\r' && in.peek() == '\n') in.get();

  const size_t expected = static_cast<size_t>(width) * height * channels;
  image->width = width;
  image->height = height;
  image->channels = channels;
  image->pixels.resize(expected);
  in.read(reinterpret_cast<char *>(image->pixels.data()),
          static_cast<std::streamsize>(expected));
  if (static_cast<size_t>(in.gcount()) != expected) {
    *error = path + ": truncated pixel data";
    return false;
  }
  return true;
}

Image resize_bicubic(const Image &image, int width, int height) {
  if (width <= 0 || height <= 0 || image.width <= 0 || image.height <= 0) {
    return {};
  }

  const int channels = image.channels;
  std::vector<float> tmp(static_cast<size_t>(image.height) * width * channels);
  const std::vector<Tap> x_taps = make_taps(image.width, width);
  for (int y = 0; y < image.height; ++y) {
    for (int x = 0; x < width; ++x) {
      const Tap &tap = x_taps[static_cast<size_t>(x)];
      for (int k = 0; k < channels; ++k) {
        double sum = 0.0;
        for (size_t j = 0; j < tap.weights.size(); ++j) {
          const int sx = std::clamp(tap.first + static_cast<int>(j), 0,
                                   image.width - 1);
          sum += static_cast<double>(
                     image.pixels[(static_cast<size_t>(y) * image.width + sx) *
                                      channels +
                                  k]) *
                 tap.weights[j];
        }
        tmp[(static_cast<size_t>(y) * width + x) * channels + k] =
            static_cast<float>(sum);
      }
    }
  }

  Image out;
  out.width = width;
  out.height = height;
  out.channels = channels;
  out.pixels.resize(static_cast<size_t>(width) * height * channels);
  const std::vector<Tap> y_taps = make_taps(image.height, height);
  for (int y = 0; y < height; ++y) {
    const Tap &tap = y_taps[static_cast<size_t>(y)];
    for (int x = 0; x < width; ++x) {
      for (int k = 0; k < channels; ++k) {
        double sum = 0.0;
        for (size_t j = 0; j < tap.weights.size(); ++j) {
          const int sy = std::clamp(tap.first + static_cast<int>(j), 0,
                                   image.height - 1);
          sum += static_cast<double>(
                     tmp[(static_cast<size_t>(sy) * width + x) * channels + k]) *
                 tap.weights[j];
        }
        out.pixels[(static_cast<size_t>(y) * width + x) * channels + k] =
            static_cast<uint8_t>(std::clamp(sum + 0.5, 0.0, 255.0));
      }
    }
  }
  return out;
}

std::vector<float> normalize_chw(const Image &image,
                                 const std::array<float, 3> &mean,
                                 const std::array<float, 3> &std) {
  const int channels = image.channels;
  std::vector<float> out(static_cast<size_t>(channels) * image.width *
                        image.height);
  for (int y = 0; y < image.height; ++y) {
    for (int x = 0; x < image.width; ++x) {
      for (int k = 0; k < channels; ++k) {
        const float value =
            image.pixels[(static_cast<size_t>(y) * image.width + x) * channels +
                         k] /
            255.0f;
        const float m = k < 3 ? mean[static_cast<size_t>(k)] : 0.0f;
        const float s = k < 3 ? std[static_cast<size_t>(k)] : 1.0f;
        out[(static_cast<size_t>(k) * image.height + y) * image.width + x] =
            (value - m) / s;
      }
    }
  }
  return out;
}

std::vector<float> patchify(const std::vector<float> &chw, int channels,
                            int height, int width, int patch, int merge) {
  const int step = patch * merge;
  if (patch <= 0 || merge <= 0 || height % step != 0 || width % step != 0) {
    return {};
  }
  const int tokens_h = height / step;
  const int tokens_w = width / step;
  const int token_size = channels * patch * patch * merge * merge;
  std::vector<float> out(static_cast<size_t>(tokens_h) * tokens_w * token_size);

  size_t o = 0;
  for (int ty = 0; ty < tokens_h; ++ty) {
    for (int tx = 0; tx < tokens_w; ++tx) {
      for (int my = 0; my < merge; ++my) {
        for (int mx = 0; mx < merge; ++mx) {
          const int py = ty * merge + my;
          const int px = tx * merge + mx;
          for (int k = 0; k < channels; ++k) {
            for (int y = 0; y < patch; ++y) {
              for (int x = 0; x < patch; ++x) {
                out[o++] = chw[(static_cast<size_t>(k) * height + py * patch +
                                y) *
                                   width +
                               px * patch + x];
              }
            }
          }
        }
      }
    }
  }
  return out;
}

}  // namespace llm
