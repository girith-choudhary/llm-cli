#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "image.h"

namespace {

void check(bool condition, const char *what) {
  if (!condition) {
    std::fprintf(stderr, "image_test: %s\n", what);
    std::exit(1);
  }
}

}  // namespace

int main() {
  llm::Image image;
  image.width = 4;
  image.height = 4;
  image.channels = 3;
  image.pixels.assign(4 * 4 * 3, 255);

  const llm::Image resized = llm::resize_bicubic(image, 8, 8);
  check(resized.width == 8 && resized.height == 8 && resized.channels == 3,
        "resize shape");
  check(resized.pixels[0] == 255, "resize value");

  const std::array<float, 3> mean = {0.0f, 0.0f, 0.0f};
  const std::array<float, 3> std = {1.0f, 1.0f, 1.0f};
  const std::vector<float> chw = llm::normalize_chw(image, mean, std);
  check(chw.size() == 3 * 4 * 4, "normalize size");
  check(chw[0] == 1.0f, "normalize value");

  const std::vector<float> patches = llm::patchify(chw, 3, 4, 4, 2, 2);
  check(patches.size() == 3 * 2 * 2 * 2 * 2, "patch size");
  return 0;
}
