#include "weights.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    ++failures;
  }
}

}  // namespace

int main() {
  const std::string path = "build/core/weights_test.safetensors";
  const std::string header_json =
      R"({"__metadata__":{"format":"pt"},)"
      R"("w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},)"
      R"("b":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]}})";
  std::string header = header_json;
  header.append((8 - header.size() % 8) % 8, ' ');

  const float w[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  const uint16_t b[2] = {0x3f80, 0x4000};  // bf16 1.0, 2.0

  {
    std::ofstream out(path, std::ios::binary);
    const uint64_t header_size = header.size();
    out.write(reinterpret_cast<const char*>(&header_size), sizeof header_size);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(w), sizeof w);
    out.write(reinterpret_cast<const char*>(b), sizeof b);
  }

  llm::WeightMap map;
  std::string error;
  const bool loaded = map.load_weights(path, &error);
  check(loaded, error.c_str());
  check(map.size() == 2, "expected two tensors");
  check(map.file_count() == 1, "expected one file");

  const llm::TensorView* w_view = map.find("w");
  check(w_view != nullptr, "missing tensor w");
  if (w_view != nullptr) {
    check(w_view->dtype == llm::DType::kF32, "w dtype");
    check(w_view->shape.size() == 2 && w_view->shape[0] == 2 &&
              w_view->shape[1] == 2,
          "w shape");
    check(w_view->numel() == 4, "w numel");
    check(w_view->bytes == sizeof w, "w bytes");
    float values[4];
    std::memcpy(values, w_view->data, sizeof values);
    check(values[0] == 1.0f && values[3] == 4.0f, "w values");
  }

  const llm::TensorView* b_view = map.find("b");
  check(b_view != nullptr, "missing tensor b");
  if (b_view != nullptr) {
    check(b_view->dtype == llm::DType::kBF16, "b dtype");
    check(b_view->bytes == sizeof b, "b bytes");
  }

  check(map.find("missing") == nullptr, "unexpected tensor");

  std::remove(path.c_str());
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("weights_test: ok\n");
  return 0;
}
