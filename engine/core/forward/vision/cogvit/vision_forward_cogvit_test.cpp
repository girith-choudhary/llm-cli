#include "forward/vision/cogvit/vision_forward_cogvit.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    ++failures;
  }
}

struct TensorSpec {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> values;
};

// Tiny CogViT grid: 1 x 2 merged cells -> 8 patch tokens of 3 x 2 x 2 pixels.
constexpr int kHidden = 8;
constexpr int kHeads = 2;
constexpr int kHeadDim = 4;
constexpr int kIntermediate = 16;
constexpr int kOutHidden = 4;
constexpr int kMergerHidden = 12;
constexpr int kMerge = 2;
constexpr int kPatch = 2;
constexpr int kChannels = 3;
constexpr int kGridH = 1;
constexpr int kGridW = 2;

llm::CogVitConfig tiny_config() {
  llm::CogVitConfig config;
  config.hidden = kHidden;
  config.layers = 1;
  config.heads = kHeads;
  config.head_dim = kHeadDim;
  config.rope_dim = kHeadDim / 2;
  config.eps = 1e-5f;
  config.rope_theta = 10000.0f;
  config.intermediate = kIntermediate;
  config.out_hidden = kOutHidden;
  config.merger_hidden = kMergerHidden;
  config.merge = kMerge;
  config.in_channels = kChannels;
  config.patch = kPatch;
  config.temporal = 2;
  return config;
}

// Deterministic weights shared with the reference used to produce the golden
// values below; the counter runs across all tensors in the order they are
// listed in build_specs().
std::vector<float> next_values(size_t count, uint64_t* counter) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t mixed = ((*counter) * 2654435761ULL) % 4294967296ULL;
    values[i] = static_cast<float>(mixed % 1000ULL) / 500.0f - 1.0f;
    ++(*counter);
  }
  return values;
}

std::vector<TensorSpec> build_specs() {
  const std::string p = "model.visual.";
  const std::string b = p + "blocks.0.";
  std::vector<std::pair<std::string, std::vector<int64_t>>> layout = {
      {p + "patch_embed.proj.weight", {kHidden, kChannels, 2, kPatch, kPatch}},
      {p + "patch_embed.proj.bias", {kHidden}},
      {b + "norm1.weight", {kHidden}},
      {b + "norm2.weight", {kHidden}},
      {b + "attn.q_norm.weight", {kHeadDim}},
      {b + "attn.k_norm.weight", {kHeadDim}},
      {b + "attn.qkv.weight", {3 * kHidden, kHidden}},
      {b + "attn.qkv.bias", {3 * kHidden}},
      {b + "attn.proj.weight", {kHidden, kHidden}},
      {b + "attn.proj.bias", {kHidden}},
      {b + "mlp.gate_proj.weight", {kIntermediate, kHidden}},
      {b + "mlp.gate_proj.bias", {kIntermediate}},
      {b + "mlp.up_proj.weight", {kIntermediate, kHidden}},
      {b + "mlp.up_proj.bias", {kIntermediate}},
      {b + "mlp.down_proj.weight", {kHidden, kIntermediate}},
      {b + "mlp.down_proj.bias", {kHidden}},
      {p + "post_layernorm.weight", {kHidden}},
      {p + "downsample.weight", {kOutHidden, kHidden, kMerge, kMerge}},
      {p + "downsample.bias", {kOutHidden}},
      {p + "merger.proj.weight", {kOutHidden, kOutHidden}},
      {p + "merger.post_projection_norm.weight", {kOutHidden}},
      {p + "merger.post_projection_norm.bias", {kOutHidden}},
      {p + "merger.gate_proj.weight", {kMergerHidden, kOutHidden}},
      {p + "merger.up_proj.weight", {kMergerHidden, kOutHidden}},
      {p + "merger.down_proj.weight", {kOutHidden, kMergerHidden}},
  };

  uint64_t counter = 0;
  std::vector<TensorSpec> specs;
  specs.reserve(layout.size());
  for (const auto& entry : layout) {
    int64_t count = 1;
    for (int64_t dim : entry.second) count *= dim;
    TensorSpec spec;
    spec.name = entry.first;
    spec.shape = entry.second;
    spec.values = next_values(static_cast<size_t>(count), &counter);
    specs.push_back(spec);
  }
  return specs;
}

bool write_safetensors(const std::string& path,
                       const std::vector<TensorSpec>& specs) {
  std::string header = "{";
  size_t offset = 0;
  for (size_t i = 0; i < specs.size(); ++i) {
    const TensorSpec& spec = specs[i];
    if (i != 0) header += ",";
    header += "\"" + spec.name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < spec.shape.size(); ++d) {
      if (d != 0) header += ",";
      header += std::to_string(spec.shape[d]);
    }
    const size_t bytes = spec.values.size() * sizeof(float);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  header.append((8 - header.size() % 8) % 8, ' ');

  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  const uint64_t header_size = header.size();
  out.write(reinterpret_cast<const char*>(&header_size), sizeof header_size);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const TensorSpec& spec : specs) {
    out.write(reinterpret_cast<const char*>(spec.values.data()),
              static_cast<std::streamsize>(spec.values.size() * sizeof(float)));
  }
  return static_cast<bool>(out);
}

llm::PatchGrid tiny_grid() {
  llm::PatchGrid grid;
  grid.grid_h = kGridH;
  grid.grid_w = kGridW;
  const int seq = kGridH * kGridW * kMerge * kMerge;
  const int sub = kChannels * kPatch * kPatch;
  grid.values.resize(static_cast<size_t>(seq) * sub);
  for (size_t i = 0; i < grid.values.size(); ++i) {
    grid.values[i] =
        static_cast<float>((i * 13) % 17) / 8.0f - 1.0f;
  }
  return grid;
}

}  // namespace

int main() {
  const std::string path = "build/core/vision_forward_cogvit_test.safetensors";
  const std::vector<TensorSpec> specs = build_specs();
  check(write_safetensors(path, specs), "write safetensors fixture");

  llm::WeightMap weights;
  std::string error;
  check(weights.load_weights(path, &error), error.c_str());

  const llm::CogVitConfig config = tiny_config();
  const llm::PatchGrid grid = tiny_grid();
  const std::vector<float> output =
      llm::vision_forward_cogvit(grid, weights, config, &error);
  check(error.empty(), "expected no error");
  check(output.size() == static_cast<size_t>(kGridH * kGridW * kOutHidden),
        "unexpected output size");

  const float golden[8] = {0.1874402f,  0.01936385f, 0.1212539f, 0.0064521f,
                           0.2925524f,  0.1652888f,  0.2280354f, -0.04867698f};
  if (output.size() == 8) {
    for (size_t i = 0; i < 8; ++i) {
      const float delta = std::fabs(output[i] - golden[i]);
      if (delta > 1e-4f * (1.0f + std::fabs(golden[i]))) {
        std::fprintf(stderr, "FAIL: output[%zu] = %.6f, expected %.6f\n", i,
                     static_cast<double>(output[i]),
                     static_cast<double>(golden[i]));
        ++failures;
      }
    }
  }

  // A config with more layers than the checkpoint must fail cleanly.
  llm::CogVitConfig missing = config;
  missing.layers = 2;
  std::string missing_error;
  const std::vector<float> missing_output =
      llm::vision_forward_cogvit(grid, weights, missing, &missing_error);
  check(missing_output.empty(), "missing layer should return empty");
  check(missing_error.find("blocks.1.norm1.weight") != std::string::npos,
        "missing layer should name the absent weight");

  // A patch grid that does not match the config must fail cleanly.
  llm::PatchGrid bad_grid = grid;
  bad_grid.values.pop_back();
  std::string grid_error;
  const std::vector<float> grid_output =
      llm::vision_forward_cogvit(bad_grid, weights, config, &grid_error);
  check(grid_output.empty(), "bad grid should return empty");
  check(!grid_error.empty(), "bad grid should set an error");

  std::remove(path.c_str());
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("vision_forward_cogvit_test: ok\n");
  return 0;
}
