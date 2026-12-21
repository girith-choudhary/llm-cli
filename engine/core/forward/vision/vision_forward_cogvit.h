#pragma once

#include <string>
#include <vector>

#include "image/patch_embedding/patch_embedding.h"
#include "weights/weights.h"

namespace llm {

// CogViT vision tower of GLM-OCR (config.json vision_config): patch-embed
// projection + 24 blocks with 2D vision RoPE and attention bias, no learned
// position embedding.
struct CogVitConfig {
  int hidden = 1024;
  int layers = 24;
  int heads = 16;
  int head_dim = 64;  // hidden / heads
  int rope_dim = 32;  // rotary dims per axis (head_dim / 2)
  float eps = 1e-6f;
};

// Runs the vision tower over a patch grid from patch_embedding().
// Returns [grid_h * grid_w, hidden] hidden states, row-major.
// On failure returns an empty vector and sets *error.
std::vector<float> vision_forward_cogvit(const PatchGrid &grid,
                                         const WeightMap &weights,
                                         const CogVitConfig &config,
                                         std::string *error);

}  // namespace llm
