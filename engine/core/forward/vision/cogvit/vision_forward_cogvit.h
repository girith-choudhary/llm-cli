#pragma once

#include <string>
#include <vector>

#include "image/patch_embedding/patch_embedding.h"
#include "weights/weights.h"

namespace llm {

// CogViT vision tower: 3D patch-embed projection + pre-norm blocks with
// per-head QK RMSNorm, 2D axial vision RoPE and attention/MLP bias, no learned
// position embedding. A spatial-merge downsample conv and a SwiGLU merger turn
// the patch grid into the LLM-facing tokens. Sizes come from CogVitConfig;
// GLM-OCR's values live in models/glm-ocr/data/vision_config.h.
struct CogVitConfig {
  int hidden;
  int layers;
  int heads;
  int head_dim;  // hidden / heads
  int rope_dim;  // rotary dims per axis (head_dim / 2)
  float eps;
  float rope_theta;
  int intermediate;   // block MLP width
  int out_hidden;     // width of the merged embeddings
  int merger_hidden;  // merger SwiGLU width (out_hidden * in_channels)
  int merge;          // spatial merge size
  int in_channels;
  int patch;
  int temporal;  // temporal_patch_size of the patch-embed conv
};

// Runs the vision tower over a patch grid from patch_embedding().
// Returns the merged embeddings [grid_h * grid_w, out_hidden], row-major.
// On failure returns an empty vector and sets *error.
std::vector<float> vision_forward_cogvit(const PatchGrid &grid,
                                         const WeightMap &weights,
                                         const CogVitConfig &config,
                                         std::string *error);

}  // namespace llm
