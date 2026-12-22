#pragma once

#include "forward/vision/cogvit/vision_forward_cogvit.h"

namespace glm_ocr
{

  // GLM-OCR config.json vision_config (glm_ocr_vision): 24 pre-norm blocks of
  // 1024 with 16 heads, a 4096-wide MLP, a 2x2 downsample conv into 1536 and
  // a 4608-wide SwiGLU merger.
  inline constexpr llm::CogVitConfig kVisionConfig = {
      1024,       // hidden
      24,         // layers
      16,         // heads
      64,         // head_dim
      32,         // rope_dim
      1e-5f,      // eps
      10000.0f,   // rope_theta
      4096,       // intermediate
      1536,       // out_hidden
      4608,       // merger_hidden
      2,          // merge
      3,          // in_channels
      14,         // patch
      2,          // temporal
  };

} // namespace glm_ocr
