#pragma once

#include "image/patch_embedding/patch_embedding.h"

namespace glm_ocr
{

  // GLM-OCR preprocessor_config.json: patch 14, 2x2 merge, 112^2 min pixels,
  // 6144 image tokens max, CLIP normalization.
  inline constexpr llm::PatchConfig kImageConfig = {
      14,
      2,
      112 * 112,
      6144 * 1568,
      {0.48145467f, 0.4578275f, 0.40821072f},
      {0.26862955f, 0.2613026f, 0.2757771f}};

} // namespace glm_ocr
