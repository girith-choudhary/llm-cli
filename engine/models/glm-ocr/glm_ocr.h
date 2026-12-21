#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "image/image.h"
#include "model/model.h"
#include "tokenizer/tokenizer.h"
#include "weights/weights.h"

namespace glm_ocr
{

  struct Inputs
  {
    std::vector<int32_t> token_ids;
    llm::PatchGrid image;
  };

  class GlmOcr final : public llm::Model
  {
  public:
    GlmOcr() : llm::Model("GLM-OCR", "https://huggingface.co/zai-org/GLM-OCR") {}

    void load_weights(const std::string &path)
    {
      std::string error;
      if (!weights().load_weights(path, &error))
      {
        throw std::runtime_error(error);
      }
    }

    Inputs preprocess_input(const std::string &prompt,
                            const llm::Image *image = nullptr)
    {
      Inputs inputs;
      inputs.token_ids = tokenizer_.encode(prompt);
      if (image)
      {
        inputs.image = llm::preprocess_image(*image, kImageConfig);
      }
      return inputs;
    }

  private:
    static constexpr llm::PatchConfig kImageConfig = {
        14,
        2,
        112 * 112,
        6144 * 1568,
        {0.48145467f, 0.4578275f, 0.40821072f},
        {0.26862955f, 0.2613026f, 0.2757771f}};

    llm::Tokenizer tokenizer_;
  };

} // namespace glm_ocr
