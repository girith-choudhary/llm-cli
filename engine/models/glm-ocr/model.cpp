#include "model.h"

#include <stdexcept>

#include "data/image_config.h"
#include "weights/weights.h"

namespace glm_ocr
{
  GlmOcr::GlmOcr()
      : llm::Model("GLM-OCR", "https://huggingface.co/zai-org/GLM-OCR")
  {
  }

  void GlmOcr::load_weights(const std::string &path)
  {
    std::string error;
    if (!weights().load_weights(path, &error))
    {
      throw std::runtime_error(error);
    }
  }

  Inputs GlmOcr::preprocess_input(const std::string &prompt,
                                  const llm::Image *image)
  {
    if (tokenizer_.size() == 0)
    {
      throw std::runtime_error("GLM-OCR: tokenizer not loaded");
    }
    Inputs inputs;
    inputs.token_ids = tokenizer_.encode_bpe(prompt);
    if (image != nullptr)
    {
      inputs.image = llm::patch_embedding(*image, kImageConfig);
    }
    return inputs;
  }

} // namespace glm_ocr
