#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "image/patch_embedding/patch_embedding.h"
#include "model/model.h"
#include "tokenizer/bpe/bpe.h"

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
    GlmOcr();

    void load_weights(const std::string &path);

    llm::Bpe &tokenizer() { return tokenizer_; }
    const llm::Bpe &tokenizer() const { return tokenizer_; }

    Inputs preprocess_input(const std::string &prompt,
                            const std::string &image_path);
    std::string apply_chat_template(const std::string &prompt) const;
    std::vector<float> vision_forward(const Inputs &inputs) const;

  private:
    llm::Bpe tokenizer_;
  };

} // namespace glm_ocr
