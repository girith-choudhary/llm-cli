#include "model.h"

#include <stdexcept>

#include "data/image_config.h"
#include "data/vision_config.h"
#include "weights/weights.h"

#include "forward/vision/cogvit/vision_forward_cogvit.h"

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

  std::string GlmOcr::apply_chat_template(const std::string &prompt) const
  {
    return "<|user|>\n<|image|>\n" + prompt + "<|assistant|>\n";
  }

  std::vector<float> GlmOcr::vision_forward(const Inputs &inputs) const
  {
    std::string error;
    std::vector<float> vision =
        llm::vision_forward_cogvit(inputs.image, weights(), kVisionConfig,
                                   &error);
    if (!error.empty())
    {
      throw std::runtime_error("GLM-OCR: " + error);
    }
    return vision;
  }

  Inputs GlmOcr::preprocess_input(const std::string &prompt,
                                  const std::string &image_path)
  {
    if (tokenizer_.size() == 0)
    {
      throw std::runtime_error("GLM-OCR: tokenizer not loaded");
    }

    llm::Image image;
    std::string error;
    if (!llm::load_ppm(image_path, &image, &error))
    {
      throw std::runtime_error("GLM-OCR: failed to load image: " + error);
    }

    Inputs inputs;
    inputs.image = llm::patch_embedding(image, kImageConfig);

    std::string text = prompt;
    const std::string image_token = "<|image|>";
    const size_t pos = text.find(image_token);
    if (pos != std::string::npos)
    {
      const int num_image_tokens = inputs.image.grid_h * inputs.image.grid_w;
      std::string expanded;
      for (int i = 0; i < num_image_tokens; ++i)
      {
        expanded += image_token;
      }
      text.replace(pos, image_token.size(), expanded);
    }

    inputs.token_ids = tokenizer_.encode_bpe(text);
    return inputs;
  }

} // namespace glm_ocr
