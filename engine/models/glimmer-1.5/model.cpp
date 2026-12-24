#include "model.h"

#include <stdexcept>

#include "weights/weights.h"

namespace glimmer
{
  Glimmer::Glimmer()
      : llm::Model("Muse-Glimmer-1.5-30B-INT4",
                    "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4")
  {
  }

  void Glimmer::load_weights(const std::string &path)
  {
    std::string error;
    if (!weights().load_weights(path, &error))
    {
      throw std::runtime_error(error);
    }
  }

} // namespace glimmer
