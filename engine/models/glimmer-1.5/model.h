#pragma once

#include <string>

#include "model/model.h"

namespace glimmer
{

  class Glimmer final : public llm::Model
  {
  public:
    Glimmer();

    void load_weights(const std::string &path);
  };

} // namespace glimmer
