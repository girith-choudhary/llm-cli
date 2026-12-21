#pragma once

#include <string>

#include "weights/weights.h"

namespace llm {

// Base class for every model. It carries the identity and shared state;
// architecture-specific state and functions live in the subclass under
// engine/models/<architecture>.
class Model {
 public:
  Model(std::string name, std::string huggingface_url);
  virtual ~Model() = default;

  const std::string &get_name() const { return name_; }
  const std::string &get_url() const { return huggingface_url_; }

  WeightMap &weights() { return weights_; }
  const WeightMap &weights() const { return weights_; }

 private:
  std::string name_;
  std::string huggingface_url_;
  WeightMap weights_;
};

} // namespace llm
