#include "model.h"

#include <utility>

namespace llm {

Model::Model(std::string name, std::string huggingface_url)
    : name_(std::move(name)), huggingface_url_(std::move(huggingface_url)) {}

} // namespace llm
