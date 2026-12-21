#include "forward/vision/vision_forward_cogvit.h"

namespace llm {

std::vector<float> vision_forward_cogvit(const PatchGrid &grid,
                                         const WeightMap &weights,
                                         const CogVitConfig &config,
                                         std::string *error) {
  (void)grid;
  (void)weights;
  (void)config;
  if (error != nullptr) *error = "vision_forward_cogvit: not implemented";
  return {};
}

}  // namespace llm
