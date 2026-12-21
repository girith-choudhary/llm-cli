#include "model.h"

#include <string>
#include <vector>

int main(int, char **argv)
{
  glm_ocr::GlmOcr model;
  glm_ocr::Inputs inputs;
  model.load_weights(argv[1]);

  std::string prompt = model.apply_chat_template(argv[2]);
  inputs = model.preprocess_input(prompt, argv[3]);
  std::vector<float> vision = model.vision_forward(inputs);
  // TODO: implement, in order:
  //   vision_forward
  //   merge_patches
  //   merge_multimodal_embeddings
  //   build_position_ids
  //   prefill
  //   decode
  //   detokenize
  //   postprocess
}
